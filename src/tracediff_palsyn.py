"""Run a PALSYN-style clustered LSTM on the saved TraceDiff split and test cases."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
import torch
from torch import nn
from torch.nn import functional as F

from tracediff_evaluate import evaluate


def indexes(root, split):
    return [line.split()[0] for line in (root / f"{split}_idx.txt").read_text().splitlines()]


def features(rows):
    intervals = np.diff(rows[:, 0], prepend=rows[0, 0])
    return np.column_stack((rows[:, 1], np.log1p(intervals), np.log1p(rows[:, 2:4])))


class NumericClusters:
    def __init__(self, train, count, seed):
        self.models = []
        self.stats = []
        for col in train.reshape(-1, train.shape[-1]).T[1:]:
            model = KMeans(n_clusters=min(count, len(np.unique(col))), n_init=3, random_state=seed)
            ids = model.fit_predict(col[:, None])
            self.models.append(model)
            self.stats.append([self.describe(col[ids == label]) for label in range(model.n_clusters)])

    @staticmethod
    def describe(x):
        return float(x.mean()), float(x.std()), float(x.min()), float(x.max())

    def encode(self, values):
        columns = [values[:, 0].astype(np.int64)]
        columns.extend(model.predict(col[:, None]) for model, col in zip(self.models, values.T[1:]))
        return np.stack(columns, axis=-1)

    def decode(self, labels, rng):
        result = []
        for table, cluster_ids in zip(self.stats, labels.T[1:]):
            mean, sd, low, high = np.asarray(table)[cluster_ids].T
            result.append(np.rint(np.expm1(np.clip(rng.normal(mean, sd), low, high))))
        return np.column_stack((labels[:, 0], *result))


class EventLSTM(nn.Module):
    def __init__(self, classes, width, embed):
        super().__init__()
        self.embedding = nn.Embedding(sum(classes), embed)
        self.register_buffer("field_offsets", torch.as_tensor(np.r_[0, np.cumsum(classes)[:-1]]))
        self.recurrent = nn.LSTM(len(classes) * embed, width, batch_first=True)
        self.normalization = nn.BatchNorm1d(width)
        self.output = nn.ModuleList(nn.Linear(width, n) for n in classes)

    def forward(self, data, state=None):
        embedded = self.embedding(data + self.field_offsets).flatten(-2)
        return self.recurrent(embedded, state)

    def heads(self, hidden):
        shape = hidden.shape
        normalized = self.normalization(hidden.reshape(-1, shape[-1])).reshape(shape)
        return [layer(normalized) for layer in self.output]


def training_loss(model, batch, context):
    hidden, _ = model(batch[:, :-1])
    logits = model.heads(hidden[:, context - 1:])
    desired = batch[:, context:]
    return sum(F.cross_entropy(logit.flatten(0, 1), desired[..., i].flatten())
               for i, logit in enumerate(logits))


@torch.no_grad()
def generate(model, warm, length):
    output, state = model(warm)
    new_events = []
    for _ in range(length):
        logits = model.heads(output[:, -1])
        next_event = torch.cat([torch.multinomial(item.softmax(dim=-1), 1) for item in logits], dim=1)
        new_events.append(next_event)
        output, state = model(next_event.unsqueeze(1), state)
    return torch.stack(new_events, dim=1).cpu().numpy()


def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    reference = json.loads((args.reference / "summary.json").read_text())
    indices = [case["test_index"] for case in reference["cases"]]
    train_names, val_names, test_names = (indexes(args.data, split) for split in ("train", "val", "test"))
    if set(train_names) & (set(val_names) | set(test_names)):
        raise ValueError("training overlaps held-out data")
    selected = [test_names[i] for i in indices]
    context = reference["config"]["context_len"]
    length = reference["config"]["gen_length"]
    raw = lambda names: np.stack([np.loadtxt(args.data / name, delimiter=",")[:context+length] for name in names])
    train, validation, test = (raw(names) for names in (train_names, val_names, selected))
    train_features = np.stack([features(rows) for rows in train])
    scheme = NumericClusters(train_features, args.clusters, args.seed)
    device = torch.device(args.device)
    encode = lambda data: torch.as_tensor(np.stack([scheme.encode(features(rows)) for rows in data]), device=device)
    train, validation = encode(train), encode(validation)
    classes = [2] + [model.n_clusters for model in scheme.models]
    model = EventLSTM(classes, args.width, args.embedding).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    args.output.mkdir(parents=True, exist_ok=False)
    best, history = float("inf"), []
    checkpoint = args.output / "model.pt"
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for group in np.array_split(rng.permutation(len(train)), (len(train) + args.batch - 1) // args.batch):
            loss = training_loss(model, train[group], context)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            val_loss = np.mean([training_loss(model, group, context).item()
                                for group in validation.split(args.batch)])
        record = {"epoch": epoch, "train_loss": float(np.mean(losses)), "validation_loss": val_loss}
        history.append(record)
        print(json.dumps(record, allow_nan=False), flush=True)
        if val_loss < best:
            best = val_loss
            torch.save(model.state_dict(), checkpoint)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    generated = generate(model, encode(test[:, :context]), length)
    cases = []
    for number, (index, rows, tokens) in enumerate(zip(indices, test, generated)):
        operation, intervals, address, size = scheme.decode(tokens, rng).T
        size = np.maximum(1, size)
        time = rows[context - 1, 0] + np.cumsum(intervals)
        synthetic = np.column_stack((time, operation, address, size, address + size))
        output = args.output / f"case_{number}_idx_{index}"
        output.mkdir()
        for name, saved in (("generated", synthetic), ("real_tail", rows[context:])):
            np.savetxt(output / f"{name}_{length}.csv", saved, fmt="%.0f", delimiter=",",
                       header="Timestamp,Type,Start,Size,End", comments="")
        cases.append({"case_id": number, "test_index": index, "metrics_file": f"{output.name}/paper-metrics.json"})
    result = {"method": "PALSYN-style non-DP PyTorch port for MSR, following the numerical attribute and LSTM design",
              "config": {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                         "context_len": context, "gen_length": length}, "cluster_stats": scheme.stats,
              "train_segments": len(train), "validation_segments": len(validation), "cases": cases,
              "history": history}
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    evaluate(args.data, args.output, 40)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "reference", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--clusters", type=int, default=10)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--embedding", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    if min(args.threads, args.clusters, args.batch, args.epochs, args.width, args.embedding) < 1:
        p.error("expected positive training arguments")
    run(args)
