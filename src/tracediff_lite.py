"""Lightweight independent TraceDiff using chronological segments and free rollout."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ppgan import msr
from tracediff_metrics import acf as acf, measures as measures


class Event(nn.Module):
    def __init__(self, sizes, d):
        super().__init__()
        h = max(8, d // 2)
        self.cont = nn.ModuleList(nn.Sequential(nn.Linear(1, h), nn.GELU(), nn.Linear(h, h))
                                  for _ in range(2))
        self.op = nn.Embedding(2, h)
        self.size = nn.Embedding(sizes, h)
        self.fuse = nn.Linear(4 * h, d)

    def forward(self, x):
        return self.fuse(torch.cat((self.cont[0](x[..., :1]), self.cont[1](x[..., 1:2]),
                                    self.op(x[..., 2].long()), self.size(x[..., 3].long())), dim=-1))


class Model(nn.Module):
    def __init__(self, cfg, sizes, diffusion):
        super().__init__()
        self.diffusion, self.tokens = diffusion, 4
        d = cfg.width
        self.event = Event(sizes, d)
        if diffusion:
            self.pos = nn.Parameter(torch.randn(1, cfg.context, d) * .02)
            layer = lambda: nn.TransformerEncoderLayer(d, 4, 2*d, dropout=0., batch_first=True,
                                                        norm_first=True, activation="gelu")
            self.hist = nn.TransformerEncoder(layer(), 1, enable_nested_tensor=False)
            self.register_buffer("causal", torch.ones(cfg.context, cfg.context, dtype=torch.bool).triu(1))
            self.latent_position = nn.Parameter(torch.randn(1, self.tokens, d) * .02)
            self.to_tokens = nn.Linear(d, self.tokens*d)
            self.dit = nn.TransformerEncoder(layer(), 1, enable_nested_tensor=False)
            self.step = nn.Embedding(cfg.noise_steps, d)
            self.noise_out = nn.Linear(d * self.tokens, d)
            self.context_norm = nn.LayerNorm(d)
        else:
            self.hist = nn.LSTM(d, d, batch_first=True)
        self.cont_out = nn.Linear(d, 2)
        self.op_out = nn.Linear(d, 2)
        self.size_out = nn.Linear(d, sizes)

    def condition(self, x):
        x = self.event(x)
        if self.diffusion:
            return self.context_norm(self.hist(x + self.pos, mask=self.causal)[:, -1])
        return self.hist(x)[0][:, -1]

    def noise(self, z, n, context):
        latent = self.to_tokens(z).unflatten(-1, (self.tokens, -1))
        cond = (context + self.step(n))[:, None, :]
        return self.noise_out(self.dit(latent + self.latent_position + cond).flatten(1))

    def heads(self, z):
        return self.cont_out(z).sigmoid(), self.op_out(z), self.size_out(z)


def field_loss(decoded, target):
    cont, op, size = decoded
    return (F.smooth_l1_loss(cont, target[:, :2]) + F.cross_entropy(op, target[:, 2].long())
            + F.cross_entropy(size, target[:, 3].long()))


@torch.no_grad()
def rollout(model, history, cfg, abar, unknown_size, seed):
    gen = torch.Generator(device=history.device).manual_seed(seed)
    indices = np.linspace(cfg.noise_steps-1, 0, cfg.ddim_steps, dtype=int)
    produced = []
    for _ in range(cfg.rollout):
        context = model.condition(history)
        if model.diffusion:
            z = torch.randn(context.shape, device=context.device, generator=gen)
            for i, n in enumerate(indices):
                a = abar[n]
                eps = model.noise(z, torch.full_like(z[:, 0], n, dtype=torch.long), context)
                z0 = ((z - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-6, 6)
                if i+1 < len(indices):
                    prev = abar[indices[i+1]]
                    z = prev.sqrt() * z0 + (1 - prev).sqrt() * eps
            context = z0
        cont, op, size = model.heads(context)
        size[:, unknown_size] = -torch.inf
        new = torch.cat((cont, op.argmax(1)[:, None], size.argmax(1)[:, None]), dim=1)
        produced.append(new.cpu().numpy())
        history = torch.cat((history[:, 1:, :], new[:, None, :]), dim=1)
    return np.stack(produced, axis=1)


def run(cfg):
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    t, op, address, size = msr(cfg.input)
    order = np.argsort(t, kind="stable")[:cfg.records]
    t, op, address, size = (x[order] for x in (t, op, address, size))
    if not np.all(np.isfinite(t) & (address >= 0) & (size > 0) & np.isin(op, [0, 1])):
        raise ValueError("malformed raw trace")
    if np.any(address % cfg.lba_bytes) or np.any(size % cfg.lba_bytes):
        raise ValueError("address and size must align with configured LBA size")
    address = address // cfg.lba_bytes
    size = size // cfg.lba_bytes
    segment = cfg.context + cfg.rollout
    nseg = len(t) // segment
    split = int(nseg * cfg.train_fraction)
    if not (1 <= split < nseg):
        raise ValueError("at least one chronological segment needed on each side")
    bound = split * segment
    raw = np.column_stack((np.r_[0., np.diff(t)] * cfg.time_scale, address, op, size))
    scale = np.maximum(1e-8, np.log1p(raw[:bound, :2]).max(axis=0))
    sizes = np.unique(size[:bound])
    size_idx = np.searchsorted(sizes, size)
    mismatch = sizes[np.minimum(size_idx, len(sizes)-1)] != size
    size_idx[mismatch] = len(sizes)
    features = np.column_stack((np.clip(np.log1p(raw[:, :2]) / scale, 0, 1), op, size_idx))
    device = torch.device(cfg.device)
    data = torch.tensor(features, dtype=torch.float32, device=device)
    abar = (1 - torch.linspace(.0001, .09, cfg.noise_steps, device=device)).cumprod(0)
    spans = np.arange(split)[:, None] * segment + np.arange(cfg.context, segment)[None, :]
    spans = spans.ravel()
    evalseg = np.arange(split, min(nseg, split + cfg.test_segments)) * segment
    fixed = evalseg[:, None] + np.arange(cfg.context)[None, :]
    reference = raw[evalseg[:, None] + np.arange(cfg.context, segment)[None, :]]
    out = {}
    cfg.output.mkdir(parents=True, exist_ok=False)
    for name, has_diffusion in (("tracediff-lite", True), ("lstm-surrogate", False)):
        model = Model(cfg, len(sizes)+1, has_diffusion).to(device)
        optim = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
        loss_log = []
        for step in range(cfg.updates):
            use = torch.as_tensor(rng.choice(spans, cfg.batch), device=device)
            hist = data[use[:, None] - torch.arange(cfg.context, 0, -1, device=device)]
            target = data[use]
            c = model.condition(hist)
            if has_diffusion:
                z = model.event(target)
                n = torch.randint(cfg.noise_steps, (len(hist),), device=device)
                a = abar[n, None]
                eps = torch.randn_like(z)
                # Stop diffusion's gradients into the target builder; the auxiliary
                # reconstruction objective preserves information in the latent.
                noisy = a.sqrt() * z.detach() + (1 - a).sqrt() * eps
                noise = model.noise(noisy, n, c)
                recovered = (noisy - (1 - a).sqrt() * noise) / a.sqrt()
                loss = (F.mse_loss(noise, eps) + field_loss(model.heads(recovered), target)
                        + field_loss(model.heads(z), target))
            else:
                loss = field_loss(model.heads(c), target)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optim.step()
            loss_log.append(float(loss.detach()))
        model.eval()
        generated = rollout(model, data[torch.as_tensor(fixed, device=device)], cfg, abar, len(sizes), cfg.seed)
        decoded = np.concatenate((np.expm1(generated[..., :2].astype(np.float64)*scale),
                                  generated[..., 2:3], sizes[generated[..., 3].astype(int)][..., None]), axis=-1)
        decoded[..., 1] = np.rint(decoded[..., 1])
        time_base = t[evalseg + cfg.context - 1]
        timestamp = time_base[:, None] + np.cumsum(decoded[..., 0]/cfg.time_scale, axis=1)
        end = decoded[..., 1]+decoded[..., 3]
        if not (np.isfinite(decoded).all() and np.all(np.diff(timestamp, axis=1)>=0)
                and np.all(end>decoded[..., 1])):
            raise ValueError("non-finite or invalid generated trace")
        metrics = [measures(r, f, cfg.acf_lags) for r,f in zip(reference, decoded)]
        out[name] = dict(loss=loss_log, per_segment=metrics,
                         mean={k: float(np.mean([m[k] for m in metrics])) for k in metrics[0]},
                         std={k: float(np.std([m[k] for m in metrics])) for k in metrics[0]})
        np.savez_compressed(cfg.output / (name+".npz"), reference=reference, generated=decoded,
                            timestamp_seconds=timestamp, end_lba=end, test_segment_starts=evalseg,
                            field_names=["iat", "start_lba", "opcode", "size_lba_units"])
        torch.save({"model": model.state_dict(), "optimizer": optim.state_dict(),
                    "size_support": sizes.tolist(), "normalization": scale.tolist()}, cfg.output/(name+".pt"))
        print(name, json.dumps(out[name]["mean"]), flush=True)
    result = dict(config={k: str(v) if isinstance(v, Path) else v for k,v in vars(cfg).items()},
                  input_rows=len(t), train_segments=split, evaluation_segments=len(evalseg),
                  test_rows_outside_size_support=int(mismatch[bound:].sum()),
                  data_sha256=hashlib.sha256(raw.astype("<f8").tobytes()).hexdigest(),
                  baseline_scope="matched LSTM surrogate; not original PALSYN", models=out)
    (cfg.output/"result.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    for name, default in (("records", 60000), ("context", 48), ("rollout", 128), ("width", 32),
                          ("noise_steps", 50), ("ddim_steps", 6), ("batch", 32), ("updates", 300),
                          ("test_segments", 4), ("lba_bytes", 512), ("time_scale", 1000000),
                          ("acf_lags", 16), ("threads", 2), ("seed", 1729)):
        p.add_argument("--"+name.replace("_","-"), type=int, default=default)
    p.add_argument("--lr", type=float, default=.0008)
    p.add_argument("--train-fraction", type=float, default=.8)
    c = p.parse_args()
    if (c.output.exists() or not (1 < c.ddim_steps <= c.noise_steps and 0 < c.train_fraction < 1)
        or c.width % 4 or c.rollout < 2 or min(c.width, c.context, c.batch, c.records,
            c.updates, c.acf_lags, c.time_scale, c.test_segments, c.lba_bytes, c.threads) <= 0):
        p.error("output exists or invalid run arguments")
    run(c)
