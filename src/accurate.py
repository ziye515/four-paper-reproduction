"""Independent NAS 2024 GAN implementation; see README for protocol choices."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from accurate_trace import SCHEMA, read_trace


METHODS = ("LLGAN", "WLLGAN", "LCGAN", "WLCGAN", "OGAN")


class Generator(nn.Module):
    def __init__(self, steps, fields, width, layers, dense, op, stochastic_opcode=False):
        super().__init__()
        self.steps, self.fields, self.dense, self.op = steps, fields, dense, op
        self.stochastic_opcode = stochastic_opcode
        if dense:
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(steps * 10, width),
                                      nn.LeakyReLU(), nn.Linear(width, steps * fields))
        else:
            self.cells = nn.ModuleList(nn.LSTMCell(10 + fields if i == 0 else width, width)
                                       for i in range(layers))
            self.head = nn.Linear(width, fields)

    def quantize(self, logits):
        op = logits[..., self.op:self.op+1].tanh()
        if self.stochastic_opcode:
            binary = torch.bernoulli((op + 1) / 2) * 2 - 1
        else:
            binary = torch.where(op >= 0, 1., -1.)
        op = binary + (op - op.detach())
        x = logits.tanh()
        return torch.cat((x[..., :self.op], op, x[..., self.op+1:]), dim=-1)

    def forward(self, z, *, return_opcode_scores=False):
        if self.dense:
            logits = self.head(z).reshape(-1, self.steps, self.fields)
            records = self.quantize(logits)
            return (records, logits[..., self.op]) if return_opcode_scores else records
        prev = z.new_zeros(z.shape[0], self.fields)
        state = [None] * len(self.cells)
        result = []
        op_scores = []
        for noise in z.unbind(dim=1):
            x = torch.cat((noise, prev), dim=-1)
            for i, cell in enumerate(self.cells):
                state[i] = cell(x, state[i])
                x = state[i][0]
            logits = self.head(x)
            prev = self.quantize(logits)
            result.append(prev)
            if return_opcode_scores:
                op_scores.append(logits[:, self.op])
        records = torch.stack(result, dim=1)
        return (records, torch.stack(op_scores, dim=1)) if return_opcode_scores else records


class Discriminator(nn.Module):
    def __init__(self, method, steps, fields, width, layers, feedback=False, zero_feedback=False):
        super().__init__()
        self.recurrent = method in ("LLGAN", "WLLGAN")
        self.feedback = feedback
        self.zero_feedback = zero_feedback
        self.wasserstein = method == "WLLGAN"
        if feedback:
            self.cells = nn.ModuleList(nn.LSTMCell(fields + 1 if i == 0 else width, width)
                                       for i in range(layers))
            self.step_score = nn.Linear(width, 1)
            self.head = nn.Linear(steps, 1)
        elif self.recurrent:
            self.body = nn.LSTM(fields, width, layers, batch_first=True)
            self.head = nn.Sequential(nn.Linear(width, 1), nn.Flatten(), nn.Linear(steps, 1))
        elif method == "OGAN":
            self.body = nn.Identity()
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(steps * fields, width),
                                      nn.LeakyReLU(), nn.Linear(width, 1))
        else:
            self.body = nn.Identity()
            self.head = nn.Sequential(nn.Unflatten(1, (1, steps)), nn.Conv2d(1, width, (3, 2)),
                                      nn.LeakyReLU(), nn.AdaptiveMaxPool2d((2, 2)),
                                      nn.Flatten(), nn.Linear(width * 4, 1))

    def forward(self, x):
        if self.feedback:
            zero = previous = x.new_zeros(len(x), 1)
            state = [None] * len(self.cells)
            scores = []
            for record in x.unbind(dim=1):
                features = torch.cat((record, zero if self.zero_feedback else previous), dim=-1)
                for i, cell in enumerate(self.cells):
                    state[i] = cell(features, state[i])
                    features = state[i][0]
                score = self.step_score(features)
                previous = score if self.wasserstein else score.sigmoid()
                scores.append(previous)
            return self.head(torch.cat(scores, dim=-1)).flatten()
        x = self.body(x)[0] if self.recurrent else self.body(x)
        return self.head(x).flatten()


def mmd(x, y, rng, sample):
    """Linear estimator of squared RBF MMD, bandwidth from validation only."""
    n = min(len(x), len(y), sample) // 2 * 2
    if n < 2:
        raise ValueError("MMD needs two rows per distribution")
    a = x[rng.choice(len(x), n, replace=False)].astype(np.float64)
    b = y[rng.choice(len(y), n, replace=False)].astype(np.float64)
    sq = lambda v, w: np.square(v - w).sum(axis=1)
    xx = sq(a[::2], a[1::2])
    scale = float(np.median(xx))
    if scale <= 1e-12:
        scale = float(np.mean(xx)) or 1.
    kernel = lambda d: np.exp(-d / (2 * scale))
    return float(np.mean(kernel(xx) + kernel(sq(b[::2], b[1::2]))
                         - kernel(sq(a[::2], b[1::2])) - kernel(sq(a[1::2], b[::2]))))


def split_trace(raw, cfg):
    if cfg.split == "chronological":
        cut = int(len(raw) * cfg.train_fraction)
        return raw[:cut], raw[cut:]
    # Permute non-overlapping complete LSTM windows. Preserve their internal
    # event order and keep all events from each window on the same side.
    split_steps = getattr(cfg, "split_steps", 0) or cfg.steps
    windows = raw[:len(raw) // split_steps * split_steps].reshape(-1, split_steps, raw.shape[-1])
    order = np.random.default_rng(cfg.split_seed).permutation(len(windows))
    cut = int(len(order) * cfg.train_fraction)
    return tuple(windows[np.sort(selection)].reshape(-1, raw.shape[-1])
                 for selection in (order[:cut], order[cut:]))


def source_indices(records, manifest):
    if manifest is None:
        return np.arange(records)[:, None]
    layout = json.loads(Path(manifest).read_text(encoding="utf-8"))
    window = layout["window"]
    starts = np.array([start for period in layout["periods"]
                       for start in period["selected_window_start_records"]], dtype=np.int64)
    indices = (starts[:, None] - 1 + np.arange(window)).reshape(-1, 1)
    if (window < 1 or len(indices) != records or layout["records"] != records
            or np.any(indices < 0) or np.any(np.diff(indices[:, 0]) <= 0)):
        raise ValueError("sampling manifest must cover each training-file row in original source order")
    return indices


def encode_arrival_gaps(rows, source_indices, timestamp, fallback_gap=None):
    """Encode arrival intervals using adjacent requests within the same split."""
    gaps = np.diff(rows[:, timestamp])
    adjacent = np.diff(source_indices) == 1
    if np.any(gaps[adjacent] < 0) or not np.any(adjacent):
        raise ValueError("log-IAT requires adjacent requests with sorted timestamps")
    if fallback_gap is None:
        fallback_gap = float(np.median(gaps[adjacent]))
    encoded = rows.copy()
    encoded[:, timestamp] = np.log1p(1e6 * np.r_[fallback_gap, np.where(adjacent, gaps, fallback_gap)])
    return encoded, fallback_gap


def encode_request_windows(rows, steps, unit, address, clock):
    """Use the last address of each volume within a contiguous training window."""
    encoded = rows.copy().reshape(-1, steps, rows.shape[-1])
    raw = rows.reshape(encoded.shape)
    gaps = np.diff(raw[..., clock], axis=1, prepend=raw[:, :1, clock])
    encoded[..., clock] = np.log1p(np.maximum(gaps, 0) * 1e6)
    encoded[..., address] = 0.
    for step in range(1, steps):
        matches = raw[:, :step, unit] == raw[:, step:step+1, unit]
        prior = np.max(np.where(matches, np.arange(step), -1), axis=1)
        at = np.flatnonzero(prior >= 0)
        delta = raw[at, step, address] - raw[at, prior[at], address]
        encoded[at, step, address] = np.sign(delta) * np.log1p(np.abs(delta))
    return encoded.reshape(rows.shape)


def decode_request_windows(rows, train, steps, unit, address, clock, seed):
    out = rows.copy()
    rng = np.random.default_rng(seed)
    out[:, unit] = np.clip(np.rint(out[:, unit]), train[:, unit].min(), train[:, unit].max())
    gaps = np.maximum(0., np.expm1(out[:, clock]) / 1e6)
    fitted_gaps = np.maximum(0., np.diff(train.reshape(-1, steps, train.shape[1])[..., clock], axis=1)).ravel()
    gaps[::steps] = rng.choice(fitted_gaps, len(gaps[::steps]))
    gaps[0] = 0.
    out[:, clock] = train[0, clock] + np.cumsum(gaps)
    for code in np.unique(out[:, unit]):
        at = np.flatnonzero(out[:, unit] == code)
        support = train[train[:, unit] == code, address]
        if not len(support):
            replacement = np.unique(train[:, unit])
            code = replacement[np.argmin(np.abs(replacement - code))]
            out[at, unit] = code
            support = train[train[:, unit] == code, address]
        block = at // steps
        first = np.r_[True, block[1:] != block[:-1]]
        delta = rows[at, address]
        acc = np.cumsum(np.where(first, 0, np.sign(delta) * np.expm1(np.abs(delta))))
        anchors = rng.choice(support, int(first.sum()))
        series = anchors[np.cumsum(first) - 1] + acc - acc[first][np.cumsum(first) - 1]
        low, high = support.min(), support.max()
        if low == high:
            out[at, address] = low
        else:
            span = high - low
            out[at, address] = low + span - np.abs((series - low) % (2 * span) - span)
    return out


class TraceCodec:
    def __init__(self, train, opcode, scale):
        self.opcode, self.scale = opcode, scale
        self.lo, self.hi = train.min(axis=0), train.max(axis=0)
        self.lo[opcode], self.hi[opcode] = 0, 1
        self.support = np.sort(train, axis=0)

    def encode(self, raw, rng=None):
        norm = (raw - self.lo) / np.where(self.hi > self.lo, self.hi - self.lo, 1) * 2 - 1
        if self.scale == "rank":
            for col in range(raw.shape[1]):
                if col == self.opcode:
                    continue
                support = self.support[:, col]
                if support[0] == support[-1]:
                    norm[:, col] = 0
                    continue
                lo = np.searchsorted(support, raw[:, col], side="left")
                hi = np.searchsorted(support, raw[:, col], side="right")
                pos = rng.uniform(lo, hi) if rng is not None else (lo + hi) / 2
                norm[:, col] = (2 / len(support)) * pos - 1
        return norm

    def decode(self, values):
        q = (values.astype(np.float64) + 1) / 2
        result = q * (self.hi - self.lo) + self.lo
        if self.scale == "rank":
            index = np.minimum((q * len(self.support)).astype(np.int64), len(self.support) - 1)
            for col in range(result.shape[1]):
                if col != self.opcode:
                    result[:, col] = self.support[index[:, col], col]
        return result


def sequence_matching(real, fake, op):
    """Match marginal quantiles, operation frequency and within-window changes."""
    a, b = real.flatten(0, 1), fake.flatten(0, 1)
    marginal = (a.sort(dim=0).values - b.sort(dim=0).values).abs().mean()
    operation = (a[:, op].mean() - b[:, op].mean()).abs()
    lag_a = (real[:, 1:] - real[:, :-1]).abs().mean(dim=(0, 1))
    lag_b = (fake[:, 1:] - fake[:, :-1]).abs().mean(dim=(0, 1))
    return marginal + operation + (lag_a - lag_b).abs().mean()


def kernel_matching(real, fake):
    """Differentiable biased MMD squared on normalized requests at three bandwidths."""
    a = real.flatten(0, 1)
    b = fake.flatten(0, 1)
    a = a[torch.randperm(len(a), device=a.device)[:192]]
    b = b[torch.randperm(len(b), device=b.device)[:192]]
    aa = torch.cdist(a, a).square()
    bb = torch.cdist(b, b).square()
    ab = torch.cdist(a, b).square()
    half = len(a) // 2
    sigma2 = (a[:half] - a[half:2*half]).square().sum(1).median().clamp_min(1e-4)
    losses = []
    for multiplier in (0.25, 1., 4.):
        denom = 2 * multiplier * sigma2
        losses.append((-aa/denom).exp().mean() + (-bb/denom).exp().mean() - 2*(-ab/denom).exp().mean())
    return torch.stack(losses).mean()


def transition_matching(real, fake, op, offset, timestamp):
    def features(trace):
        delta = trace[:, 1:] - trace[:, :-1]
        prev_op = trace[:, :-1, op]
        next_op = trace[:, 1:, op]
        jump = delta[..., offset]
        gap = delta[..., timestamp]
        return torch.stack((jump, gap, jump.abs() * next_op, gap * next_op,
                            prev_op * next_op), dim=-1).flatten(0, 1).sort(dim=0).values

    return (features(real) - features(fake)).abs().mean()


@torch.no_grad()
def generate(g, cfg, device, total, write_fraction=None):
    batches = []
    scores = []
    for start in range(0, total, cfg.batch * cfg.steps):
        seq = (min(cfg.batch * cfg.steps, total - start) + cfg.steps - 1) // cfg.steps
        z = torch.randn((seq, cfg.steps, 10), device=device)
        if write_fraction is None:
            records = g(z)
        else:
            records, logits = g(z, return_opcode_scores=True)
            scores.append(logits.cpu().numpy().ravel())
        batches.append(records.cpu().numpy().reshape(-1, g.fields))
    result = np.concatenate(batches)[:total]
    if write_fraction is not None:
        opcode_scores = np.concatenate(scores)[:total]
        writes = round(total * write_fraction)
        result[:, g.op] = -1
        if writes:
            order = np.argsort(-opcode_scores, kind="stable")
            result[order[:writes], g.op] = 1
    return result


def run(cfg):
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = torch.device(cfg.device)
    if device.type == "cuda" and cfg.cuda_budget_mib:
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        fraction = cfg.cuda_budget_mib * (1024 ** 2) / torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(fraction, 1.0), device)
    raw, fields, ids = read_trace(cfg.input, cfg.schema, cfg.records)
    op, size, offset = (fields.index(k) for k in ("opcode", "size", "offset"))
    timestamp = fields.index("timestamp")
    ident = next(fields.index(k) for k in ("volume", "unit", "lun") if k in fields)
    train, valid = split_trace(raw, cfg)
    model_train, model_valid = train, valid
    uses_arrival_gaps = getattr(cfg, "time_encoding", "absolute") == "log-iat"
    request_windows = getattr(cfg, "request_windows", False)
    if uses_arrival_gaps:
        train_indices, valid_indices = split_trace(source_indices(len(raw), getattr(cfg, "sampling_manifest", None)), cfg)
        model_train, fallback_gap = encode_arrival_gaps(train, train_indices[:, 0], timestamp)
        model_valid, _ = encode_arrival_gaps(valid, valid_indices[:, 0], timestamp, fallback_gap)
    cleaning = None
    trim = getattr(cfg, "trim_training_windows", 0.0)
    if trim:
        if uses_arrival_gaps or cfg.split != "windows" or (cfg.split_steps or cfg.steps) % cfg.steps:
            raise ValueError("window trimming requires intact, aligned raw-time training windows")
        # Fit limits after splitting. Drop complete windows so no artificial
        # predecessor/successor pairs are introduced into the LSTM.
        limits = np.quantile(train[:, [offset, size]], [trim, 1 - trim], axis=0)
        complete = train[:len(train) // cfg.steps * cfg.steps].reshape(-1, cfg.steps, train.shape[1])
        values = complete[:, :, [offset, size]]
        keep = ((values >= limits[0]) & (values <= limits[1])).all(axis=(1, 2))
        cleaning = dict(tail_probability=trim, bounds=limits.tolist(), fields=["offset", "size"],
                        training_rows_before=len(train), windows_kept=int(keep.sum()),
                        windows_available=len(keep))
        if not keep.any():
            raise ValueError("no training window survived the predeclared trimming rule")
        train = complete[keep].reshape(-1, train.shape[1])
        model_train = train
    if request_windows:
        model_train = encode_request_windows(train, cfg.steps, ident, offset, timestamp)
        model_valid = encode_request_windows(valid, cfg.steps, ident, offset, timestamp)
    cut = len(train)
    train_write_fraction = float(train[:, op].mean())
    output_write_fraction = train_write_fraction if cfg.match_train_write_ratio else None
    codec = TraceCodec(model_train, op, cfg.scale)
    norm = codec.encode if cfg.scale == "minmax" else TraceCodec(model_train, op, "minmax").encode
    train_features = codec.encode(model_train, np.random.default_rng(cfg.split_seed) if cfg.scale == "rank" else None)
    data = torch.tensor(train_features, dtype=torch.float32, device=device)
    g = Generator(cfg.steps, len(fields), cfg.width, cfg.g_layers, cfg.method == "OGAN", op,
                  cfg.stochastic_opcode).to(device)
    d = Discriminator(cfg.method, cfg.steps, len(fields), cfg.width, cfg.d_layers,
                      cfg.discriminator_feedback, getattr(cfg, "zero_discriminator_feedback", False)).to(device)
    if getattr(cfg, "normal_generator_output", False):
        output = g.head[-1] if g.dense else g.head
        output_rng = torch.Generator(device=device).manual_seed(cfg.seed)
        nn.init.normal_(output.weight, generator=output_rng)
        nn.init.normal_(output.bias, generator=output_rng)
    wgan = cfg.method.startswith("W")
    opt = torch.optim.RMSprop if wgan else torch.optim.Adam
    go, do = opt(g.parameters(), lr=cfg.g_lr), opt(d.parameters(), lr=cfg.d_lr)
    log, started = [], time.monotonic()
    updates = cfg.updates or int(np.ceil((cut - cfg.steps + 1) / (cfg.steps * cfg.batch)))
    if cut < cfg.steps or len(valid) < 2:
        raise ValueError("train/validation split too small for timestep or MMD")
    print(json.dumps({"settings": {k: str(v) if isinstance(v, Path) else v
                                   for k, v in vars(cfg).items()},
                      "train_rows": cut, "validation_rows": len(valid),
                      "train_write_fraction": train_write_fraction}), flush=True)
    for epoch in range(cfg.epochs):
        values = []
        permutation = rng.permutation(np.arange(0, cut - cfg.steps + 1, cfg.steps))
        epoch_windows = np.resize(permutation, cfg.batch * updates)
        for step in range(updates):
            idx = epoch_windows[step*cfg.batch:(step+1)*cfg.batch]
            ix = torch.as_tensor(idx, device=device)
            x = data[ix[:, None] + torch.arange(cfg.steps, device=device)]
            noise = lambda: torch.randn((len(x), cfg.steps, 10), device=device)
            with torch.no_grad():
                fake = g(noise())
            r, f = d(x), d(fake)
            dl = f.mean() - r.mean() if wgan else (F.softplus(-r).mean() + F.softplus(f).mean()) / 2
            do.zero_grad(set_to_none=True)
            dl.backward()
            do.step()
            if wgan:
                with torch.no_grad():
                    for p in d.parameters():
                        p.clamp_(-cfg.clip, cfg.clip)
            d.requires_grad_(False)
            for _ in range(cfg.g_rounds):
                synthetic_window = g(noise())
                score = d(synthetic_window)
                gl = -score.mean() if wgan else F.softplus(-score).mean()
                if cfg.sequence_weight:
                    gl = gl + cfg.sequence_weight * sequence_matching(x, synthetic_window, op)
                if getattr(cfg, "kernel_weight", 0.):
                    gl = gl + cfg.kernel_weight * kernel_matching(x, synthetic_window)
                if cfg.transition_weight:
                    gl = gl + cfg.transition_weight * transition_matching(
                        x, synthetic_window, op, offset, timestamp)
                go.zero_grad(set_to_none=True)
                gl.backward()
                go.step()
            d.requires_grad_(True)
            values.append([float(dl.detach()), float(gl.detach())])
        losses = np.mean(values, axis=0)
        if not np.isfinite(losses).all():
            raise FloatingPointError(f"non-finite losses at epoch {epoch+1}")
        validation = generate(g, cfg, device, min(cfg.eval_rows, len(valid)), output_write_fraction)
        raw_validation = codec.decode(validation)
        record = {"epoch": epoch+1, "d_loss": float(losses[0]), "g_loss": float(losses[1]),
                  "mmd2_linear": mmd(norm(model_valid), norm(raw_validation), rng, cfg.eval_rows),
                  "write_fraction": float(raw_validation[:, op].mean())}
        if device.type == "cuda" and cfg.cuda_budget_mib:
            record["cuda_reserved_mib"] = torch.cuda.max_memory_reserved(device) // (1024 ** 2)
        log.append(record)
        print(json.dumps(record), flush=True)
    train_s = time.monotonic() - started
    generate_started = time.monotonic()
    synthetic = generate(g, cfg, device, cfg.generate, output_write_fraction)
    generate_s = time.monotonic() - generate_started
    if not np.isfinite(synthetic).all():
        raise FloatingPointError("generation returned non-finite values")
    out = codec.decode(synthetic)
    final_model_rows = out
    if request_windows:
        out = decode_request_windows(out, train, cfg.steps, ident, offset, timestamp, cfg.seed + 1009)
    if uses_arrival_gaps:
        out = final_model_rows.copy()
        arrival_gaps = np.maximum(0, np.expm1(out[:, timestamp]) / 1e6)
        arrival_gaps[0] = 0
        out[:, timestamp] = train[0, timestamp] + np.cumsum(arrival_gaps)
    out[:, op] = np.rint(out[:, op])
    block = 1024 if cfg.schema == "k5" else 512
    out[:, size] = np.maximum(block, np.round(out[:, size] / block) * block)
    out[:, offset] = np.maximum(0, np.rint(out[:, offset]))
    out[:, ident] = np.clip(np.rint(out[:, ident]), 0, len(ids) - 1)
    cfg.output.mkdir(parents=True, exist_ok=False)
    stable_order = np.argsort(out[:, timestamp], kind="stable")
    np.savez_compressed(cfg.output / "trace.npz", generated=out,
                        timestamp_order=stable_order, fields=fields, id_values=ids,
                        train_min=codec.lo, train_max=codec.hi)
    torch.save({"generator": g.state_dict(), "discriminator": d.state_dict(),
                "g_optimizer": go.state_dict(), "d_optimizer": do.state_dict(),
                "train_support": torch.from_numpy(codec.support) if cfg.scale == "rank" else None},
               cfg.output / "model.pt")
    stats = lambda x: {"records": len(x), "write_fraction": float(x[:, op].mean()),
                       "mean_size_bytes": float(x[:, size].mean()),
                       "read_bytes": float(x[x[:, op] == 0, size].sum()),
                       "write_bytes": float(x[x[:, op] == 1, size].sum())}
    result = dict(config={k: str(v) if isinstance(v, Path) else v for k, v in vars(cfg).items()},
                  fields=fields, input_prefix_f64le_sha256=hashlib.sha256(raw.astype("<f8").tobytes()).hexdigest(),
                  train_rows=cut, validation_rows=len(valid), updates_per_epoch=updates, history=log,
                  train_seconds=train_s, generation_seconds=generate_s, torch_version=torch.__version__,
                  device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
                  validation=stats(valid), generated=stats(out),
                  final_mmd2_linear=mmd(norm(model_valid), norm(final_model_rows), rng, cfg.eval_rows))
    if cleaning is not None:
        result["training_window_cleaning"] = cleaning
    if uses_arrival_gaps:
        result["time_encoding"] = {"representation": "log1p of inter-arrival microseconds",
                                   "missing_previous_request_gap_seconds": fallback_gap,
                                   "generated_span_seconds": float(np.ptp(out[:, timestamp]))}
    (cfg.output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--schema", choices=SCHEMA, required=True)
    p.add_argument("--method", choices=METHODS, default="LLGAN")
    p.add_argument("--device", default="cuda")
    p.add_argument("--split", choices=("windows", "chronological"), default="windows")
    p.add_argument("--scale", choices=("minmax", "rank"), default="minmax")
    p.add_argument("--time-encoding", choices=("absolute", "log-iat"), default="absolute")
    p.add_argument("--sampling-manifest", type=Path,
                   help="Preserve original request adjacency when training on sampled windows")
    p.add_argument("--stochastic-opcode", action="store_true")
    p.add_argument("--match-train-write-ratio", action="store_true",
                   help="Rank generated opcode scores to apply the training-set write proportion at decoding")
    p.add_argument("--discriminator-feedback", action="store_true",
                   help="Feed the previous per-record score to the recurrent discriminator")
    p.add_argument("--zero-discriminator-feedback", action="store_true",
                   help="Feed zero in place of the previous score, preserving the discriminator architecture")
    p.add_argument("--normal-generator-output", action="store_true",
                   help="Initialize the generator output weights and bias from a standard normal distribution.")
    p.add_argument("--request-windows", action="store_true",
                   help="Generate per-volume signed address deltas and global interarrival times within windows")
    p.add_argument("--sequence-weight", type=float, default=0)
    p.add_argument("--kernel-weight", type=float, default=0,
                   help="Train the generator with an additional multiscale request-level MMD squared loss")
    p.add_argument("--transition-weight", type=float, default=0)
    p.add_argument("--split-steps", type=int, default=0,
                   help="Size of held-out blocks, a multiple of timestep, across window-size sweeps")
    p.add_argument("--trim-training-windows", type=float, default=0.0,
                   help="Drop training windows containing size or offset outside these symmetric quantiles")
    p.add_argument("--cuda-budget-mib", type=int, default=0)
    for name, default in (("records", 60000), ("generate", 1000000), ("epochs", 50),
                          ("steps", 12), ("width", 64), ("batch", 64), ("updates", 0),
                          ("g_rounds", 3), ("g_layers", 1), ("d_layers", 1),
                          ("eval_rows", 4096), ("seed", 1729), ("split_seed", 1204),
                          ("threads", 2)):
        p.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    for name, default in (("g-lr", .001), ("d-lr", .001), ("clip", .01), ("train-fraction", .8)):
        p.add_argument("--" + name, type=float, default=default)
    c = p.parse_args()
    if not 0 <= c.trim_training_windows < 0.5:
        p.error("training trim fraction must be between zero inclusive and one half exclusive")
    if c.output.exists():
        p.error("output already exists")
    if c.discriminator_feedback and c.method not in ("LLGAN", "WLLGAN"):
        p.error("discriminator feedback requires a recurrent discriminator")
    if c.zero_discriminator_feedback and not c.discriminator_feedback:
        p.error("zero discriminator feedback requires --discriminator-feedback")
    if not (0 < c.train_fraction < 1 and c.updates >= 0 and c.steps >= 3
            and min(c.sequence_weight, c.transition_weight, c.kernel_weight, c.cuda_budget_mib, c.split_steps) >= 0
            and min(c.records, c.generate, c.epochs, c.width, c.batch, c.g_rounds,
                    c.g_layers, c.d_layers, c.threads) > 0 and c.eval_rows >= 2):
        p.error("invalid run size or split")
    if c.split_steps % c.steps:
        p.error("held-out block size must be a multiple of timestep")
    if c.request_windows and (c.split != "windows" or c.time_encoding != "absolute"):
        p.error("request-window encoding requires the window split and its own time representation")
    run(c)
