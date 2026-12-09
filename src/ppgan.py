"""Independent progressive storage-grid GAN with pixel and histogram critics."""
import argparse
import ctypes
import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F


from ppgan_trace_input import msr


def grid(t, op, offset, length, slots, slot_seconds, chunks, days, chunk_bytes, cover):
    if not len(t) or not (len(t) == len(op) == len(offset) == len(length)):
        raise ValueError("empty or unequal input arrays")
    if not np.all(np.isfinite(t) & (t >= 0) & (length > 0) & (offset >= 0) & np.isin(op, [0, 1])):
        raise ValueError("invalid time, operation, address or size")
    day_slots = (86400 + slot_seconds - 1) // slot_seconds
    if slots > day_slots:
        raise ValueError("window longer than a day")
    day = (t / 86400).astype(np.int64)
    ix = day < days
    day, t, op, offset, length = (arr[ix] for arr in (day, t, op, offset, length))
    if not len(t):
        raise ValueError("no requests in selected days")
    end = offset + length - 1
    chunk_bytes = chunk_bytes or max(4096, -(-(int(end.max()) + 1) // (chunks * 4096)) * 4096)
    first, last = offset // chunk_bytes, (end // chunk_bytes if cover else offset // chunk_bytes)
    if np.any(last >= chunks):
        raise ValueError("chunk configuration excludes input addresses")
    time_slot = ((t - day * 86400) / slot_seconds).astype(np.int64)
    diff = np.zeros((days, 2, chunks + 1, day_slots), dtype=np.int64)
    np.add.at(diff, (day, op, first, time_slot), 1)
    np.add.at(diff, (day, op, last + 1, time_slot), -1)
    return np.cumsum(diff[:, :, :-1], axis=2), chunk_bytes, np.bincount(day, minlength=days)


def training_grid(cfg, chunks, slots):
    parameters = (slots, cfg.slot_seconds, chunks, cfg.days, cfg.chunk_bytes, cfg.cover)
    if cfg.grid_cache is None:
        return grid(*msr(cfg.input), *parameters)

    import fcntl

    source = cfg.input.resolve()
    fingerprint = source.stat()
    identity = (str(source), fingerprint.st_ino, fingerprint.st_size,
                fingerprint.st_mtime_ns, fingerprint.st_ctime_ns, parameters)
    key = hashlib.sha256(repr(identity).encode()).hexdigest()
    cfg.grid_cache.mkdir(parents=True, exist_ok=True)
    entry = cfg.grid_cache / key
    with (cfg.grid_cache / f"{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not entry.is_dir():
            grids, chunk_bytes, observed = grid(*msr(source), *parameters)
            info = source.stat()
            if (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns) != identity[1:5]:
                raise RuntimeError(f"training input changed while building the grid: {source}")
            with tempfile.TemporaryDirectory(dir=cfg.grid_cache) as work:
                pending = Path(work) / "grid"
                pending.mkdir()
                np.save(pending / "counts.npy", grids)
                (pending / "metadata.json").write_text(json.dumps([chunk_bytes, observed.tolist()]))
                pending.rename(entry)
            del grids
    chunk_bytes, observed = json.loads((entry / "metadata.json").read_text())
    return np.load(entry / "counts.npy", mmap_mode="r"), chunk_bytes, np.asarray(observed)


def lrelu(x):
    return F.leaky_relu(x, .01)


def pnorm(x, epsilon=1e-8):
    scale = torch.rsqrt(x.float().square().mean(dim=1, keepdim=True) + epsilon).to(x.dtype)
    return x * scale


class EqConv(nn.Conv2d):
    def reset_parameters(self):
        nn.init.normal_(self.weight)
        nn.init.zeros_(self.bias)
        self.scale = math.sqrt(2 / (self.in_channels * math.prod(self.kernel_size)))

    def forward(self, x):
        return self._conv_forward(x, self.weight * self.scale, self.bias)


class EqLinear(nn.Linear):
    def reset_parameters(self):
        nn.init.normal_(self.weight)
        nn.init.zeros_(self.bias)
        self.scale = math.sqrt(2 / self.in_features)

    def forward(self, x):
        return F.linear(x, self.weight * self.scale, self.bias)


class GrowG(nn.Module):
    def __init__(self, base, channels, zdim, stages, head="relu"):
        super().__init__()
        self.channels, self.base, self.head = channels, base, head
        self.initial = EqLinear(zdim, channels * math.prod(base))
        self.conv = EqConv(channels, channels, 3, padding=1)
        self.blocks = nn.ModuleList(nn.ModuleList(EqConv(channels, channels, 3, padding=1)
                                                   for _ in range(2)) for _ in range(stages-1))
        self.out = nn.ModuleList(EqConv(channels, 2, 1) for _ in range(stages))

    def to_grid(self, features, stage):
        logits = self.out[stage](features).float()
        if self.head == "sigmoid":
            return logits.sigmoid()
        bounded = logits.relu().clamp_max(1)
        if self.head == "sparse":
            # Keep the clipped ReLU output and allow a dead or saturated cell
            # to recover during training.
            straight_through = lrelu(logits)
            return straight_through + (bounded - straight_through).detach()
        return bounded

    def forward(self, z, stage, alpha):
        x = pnorm(lrelu(self.initial(z).reshape(-1, self.channels, *self.base)))
        x = pnorm(lrelu(self.conv(x)))
        old = None
        for i in range(stage):
            if i == stage - 1 and alpha < 1:
                old = F.interpolate(self.to_grid(x, i), scale_factor=2, mode="nearest")
                if alpha == 0:
                    return old
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            for conv in self.blocks[i]:
                x = pnorm(lrelu(conv(x)))
        new = self.to_grid(x, stage)
        return torch.lerp(old, new, alpha) if old is not None else new


class GrowD(nn.Module):
    def __init__(self, base, channels, stages, norm_epsilon=1e-8):
        super().__init__()
        self.norm_epsilon = norm_epsilon
        self.ins = nn.ModuleList(EqConv(2, channels, 1) for _ in range(stages))
        self.blocks = nn.ModuleList(nn.ModuleList(EqConv(channels, channels, 3, padding=1)
                                                   for _ in range(2)) for _ in range(stages-1))
        self.end = EqConv(channels, channels, 3, padding=1)
        self.head = EqLinear(channels * math.prod(base), 1)

    def forward(self, image, stage, alpha):
        x = pnorm(lrelu(self.ins[stage](image)), self.norm_epsilon)
        for i in range(stage-1, -1, -1):
            if i == stage-1 and alpha == 0:
                x = pnorm(lrelu(self.ins[i](F.avg_pool2d(image, 2))), self.norm_epsilon)
                continue
            for conv in self.blocks[i]:
                x = pnorm(lrelu(conv(x)), self.norm_epsilon)
            x = F.avg_pool2d(x, 2)
            if i == stage-1 and alpha < 1:
                old = pnorm(lrelu(self.ins[i](F.avg_pool2d(image, 2))), self.norm_epsilon)
                x = torch.lerp(old, x, alpha)
        return self.head(pnorm(lrelu(self.end(x)), self.norm_epsilon).flatten(1)).flatten()


def soft_hist(x, bins):
    """Linearly split each value between adjacent bins; preserve mass per channel."""
    x = x.float().flatten(2).clamp(0, 1) * (bins - 1)
    cells = x.shape[-1]
    # Independent histograms for short spatial tiles avoid hot atomic
    # addresses on grids with millions of identical zero values.
    tile = min(2048, cells)
    if cells % tile:
        tile = cells
    x = x.unflatten(-1, (-1, tile))
    first = x.long()
    fraction = x - first
    h = x.new_zeros((*x.shape[:-1], bins))
    h = h.scatter_add(-1, first, 1 - fraction)
    h = h.scatter_add(-1, (first + 1).clamp(max=bins - 1), fraction)
    return h.sum(dim=-2) / cells


class HistD(nn.Module):
    def __init__(self, bins, channels, sqrt_mass=False, tanh_probability=False):
        super().__init__()
        self.bins = bins
        self.sqrt_mass = sqrt_mass
        self.tanh_probability = tanh_probability
        layers = []
        for i in range(10):
            layers.extend((nn.Conv1d(2 if i == 0 else channels, channels, 3, padding=1),
                           nn.LeakyReLU(.01)))
        self.body = nn.Sequential(*layers, nn.Flatten(), nn.Linear(channels * bins, 1))
        for layer in self.body:
            if isinstance(layer, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        mass = soft_hist(x, self.bins)
        if self.sqrt_mass:
            # Most cells are empty. Square-root masses give rare count bins
            # more influence without changing the bins or their support.
            mass = (mass + 1e-6).sqrt() - 1e-3
        score = self.body(mass).flatten()
        if self.tanh_probability:
            # (tanh(score) + 1) / 2 == sigmoid(2 * score). Feed
            # the equivalent logits to softplus so rounding at +/-1
            # cannot erase the gradient of the cross-entropy.
            return 2 * score.float()
        return score.tanh()


def resize_batch(full, shape):
    if full.shape[-2:] == shape:
        return np.ascontiguousarray(full)
    h, w = shape
    return np.asarray([[np.asarray(Image.fromarray(ch).resize((w, h), Image.Resampling.BILINEAR))
                        for ch in window] for window in full], dtype=np.float32)


def count_matching(real, fake, log_cap):
    """Compare minibatch count, sparsity and address/time profiles in each channel."""
    def summaries(image):
        counts = torch.expm1(image * log_cap)
        occupancy = counts / (.25 + counts)
        reduce = (0, 2, 3)
        return [
            counts.mean(dim=reduce).log1p(),
            (100 * occupancy.mean(dim=reduce)).log1p(),
            counts.square().mean(dim=reduce).log1p(),
            counts.mean(dim=(0, 3)).log1p(),
            counts.mean(dim=(0, 2)).log1p(),
        ]
    return sum(F.l1_loss(target, pred) for target, pred in zip(summaries(real), summaries(fake)))


def locality_matching(real, fake, log_cap):
    """Match the overlap of active address blocks across adjacent time slots."""
    def persistence(image):
        counts = torch.expm1(image * log_cap)
        active = counts / (.25 + counts)
        previous, following = active[..., :-1], active[..., 1:]
        overlap = (previous * following).sum(dim=(-2, -1))
        exposure = (previous + following).sum(dim=(-2, -1))
        return 2 * overlap / exposure.clamp_min(1)

    return F.l1_loss(persistence(real).mean(dim=0), persistence(fake).mean(dim=0))


def backward_gradient_penalty(critic, real, fake, stage, alpha, mixed, weight, microbatch):
    """Accumulate the same per-item penalty while bounding the retained graph."""
    count = len(real)
    eps = torch.rand(count, 1, 1, 1, device=real.device)
    combined = eps * real + (1 - eps) * fake
    accumulated = combined.new_zeros(())
    for group in combined.split(microbatch or count):
        group.requires_grad_()
        with torch.autocast(real.device.type, dtype=torch.bfloat16, enabled=mixed):
            score = critic(group, stage, alpha).float()
        gradient, = torch.autograd.grad(score.sum(), group, create_graph=True)
        penalty = (gradient.flatten(1).norm(dim=1) - 1).square().sum() / count
        (weight * penalty).backward()
        accumulated += penalty.detach()
    return accumulated


def train(cfg):
    if cfg.trim_cpu_heap:
        # Keep convolution execution plans from accumulating in each parallel worker.
        os.environ.setdefault("TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT", "128")
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = torch.device(cfg.device)
    mixed = device.type == "cuda" and cfg.amp
    if device.type == "cuda" and cfg.allocator_mib:
        index = torch.cuda.current_device() if device.index is None else device.index
        total_bytes = torch.cuda.get_device_properties(index).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1., cfg.allocator_mib * 2**20 / total_bytes), index)
    scale = 2 ** (cfg.stages-1)
    chunks, slots = cfg.base_chunks * scale, cfg.base_slots * scale
    grids, chunk_bytes, observed = training_grid(cfg, chunks, slots)
    train_days = cfg.days - cfg.holdout
    if not (observed[:train_days].sum() and observed[train_days:].sum()):
        raise ValueError(f"empty training or held-out days: {observed.tolist()}")
    log_cap = np.log1p(grids[:train_days].max())
    train_address_support = None
    if cfg.address_support_weight:
        supported = np.any(grids[:train_days] > 0, axis=(0, 3))
        train_address_support = torch.as_tensor(supported, device=device)
    norm = lambda x: np.clip(np.rint(np.log1p(x) / log_cap * 255), 0, 255).astype(np.float32) / 255
    positions = list(range(0, grids.shape[-1] - slots + 1, cfg.stride))
    train_windows = np.asarray([(day, start) for day in range(train_days) for start in positions])
    g = GrowG((cfg.base_chunks, cfg.base_slots), cfg.channels, cfg.zdim, cfg.stages, cfg.head).to(device)
    d = GrowD((cfg.base_chunks, cfg.base_slots), cfg.channels, cfg.stages, cfg.critic_norm_epsilon).to(device)
    go = torch.optim.Adam(g.parameters(), lr=cfg.lr)
    do = torch.optim.Adam(d.parameters(), lr=cfg.lr)
    noise = lambda n: torch.rand(n, cfg.zdim, device=device) * 2 - 1
    run_config = {k: str(v) if isinstance(v, Path) else v for k,v in vars(cfg).items()
                  if k not in ("resume", "resume_from", "invocation_updates", "checkpoint_every",
                               "resume_mixed_precision", "stop_after_stage", "allocator_mib",
                               "yield_file", "trim_cpu_heap", "grid_cache", "split_critic_backward", "stop_collapsed")
                  and not (k == "fixed_holdout" and not v)}
    checksum = hashlib.sha256(memoryview(np.ascontiguousarray(grids, dtype="<i8"))).hexdigest()
    checkpoint = cfg.output / "stage.latest.pt"
    history, begin_stage, begin_step, session_updates = [], 0, 0, 0
    saved = None
    trim_heap = getattr(ctypes.CDLL(None), "malloc_trim", None) if cfg.trim_cpu_heap else None

    def restore_random(snapshot):
        rng.bit_generator.state = snapshot["numpy_rng"]
        torch.set_rng_state(snapshot["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(snapshot["cuda_rng"], device)

    def store(stage, completed_steps, h, ho, progress):
        pending = cfg.output / "stage.latest.tmp"
        torch.save(dict(generator=g.state_dict(), pixel=d.state_dict(), histogram=h.state_dict(),
                        g_optimizer=go.state_dict(), d_optimizer=do.state_dict(), h_optimizer=ho.state_dict(),
                        stage=stage, completed_steps=completed_steps, history=history,
                        chunk_bytes=chunk_bytes, train_log_cap=float(log_cap), grid_sha256=checksum,
                        config=run_config, numpy_rng=rng.bit_generator.state,
                        torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None),
                   pending)
        pending.replace(checkpoint)
        if trim_heap:
            trim_heap(0)
        progress_tmp = cfg.output / "progress.tmp"
        progress_tmp.write_text(json.dumps(progress, indent=2, allow_nan=False)+"\n")
        progress_tmp.replace(cfg.output / "progress.json")

    if cfg.resume or cfg.resume_from:
        saved = torch.load(cfg.resume_from or checkpoint, map_location="cpu", weights_only=True)
        saved_config = {"amp": False, "moment_weight": 0.0, "histogram_sqrt_mass": False,
                        "histogram_tanh_probability": False, "carry_histogram_critic": False,
                        "address_support_weight": 0.0, "critic_norm_epsilon": 1e-8,
                        "locality_weight": 0.0, "address_profile_weight": 0.0, **saved["config"]}
        if cfg.resume_mixed_precision:
            if saved_config["amp"] == run_config["amp"]:
                raise ValueError("resume precision override requires a different precision")
            saved_config["amp"] = run_config["amp"]
        saved_config["gp_microbatch"] = run_config["gp_microbatch"]
        if cfg.resume_from:
            saved_config["output"] = run_config["output"]
        if saved_config != run_config or saved["grid_sha256"] != checksum:
            raise ValueError("data or training configuration differs from checkpoint")
        g.load_state_dict(saved["generator"])
        d.load_state_dict(saved["pixel"])
        go.load_state_dict(saved["g_optimizer"])
        do.load_state_dict(saved["d_optimizer"])
        history = saved["history"]
        begin_stage, begin_step = saved["stage"], saved["completed_steps"]
        if cfg.stop_after_stage is not None and begin_stage > cfg.stop_after_stage:
            raise ValueError("checkpoint has passed the scheduled stage")
        restore_random(saved)
    if not cfg.resume:
        cfg.output.mkdir(parents=True, exist_ok=False)
    h = ho = None
    cache = None
    for stage in range(begin_stage, cfg.stages):
        # Cache paper-style bilinear copies on CPU per stage; full-size float grids
        # are streamed by minibatch to avoid retaining overlapping giant windows.
        shape = (cfg.base_chunks * 2**stage, cfg.base_slots * 2**stage)
        unsupported = None
        if train_address_support is not None:
            unsupported = ~train_address_support.reshape(2, shape[0], -1).any(dim=-1)
        def batch(index):
            return norm(np.stack([grids[day, :, :, start:start+slots] for day, start in train_windows[index]]))
        cache = None
        if shape != (chunks, slots):
            cache = np.empty((len(train_windows), 2, *shape), dtype=np.float32)
            for start in range(0, len(train_windows), cfg.batch):
                stop = min(len(train_windows), start + cfg.batch)
                cache[start:stop] = resize_batch(batch(np.arange(start, stop)), shape)
        if trim_heap:
            trim_heap(0)
        if h is None or not cfg.carry_histogram_critic:
            h = HistD(cfg.bins, cfg.channels, cfg.histogram_sqrt_mass, cfg.histogram_tanh_probability).to(device)
            ho = torch.optim.Adam(h.parameters(), lr=cfg.lr)
        if saved is not None and stage == begin_stage:
            h.load_state_dict(saved["histogram"])
            ho.load_state_dict(saved["h_optimizer"])
            restore_random(saved)
        began = time.monotonic()
        for step in range(begin_step if stage == begin_stage else 0, cfg.steps_per_stage):
            alpha = 1. if stage == 0 else min(1., step / max(1, cfg.fade_steps))
            index = rng.integers(len(train_windows), size=cfg.batch)
            real = torch.as_tensor(cache[index] if cache is not None else batch(index), device=device)
            do.zero_grad(set_to_none=True)
            ho.zero_grad(set_to_none=True)
            if cfg.split_critic_backward:
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed):
                    with torch.no_grad():
                        fake = g(noise(cfg.batch), stage, alpha).float()
                    dr = d(real, stage, alpha).float()
                    pixel_real = F.softplus(-dr).mean() / 2 - cfg.w * dr.mean()
                    hist_real = F.softplus(-h(real).float()).mean() / 2
                (pixel_real + hist_real).backward()
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed):
                    df = d(fake, stage, alpha).float()
                    pixel_fake = F.softplus(df).mean() / 2 + cfg.w * df.mean()
                    hist_fake = F.softplus(h(fake).float()).mean() / 2
                (pixel_fake + hist_fake).backward()
                pixel = pixel_real.detach() + pixel_fake.detach()
                hist = hist_real.detach() + hist_fake.detach()
            else:
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed):
                    with torch.no_grad():
                        fake = g(noise(cfg.batch), stage, alpha).float()
                    dr, df = d(real, stage, alpha).float(), d(fake, stage, alpha).float()
                    pixel = ((F.softplus(-dr).mean() + F.softplus(df).mean()) / 2
                             + cfg.w * (df.mean() - dr.mean()))
                    hist = (F.softplus(-h(real).float()).mean() + F.softplus(h(fake).float()).mean()) / 2
                (pixel + hist).backward()
            gp = backward_gradient_penalty(d, real, fake, stage, alpha, mixed, cfg.w * cfg.gp,
                                           cfg.gp_microbatch)
            pixel = pixel.detach() + cfg.w * cfg.gp * gp
            do.step()
            ho.step()
            d.requires_grad_(False)
            h.requires_grad_(False)
            go.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed):
                generated = g(noise(cfg.batch), stage, alpha).float()
                score = d(generated, stage, alpha).float()
                gloss = (F.softplus(-score).mean() - cfg.w * score.mean()
                         + F.softplus(-h(generated).float()).mean())
            matching = count_matching(real, generated, log_cap) if cfg.moment_weight else gloss.new_zeros(())
            gloss = gloss + cfg.moment_weight * matching
            if cfg.address_profile_weight:
                # Preserve the read and write address distributions separately.
                def address_mass(grid):
                    mass = torch.expm1(grid.float() * log_cap).sum(dim=(0, 3))
                    return mass / mass.sum(dim=1, keepdim=True).clamp_min(1)
                profile_error = (address_mass(real) - address_mass(generated)).abs().sum(dim=1).mean() / 2
                gloss = gloss + cfg.address_profile_weight * profile_error
            locality = None
            if cfg.locality_weight:
                locality = locality_matching(real, generated, log_cap)
                gloss = gloss + cfg.locality_weight * locality
            support_loss = gloss.new_zeros(())
            if unsupported is not None:
                counts_by_address = torch.expm1(generated * log_cap).sum(dim=(0, 3))
                unsupported_mass = (counts_by_address * unsupported).sum(dim=1)
                support_loss = (unsupported_mass / counts_by_address.sum(dim=1).clamp_min(1)).mean()
                gloss = gloss + cfg.address_support_weight * support_loss
            gloss.backward()
            go.step()
            d.requires_grad_(True)
            h.requires_grad_(True)
            record = dict(stage=stage, step=step+1, shape=shape, alpha=alpha, pixel_loss=float(pixel.detach()),
                          histogram_loss=float(hist.detach()), g_loss=float(gloss.detach()),
                          gp=float(gp.detach()), count_matching=float(matching.detach()))
            if unsupported is not None:
                record["unsupported_address_mass_loss"] = float(support_loss.detach())
            if locality is not None:
                record["temporal_locality_loss"] = float(locality.detach())
            if not np.isfinite([record[k] for k in ("pixel_loss", "histogram_loss", "g_loss", "gp",
                                                      "count_matching")]).all():
                raise FloatingPointError(f"non-finite losses: {record}")
            history.append(record)
            session_updates += 1
            yield_requested = cfg.yield_file is not None and cfg.yield_file.exists()
            segment_done = yield_requested or (cfg.invocation_updates and session_updates >= cfg.invocation_updates)
            finish_stage = step + 1 == cfg.steps_per_stage
            if segment_done or finish_stage or (step + 1) % cfg.checkpoint_every == 0:
                progress = dict(record, stage_seconds=time.monotonic() - began)
                # Check only the full-resolution network after fade-in. The
                # fixed latent draws and first development window consume no training RNG.
                if cfg.stop_collapsed and stage == cfg.stages - 1 and (step + 1) % 16 == 0 and step >= cfg.fade_steps:
                    generator = torch.Generator(device=device).manual_seed(1204)
                    with torch.no_grad():
                        channel_counts = []
                        for _ in range(4):
                            z = torch.rand(1, cfg.zdim, generator=generator, device=device) * 2 - 1
                            output = g(z, stage, 1.).float()
                            channel_counts.append(torch.expm1(output * log_cap).round().sum((0, 2, 3)).cpu().tolist())
                    reference = grids[train_days, :, :, :slots].sum(axis=(1, 2))
                    empty = [all(pair[i] == 0 for pair in channel_counts) and reference[i] > 0 for i in (0, 1)]
                    marker = cfg.output / "development-probe.json"
                    previous = json.loads(marker.read_text()) if marker.exists() else {}
                    streaks = [int(bad) * (1 + (previous.get("streaks", [0, 0])[i]
                               if previous.get("step") == step + 1 - 16 else 0)) for i, bad in enumerate(empty)]
                    probe = dict(step=step + 1, stage=stage, counts=channel_counts,
                                 reference=reference.tolist(), streaks=streaks)
                    pending_probe = marker.with_suffix(".tmp")
                    pending_probe.write_text(json.dumps(probe))
                    pending_probe.replace(marker)
                    if max(streaks) >= 3 and not finish_stage:
                        store(stage, step + 1, h, ho, progress)
                        stopped = cfg.output / "pruned.json"
                        pending_stop = stopped.with_suffix(".tmp")
                        pending_stop.write_text(json.dumps(dict(probe=probe, reason="最高分辨率连续三次验证中，四个固定样本同一读写通道全部为零，开发窗该通道有活动。"), ensure_ascii=False))
                        pending_stop.replace(stopped)
                        return
                if device.type == "cuda":
                    progress["peak_cuda_mib"] = torch.cuda.max_memory_reserved(device) / 2**20
                    progress["cuda_reserved_mib"] = torch.cuda.memory_reserved(device) / 2**20
                store(stage, step + 1, h, ho, progress)
                if segment_done and not (finish_stage and stage == cfg.stages-1):
                    print(json.dumps(dict(progress, state="checkpointed")), flush=True)
                    return
        progress = dict(history[-1], stage_seconds=time.monotonic() - began)
        if device.type == "cuda":
            progress["peak_cuda_mib"] = torch.cuda.max_memory_reserved(device) / 2**20
        print(json.dumps(progress), flush=True)
        if cfg.stop_after_stage == stage and stage < cfg.stages - 1:
            return
    with torch.no_grad():
        synth = np.concatenate([g(noise(min(cfg.batch, cfg.samples-i)), cfg.stages-1, 1.).cpu().numpy()
                                for i in range(0, cfg.samples, cfg.batch)])
    held_windows = [(day, start) for day in range(train_days, cfg.days) for start in positions]
    idx = rng.choice(len(held_windows), size=min(cfg.samples, len(held_windows)), replace=False)
    if cfg.fixed_holdout:
        held_windows = [(day, start) for day in range(train_days, cfg.days)
                        for start in range(0, grids.shape[-1] - slots + 1, slots)]
        if len(held_windows) != len(synth):
            raise ValueError("--samples must equal the number of fixed held-out windows")
        idx = range(len(held_windows))
    real = np.stack([grids[day, :, :, start:start+slots] for day, start in
                     (held_windows[i] for i in idx)])
    synth_counts = np.rint(np.expm1(synth.astype(np.float64) * log_cap)).astype(np.int64)
    def stats(x):
        total = x.sum(axis=(0, 2, 3))
        return dict(mean_counts=x.mean(axis=(0,2,3)).tolist(), std_counts=x.std(axis=(0,2,3)).tolist(),
                    active_fraction=(x > 0).mean(axis=(0,2,3)).tolist(),
                    write_fraction=float(total[1] / total.sum()) if total.sum() else None)
    np.savez_compressed(cfg.output / "samples.npz", generated_counts=synth_counts,
                        generated_normalized=synth, heldout_counts=real,
                        heldout_day_and_slot=np.asarray([held_windows[i] for i in idx]))
    torch.save(dict(generator=g.state_dict(), pixel=d.state_dict(), histogram=h.state_dict(),
                    g_optimizer=go.state_dict(), d_optimizer=do.state_dict()), cfg.output / "model.pt")
    result = dict(config=run_config,
                  chunk_bytes=chunk_bytes, channels=["read", "write"], shape=[2, chunks, slots],
                  records_per_day=observed.tolist(), train_windows=len(train_windows), heldout_windows=len(real),
                  grid_sha256=checksum,
                  train_log_cap=float(log_cap), heldout_stats=stats(real), generated_stats=stats(synth_counts),
                  device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
                  history=history)
    (cfg.output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--amp", action="store_true", help="CUDA BF16 convolution, FP32 histogram and loss")
    p.add_argument("--fixed-holdout", action="store_true",
                   help="Pair generated samples with non-overlapping windows in chronological order")
    p.add_argument("--stop-collapsed", action="store_true", help="Prune repeated full-resolution channel collapse on development probes")
    p.add_argument("--address-profile-weight", type=float, default=0., help="Weight for per-operation address marginal matching")
    p.add_argument("--stop-after-stage", type=int, choices=range(7),
                   help="Exit after saving the specified zero-based stage")
    p.add_argument("--allocator-mib", type=int, default=0,
                   help="Limit the PyTorch CUDA allocator for this invocation")
    p.add_argument("--yield-file", type=Path, help="Save a checkpoint and exit when this file appears")
    p.add_argument("--trim-cpu-heap", action="store_true",
                   help="Limit convolution plan cache and release unused CPU heap during training")
    p.add_argument("--split-critic-backward", action="store_true",
                   help="Accumulate real and generated critic gradients before the same optimizer step")
    p.add_argument("--grid-cache", type=Path,
                   help="Share preprocessed read-only grids across training workers")
    p.add_argument("--head", choices=("relu", "sigmoid", "sparse"), default="relu")
    p.add_argument("--histogram-sqrt-mass", action="store_true",
                   help="Keep the histogram architecture and give low-mass count bins more influence.")
    p.add_argument("--histogram-tanh-probability", action="store_true",
                   help="Compute BCE from the logits of the histogram critic's shifted tanh probability.")
    p.add_argument("--carry-histogram-critic", action="store_true",
                   help="Keep the fixed-size histogram critic and its optimizer across progressive stages.")
    p.add_argument("--critic-norm-epsilon", type=float, default=1e-8,
                   help="Stabilizer for channel RMS normalization in the pixel critic")
    p.add_argument("--cover", action=argparse.BooleanOptionalAction, default=True,
                   help="count overlaps with every chunk touched; off counts only starting chunk")
    for name, value in (("stages", 7), ("base_chunks", 32), ("base_slots", 4),
                        ("days", 7), ("holdout", 2), ("slot_seconds", 150), ("stride", 16),
                        ("chunk_bytes", 0), ("channels", 16), ("bins", 32), ("zdim", 128),
                        ("steps_per_stage", 120), ("fade_steps", 60), ("batch", 4),
                        ("samples", 8), ("threads", 2), ("seed", 1729),
                        ("invocation_updates", 0), ("checkpoint_every", 8), ("gp_microbatch", 0)):
        p.add_argument("--" + name.replace("_", "-"), type=int, default=value)
    for name, value in (("lr", .001), ("w", 1.), ("gp", 10.), ("moment-weight", 0.),
                        ("address-support-weight", 0.), ("locality-weight", 0.)):
        p.add_argument("--" + name, type=float, default=value)
    resume = p.add_mutually_exclusive_group()
    resume.add_argument("--resume", action="store_true")
    resume.add_argument("--resume-from", type=Path, help="Continue a saved run in a new directory")
    p.add_argument("--resume-mixed-precision", action="store_true",
                   help="Allow a saved run to resume at a different CUDA autocast setting")
    c = p.parse_args()
    if (c.output.exists() != c.resume or (c.output / "result.json").exists()
        or not (1 <= c.stages <= 7 and 0 < c.holdout < c.days) or c.invocation_updates < 0
        or c.allocator_mib < 0 or not 0 <= c.gp_microbatch <= c.batch
        or c.resume_mixed_precision and not (c.resume or c.resume_from)
        or not (0 <= c.fade_steps < c.steps_per_stage) or c.bins < 2 or c.chunk_bytes < 0
        or not (math.isfinite(c.critic_norm_epsilon) and c.critic_norm_epsilon > 0)
        or min(c.moment_weight, c.address_support_weight) < 0
        or not (math.isfinite(c.address_profile_weight) and c.address_profile_weight >= 0)
        or not (math.isfinite(c.locality_weight) and c.locality_weight >= 0)
        or (c.locality_weight and c.base_slots < 2)
        or min(c.base_chunks, c.base_slots, c.slot_seconds, c.stride, c.samples, c.batch,
               c.channels, c.zdim, c.threads, c.checkpoint_every) <= 0):
        p.error("output state does not match --resume or invalid grid/training parameters")
    train(c)
