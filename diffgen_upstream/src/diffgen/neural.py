"""Per-field rolling forecasting models. No teacher forcing during generation."""
import math
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from .classifier import normalize
from .common import save_json


class Windows(Dataset):
    def __init__(self, x, window, horizon, stride=1):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.window, self.horizon, self.stride = window, horizon, stride
        self.n = (len(x) - window - horizon) // stride + 1
        if self.n <= 0:
            raise ValueError('trace shorter than input + output windows')

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        j = i * self.stride
        return self.x[j:j+self.window, None], self.x[j+self.window:j+self.window+self.horizon]


class Forecast(nn.Module):
    def __init__(self, kind, cfg):
        super().__init__()
        self.kind = kind
        dim = cfg['d_model']
        self.embed = nn.Linear(1, dim)
        if kind == 'Transformer':
            layer = nn.TransformerEncoderLayer(d_model=dim, nhead=cfg['heads'],
                       dim_feedforward=cfg['feedforward'], dropout=cfg['dropout'], batch_first=True)
            self.core = nn.TransformerEncoder(layer, num_layers=cfg['layers'], enable_nested_tensor=False)
            pe = torch.zeros(1, cfg['window'], dim)
            positions = torch.arange(cfg['window'])[:, None]
            frequencies = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.) / dim))
            pe[0, :, 0::2] = torch.sin(positions * frequencies)
            pe[0, :, 1::2] = torch.cos(positions * frequencies)
            self.register_buffer('positions', pe)
        elif kind in ['LSTM', 'RNN']:
            cls = nn.LSTM if kind == 'LSTM' else nn.RNN
            self.core = cls(input_size=dim, hidden_size=dim, num_layers=cfg['layers'],
                            dropout=cfg['dropout'], batch_first=True)
        else:
            raise ValueError(kind)
        self.head = nn.Linear(dim, cfg['step'])

    def forward(self, x):
        hidden = self.embed(x)
        if self.kind == 'Transformer':
            # Attention sees only the 200 input points, never any target points.
            hidden = self.core(hidden + self.positions[:, :x.shape[1]])
        else:
            hidden, _ = self.core(hidden)
        return self.head(hidden[:, -1])


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize()


def fit_generate(x, n, kind, cfg, seed, workdir, device='cuda'):
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('GPU is required; refusing a silent CPU fallback')
    device = torch.device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    # FP32, no mixed precision or TF32 for comparability between model types.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    z = normalize(x).astype('float32')
    loader = DataLoader(Windows(z, cfg['window'], cfg['step'], cfg['train_stride']),
                        batch_size=cfg['batch_size'], shuffle=True, num_workers=0)
    model = Forecast(kind, cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    workdir.mkdir(parents=True, exist_ok=True)
    checkpoint = workdir / 'checkpoint.pt'
    losses, completed, prior_seconds = [], 0, 0.
    if checkpoint.exists():
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        if ckpt['config'] != cfg or ckpt['kind'] != kind or ckpt['seed'] != seed:
            raise ValueError('checkpoint config mismatch')
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        losses, completed = ckpt['losses'], ckpt['completed_epochs']
        prior_seconds = ckpt['train_seconds']
        torch.set_rng_state(ckpt['rng_state'].cpu())
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all([s.cpu() for s in ckpt['cuda_rng_states']])
    sync(device)
    start = time.perf_counter()
    train_seconds = prior_seconds
    for epoch in range(completed, cfg['epochs']):
        model.train()
        total, seen = 0., 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = nn.functional.mse_loss(pred, yb)
            if not torch.isfinite(loss):
                raise RuntimeError('nonfinite training loss')
            loss.backward()
            optimizer.step()
            total += loss.detach().item() * len(xb)
            seen += len(xb)
        sync(device)
        losses.append(total / seen)
        train_seconds = prior_seconds + time.perf_counter() - start
        ckpt = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'kind': kind, 'config': cfg, 'seed': seed, 'losses': losses,
                'completed_epochs': epoch+1, 'train_seconds': train_seconds,
                'rng_state': torch.get_rng_state(),
                'cuda_rng_states': torch.cuda.get_rng_state_all() if device.type == 'cuda' else []}
        tmp = checkpoint.with_suffix('.tmp')
        torch.save(ckpt, tmp)
        tmp.replace(checkpoint)
        print(f'{kind} {workdir.name} epoch={epoch+1}/{cfg["epochs"]} loss={losses[-1]:.8f} train_seconds={train_seconds:.2f}', flush=True)
    model.eval()
    # Re-synthesis starts from the first context; 200 seed values are not copied
    # into the reported 10,000 synthetic records. Targets never enter rollouts.
    context = torch.tensor(z[:cfg['window']], device=device)[None, :, None]
    outputs = []
    sync(device)
    start = time.perf_counter()
    with torch.inference_mode():
        for _ in range(math.ceil(n / cfg['step'])):
            pred = model(context)
            if not torch.isfinite(pred).all():
                raise RuntimeError('nonfinite autoregressive output')
            outputs.append(pred[0])
            context = torch.cat([context[:, cfg['step']:], pred[:, :, None]], dim=1)
        generated = torch.cat(outputs)[:n].cpu().numpy().astype('float64')
    sync(device)
    generation_seconds = time.perf_counter() - start
    scale = float(np.std(x)) or 1.
    metadata = {'kind': kind, 'device': str(device), 'parameters': sum(p.numel() for p in model.parameters()),
                'config': cfg, 'losses': losses, 'train_seconds': train_seconds,
                'generation_seconds': generation_seconds, 'training_windows': len(loader.dataset),
                'batches_per_epoch': len(loader), 'rollout_steps': math.ceil(n / cfg['step']),
                'generation_context': 'first window; seed points excluded from generated output',
                'mean': float(np.mean(x)), 'std': scale}
    save_json(workdir / 'metadata.json', metadata)
    return generated * scale + np.mean(x), metadata


def generate_checkpoint(x,n,checkpoint_path,device='cuda'):
    """Roll out an existing model for sensitivity studies without retraining."""
    if device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    device=torch.device(device)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    checkpoint=torch.load(checkpoint_path,map_location=device,weights_only=False)
    cfg=checkpoint['config']
    model=Forecast(checkpoint['kind'],cfg).to(device)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    z=normalize(x).astype('float32')
    context=torch.tensor(z[:cfg['window']],device=device)[None,:,None]
    outputs=[]
    sync(device)
    start=time.perf_counter()
    with torch.inference_mode():
        for _ in range(math.ceil(n/cfg['step'])):
            pred=model(context)
            if not torch.isfinite(pred).all(): raise RuntimeError('nonfinite rollout')
            outputs.append(pred[0])
            context=torch.cat([context[:,cfg['step']:],pred[:,:,None]],dim=1)
        generated=torch.cat(outputs)[:n].cpu().numpy().astype('float64')
    sync(device)
    elapsed=time.perf_counter()-start
    return generated*(np.std(x) or 1.)+np.mean(x),{
        'generation_seconds':elapsed,'checkpoint':str(checkpoint_path),
        'completed_epochs':checkpoint['completed_epochs'],'rollout_steps':math.ceil(n/cfg['step']),
        'weights_reused':True,'timing_scope':'rollout and device synchronization; excludes checkpoint loading'}
