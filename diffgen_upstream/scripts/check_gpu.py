#!/usr/bin/env python3
"""One bounded forward/backward operation, plus environment evidence."""
import json
import platform
import sys
from pathlib import Path
import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'src'))
from diffgen.common import save_json

if not torch.cuda.is_available():
    raise RuntimeError('CUDA not available')
torch.manual_seed(2026)
x = torch.randn(256, 256, device='cuda', requires_grad=True)
loss = (x @ x.T).square().mean()
loss.backward()
torch.cuda.synchronize()
assert torch.isfinite(loss) and torch.isfinite(x.grad).all()
evidence = {'python': sys.version, 'platform': platform.platform(), 'torch': torch.__version__,
            'torch_cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
            'gpu': torch.cuda.get_device_name(0), 'capability': list(torch.cuda.get_device_capability(0)),
            'arch_list': torch.cuda.get_arch_list(), 'total_vram_bytes': torch.cuda.get_device_properties(0).total_memory,
            'forward_backward_loss': loss.item(), 'finite_gradients': True,
            'max_memory_allocated_bytes': torch.cuda.max_memory_allocated()}
save_json(root / 'evidence/gpu.json', evidence)
print(json.dumps(evidence, indent=2))
