"""A CUDA-graph implementation of the upstream deterministic DDIM schedule."""

import warnings

import torch


class DeviceDDIM:
    def __init__(self, diffusion, condition, shape, steps, use_graph=True):
        self.denoiser = diffusion.denoise_model
        self.condition = torch.empty_like(condition)
        self.noise = torch.empty(shape, device=condition.device, dtype=torch.float32)
        steps = max(2, min(steps, diffusion.timesteps))
        indices = torch.linspace(diffusion.timesteps - 1, 0, steps, device=condition.device).long()
        self.timesteps = tuple(indices[:, None].expand(-1, shape[0]).contiguous().unbind())
        alphas = diffusion.alphas_cumprod[indices].view(-1, 1, 1)
        self.signal = tuple(torch.sqrt(alphas).clamp(min=1e-12).unbind())
        self.residual = tuple(torch.sqrt((1 - alphas).clamp(min=1e-12)).unbind())
        self.direction = tuple(torch.sqrt((1 - alphas).clamp(min=0)).unbind())
        self.graph = None
        validation_noise = torch.linspace(-1, 1, self.noise.numel(), device=condition.device).reshape(shape)
        self.condition.copy_(condition)
        self.noise.copy_(validation_noise)
        expected = diffusion.ddim_sample_loop(shape, condition=condition, sample_steps=steps,
                                              eta=0, init_noise=validation_noise)[-1]
        tolerance = dict(rtol=1e-4, atol=2e-5)
        torch.testing.assert_close(self._denoise(), torch.from_numpy(expected).to(condition.device), **tolerance)
        if not use_graph:
            return
        try:
            with torch.cuda.device(condition.device):
                warmup = torch.cuda.Stream()
                warmup.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(warmup):
                    self._denoise()
                torch.cuda.current_stream().wait_stream(warmup)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    self.output = self._denoise()
                graph.replay()
                torch.testing.assert_close(self.output, torch.from_numpy(expected).to(condition.device), **tolerance)
                self.graph = graph
        except RuntimeError as error:
            warnings.warn(f"CUDA graph unavailable; using device-resident DDIM: {error}", RuntimeWarning)

    def _denoise(self):
        x = self.noise
        for i, step in enumerate(self.timesteps):
            predicted_noise = self.denoiser(x, step, condition=self.condition)
            estimate = (x - self.residual[i] * predicted_noise) / self.signal[i]
            if i + 1 == len(self.timesteps):
                return estimate
            x = self.signal[i + 1] * estimate + self.direction[i + 1] * predicted_noise

    def sample(self, condition):
        self.condition.copy_(condition)
        self.noise.normal_()
        if self.graph is None:
            return self._denoise()
        self.graph.replay()
        return self.output
