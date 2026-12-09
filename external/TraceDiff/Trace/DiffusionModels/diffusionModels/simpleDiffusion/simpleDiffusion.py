import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '../../../..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from Trace.DiffusionModels.utils.networkHelper import extract
from Trace.DiffusionModels.diffusionModels.simpleDiffusion.varianceSchedule import VarianceSchedule
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

class DiffusionModel(nn.Module):
    def __init__(self, schedule_name="linear_beta_schedule", timesteps=1000,
                 beta_start=0.0001, beta_end=0.02, denoise_model=None):
        super(DiffusionModel, self).__init__()
        self.denoise_model = denoise_model
        variance_schedule_func = VarianceSchedule(
            schedule_name=schedule_name,
            beta_start=beta_start,
            beta_end=beta_end
        )
        self.timesteps = timesteps

        betas = variance_schedule_func(timesteps)

        self.register_buffer('betas', betas)
        self.register_buffer('alphas', 1. - betas)
        self.register_buffer('alphas_cumprod', torch.cumprod(1. - betas, dim=0))

        alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)

        self.register_buffer('sqrt_recip_alphas', torch.sqrt(1.0 / self.alphas))
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(self.alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod',
                            torch.sqrt(1. - self.alphas_cumprod))

        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - self.alphas_cumprod)
        posterior_variance[0] = betas[0]
        self.register_buffer('posterior_variance', posterior_variance)

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_start.shape
        )
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def compute_loss(self, x_start, t, noise=None, loss_type="l2", condition=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        predicted_noise = self.denoise_model(x_noisy, t, condition=condition)

        if loss_type == 'l1':
            loss = F.l1_loss(noise, predicted_noise)
        elif loss_type == 'l2':
            loss = F.mse_loss(noise, predicted_noise)
        elif loss_type == "huber":
            loss = F.smooth_l1_loss(noise, predicted_noise)
        else:
            raise NotImplementedError()
        return loss

    @torch.no_grad()
    def p_sample(self, x, t, t_index, condition=None):
        betas_t = extract(self.betas, t, x.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x.shape
        )
        sqrt_recip_alphas_t = torch.sqrt(1.0 / extract(self.alphas, t, x.shape))

        model_mean = sqrt_recip_alphas_t * (
            x - betas_t * self.denoise_model(x, t, condition=condition)
            / sqrt_one_minus_alphas_cumprod_t
        )

        if t_index == 0:
            return model_mean
        else:
            posterior_variance_t = extract(self.posterior_variance, t, x.shape)
            noise = torch.randn_like(x)
            return model_mean + torch.sqrt(posterior_variance_t) * noise

    @torch.no_grad()
    def p_sample_loop(self, shape, condition=None, sample_steps=None, init_noise=None):


        device = next(self.denoise_model.parameters()).device
        b = shape[0]
        if init_noise is None:
            img = torch.randn(shape, device=device)
        else:
            img = init_noise.to(device=device, dtype=torch.float32).clone()
            if tuple(img.shape) != tuple(shape):
                raise ValueError(f"init_noise shape mismatch: got {tuple(img.shape)} expected {tuple(shape)}")


        if sample_steps is None or sample_steps >= self.timesteps:
            time_steps = list(reversed(range(0, self.timesteps)))
            total_steps = self.timesteps
        else:

            indices = list(range(0, self.timesteps, self.timesteps // sample_steps))
            if indices[-1] != 0:
                indices.append(0)
            time_steps = list(reversed(indices))
            total_steps = len(time_steps)

        imgs = []
        for i, t_idx in enumerate(tqdm(
            time_steps,
            desc='sampling loop time step',
            total=total_steps
        )):
            t = torch.full((b,), t_idx, device=device, dtype=torch.long)
            is_last_step = (i == total_steps - 1)

            img = self.p_sample(
                img,
                t,
                t_index=0 if is_last_step else 1,
                condition=condition
            )

            if i == total_steps - 1:
                imgs.append(img.cpu().numpy())

        return imgs

    @torch.no_grad()
    def ddim_sample_loop(self, shape, condition=None, sample_steps=50, eta=0.0, init_noise=None):


        device = next(self.denoise_model.parameters()).device
        b = shape[0]
        if init_noise is None:
            x = torch.randn(shape, device=device)
        else:
            x = init_noise.to(device=device, dtype=torch.float32).clone()
            if tuple(x.shape) != tuple(shape):
                raise ValueError(f"init_noise shape mismatch: got {tuple(x.shape)} expected {tuple(shape)}")

        sample_steps = max(2, min(sample_steps, self.timesteps))
        times = torch.linspace(self.timesteps - 1, 0, sample_steps, device=device).long()

        for i in range(len(times) - 1):
            t = times[i]
            t_next = times[i + 1]
            t_batch = torch.full((b,), t.item(), device=device, dtype=torch.long)

            pred_noise = self.denoise_model(x, t_batch, condition=condition)

            alpha_t = self.alphas_cumprod[t].view(1, 1).to(device)
            alpha_next = self.alphas_cumprod[t_next].view(1, 1).to(device)

            sqrt_alpha_t = torch.sqrt(alpha_t)
            sqrt_one_minus_alpha_t = torch.sqrt(torch.clamp(1.0 - alpha_t, min=1e-12))
            x0 = (x - sqrt_one_minus_alpha_t * pred_noise) / torch.clamp(sqrt_alpha_t, min=1e-12)

            sigma = (
                eta
                * torch.sqrt(torch.clamp((1 - alpha_next) / (1 - alpha_t), min=1e-12))
                * torch.sqrt(torch.clamp(1 - alpha_t / alpha_next, min=0.0))
            )

            c = torch.sqrt(torch.clamp(1 - alpha_next - sigma ** 2, min=0.0))
            noise = torch.randn_like(x) if eta > 0 else torch.zeros_like(x)
            x = torch.sqrt(alpha_next) * x0 + c * pred_noise + sigma * noise


        t_final = torch.full((b,), times[-1].item(), device=device, dtype=torch.long)
        pred_noise = self.denoise_model(x, t_final, condition=condition)
        alpha_final = self.alphas_cumprod[times[-1]].view(1, 1).to(device)
        x = (x - torch.sqrt(torch.clamp(1 - alpha_final, min=1e-12)) * pred_noise) / \
            torch.clamp(torch.sqrt(alpha_final), min=1e-12)

        return [x.cpu().numpy()]

    @torch.no_grad()
    def sample(self, image_size, batch_size=16, channels=5, condition=None, sample_steps=None,
               sampler="ddpm", ddim_eta=0.0, init_noise=None):
        shape = (batch_size, channels, image_size)
        if sampler.lower() == "ddim":
            ddim_steps = sample_steps if sample_steps is not None else min(50, self.timesteps)
            return self.ddim_sample_loop(
                shape=shape,
                condition=condition,
                sample_steps=ddim_steps,
                eta=ddim_eta,
                init_noise=init_noise,
            )
        return self.p_sample_loop(
            shape=shape,
            condition=condition,
            sample_steps=sample_steps,
            init_noise=init_noise,
        )

    def forward(self, mode, **kwargs):
        if mode == "train":
            if "x_start" and "t" in kwargs.keys():
                condition = kwargs.get("condition", None)
                loss_type = kwargs.get("loss_type", "l2")
                noise = kwargs.get("noise", None)
                return self.compute_loss(
                    x_start=kwargs["x_start"],
                    t=kwargs["t"],
                    noise=noise,
                    loss_type=loss_type,
                    condition=condition
                )
            else:
                raise ValueError("扩散模型在训练时必须传入参数 x_start 和 t！")

        elif mode == "generate":
            if "image_size" and "batch_size" and "channels" in kwargs.keys():
                condition = kwargs.get("condition", None)
                sample_steps = kwargs.get("sample_steps", None)
                sampler = kwargs.get("sampler", "ddpm")
                ddim_eta = kwargs.get("ddim_eta", 0.0)
                init_noise = kwargs.get("init_noise", None)
                return self.sample(
                    image_size=kwargs["image_size"],
                    batch_size=kwargs["batch_size"],
                    channels=kwargs["channels"],
                    condition=condition,
                    sample_steps=sample_steps,
                    sampler=sampler,
                    ddim_eta=ddim_eta,
                    init_noise=init_noise,
                )
            else:
                raise ValueError("生成模式参数缺失")
        else:
            raise ValueError("mode 参数错误")
