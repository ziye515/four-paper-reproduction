import torch
import torch.nn as nn

from Trace.DiffusionModels.models.components.embeddings import SinusoidalPositionEmbeddings


class AdaLayerNorm(nn.Module):
    def __init__(self, dim, cond_dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.to_scale_shift = nn.Linear(cond_dim, dim * 2)

    def forward(self, x, cond):
        scale, shift = self.to_scale_shift(cond).chunk(2, dim=-1)
        return self.norm(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio, cond_dim):
        super().__init__()
        self.ada_ln1 = AdaLayerNorm(dim, cond_dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ada_ln2 = AdaLayerNorm(dim, cond_dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.gate = nn.Linear(cond_dim, 2 * dim)

    def forward(self, x, cond):
        gate_attn, gate_mlp = self.gate(cond).chunk(2, dim=-1)

        h = self.ada_ln1(x, cond)
        h, _ = self.attn(h, h, h, need_weights=False)
        x = x + gate_attn.unsqueeze(1) * h

        h = self.ada_ln2(x, cond)
        h = self.mlp(h)
        x = x + gate_mlp.unsqueeze(1) * h
        return x


class ConditionalDiTDenoiser(nn.Module):
    def __init__(
        self,
        latent_dim=128,
        cond_dim=128,
        token_dim=128,
        num_tokens=8,
        depth=6,
        heads=8,
        mlp_ratio=4.0,
    ):
        super().__init__()
        self.num_tokens = num_tokens
        self.token_dim = token_dim

        self.in_proj = nn.Linear(latent_dim, num_tokens * token_dim)
        self.pos_emb = nn.Parameter(torch.zeros(1, num_tokens, token_dim))

        self.time_emb = SinusoidalPositionEmbeddings(token_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(token_dim, token_dim * 4),
            nn.SiLU(),
            nn.Linear(token_dim * 4, token_dim),
        )

        self.cond_proj = nn.Sequential(
            nn.Linear(cond_dim, token_dim),
            nn.LayerNorm(token_dim),
            nn.SiLU(),
            nn.Linear(token_dim, token_dim),
        )

        self.blocks = nn.ModuleList([
            DiTBlock(token_dim, heads, mlp_ratio, token_dim) for _ in range(depth)
        ])

        self.final_ln = nn.LayerNorm(token_dim)
        self.out_proj = nn.Linear(num_tokens * token_dim, latent_dim)

        nn.init.normal_(self.pos_emb, std=0.02)

    def forward(self, z_t, t, cond_vec):
        b = z_t.shape[0]
        x = self.in_proj(z_t).view(b, self.num_tokens, self.token_dim)
        x = x + self.pos_emb

        t_emb = self.time_mlp(self.time_emb(t))
        c_emb = self.cond_proj(cond_vec)
        cond = t_emb + c_emb

        for blk in self.blocks:
            x = blk(x, cond)

        x = self.final_ln(x)
        x = x.reshape(b, self.num_tokens * self.token_dim)
        return self.out_proj(x)
