import torch
import torch.nn as nn


class ScalarFeatureEncoder(nn.Module):
    def __init__(self, out_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 32),
            nn.SiLU(),
            nn.Linear(32, out_dim),
            nn.SiLU(),
        )

    def forward(self, x):
        return self.net(x)


class OpTypeEncoder(nn.Module):
    def __init__(self, emb_dim=16, out_dim=32):
        super().__init__()
        self.emb = nn.Embedding(2, emb_dim)
        self.proj = nn.Sequential(nn.Linear(emb_dim, out_dim), nn.SiLU())

    def forward(self, x):
        if x.dim() == 2:
            x = x.squeeze(-1)
        x = x.long().clamp(0, 1)
        return self.proj(self.emb(x))


class EventEncoder(nn.Module):
    def __init__(self, d_model=128):
        super().__init__()
        self.time_enc = ScalarFeatureEncoder(32)
        self.op_enc = OpTypeEncoder(16, 32)
        self.start_enc = ScalarFeatureEncoder(32)
        self.size_enc = ScalarFeatureEncoder(32)
        self.fusion = nn.Sequential(
            nn.Linear(128, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x):
        if x.dim() == 2:
            t, o, s, l = x[:, 0:1], x[:, 1], x[:, 2:3], x[:, 3:4]
            h = torch.cat(
                [self.time_enc(t), self.op_enc(o), self.start_enc(s), self.size_enc(l)], dim=-1
            )
            return self.fusion(h)

        b, l, _ = x.shape
        x_flat = x.reshape(b * l, 4)
        h_flat = self.forward(x_flat)
        return h_flat.reshape(b, l, -1)
