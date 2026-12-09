import math
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


class HistoryConditionEncoder(nn.Module):


    def __init__(
        self,
        input_dim=128,
        hidden_dim=256,
        latent_dim=128,
        layers=2,
        heads=8,
        dropout=0.1,
        max_seq_len=4096,
        use_grad_checkpoint=True,
        norm_first=False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len
        self.use_grad_checkpoint = use_grad_checkpoint

        self.in_proj = nn.Linear(input_dim, hidden_dim)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=norm_first,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.register_buffer(
            '_full_causal_mask',
            torch.triu(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool), diagonal=1),
            persistent=False,
        )

        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
        )

    def _sinusoidal_pos(self, seq_len, device, dtype):

        position = torch.arange(seq_len, device=device, dtype=dtype).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, self.hidden_dim, 2, device=device, dtype=dtype)
            * (-math.log(10000.0) / self.hidden_dim)
        )
        pe = torch.zeros(seq_len, self.hidden_dim, device=device, dtype=dtype)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)

    def _causal_mask(self, seq_len, device):

        mask = self._full_causal_mask[:seq_len, :seq_len]
        if mask.device != device:
            mask = mask.to(device)
        return mask

    def forward(self, seq_emb, hidden=None):

        if hidden is not None and isinstance(hidden, dict) and 'past_seq_emb' in hidden:
            full_seq = torch.cat([hidden['past_seq_emb'], seq_emb], dim=1)
        else:
            full_seq = seq_emb

        if full_seq.shape[1] > self.max_seq_len:
            full_seq = full_seq[:, -self.max_seq_len:, :]

        x = self.in_proj(full_seq)
        x = x + self._sinusoidal_pos(x.shape[1], device=x.device, dtype=x.dtype)
        mask = self._causal_mask(x.shape[1], device=x.device)
        if self.use_grad_checkpoint and self.training and x.requires_grad:

            for layer in self.encoder.layers:


                def _layer_forward(inp, attn_mask, lyr=layer):
                    return lyr(inp, src_mask=attn_mask, is_causal=True)
                x = checkpoint(_layer_forward, x, mask, use_reentrant=False)
            if self.encoder.norm is not None:
                x = self.encoder.norm(x)
        else:
            x = self.encoder(x, mask=mask)
        x = self.final_norm(x)
        cond_seq = self.proj(x)

        next_hidden = {'past_seq_emb': full_seq.detach()}
        return cond_seq, next_hidden
