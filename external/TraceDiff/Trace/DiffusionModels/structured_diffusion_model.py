from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from Trace.DiffusionModels.models.components.event_encoder import EventEncoder
from Trace.DiffusionModels.models.components.history_encoder import HistoryConditionEncoder
from Trace.DiffusionModels.models.denoisers.dit_denoiser import ConditionalDiTDenoiser


class StructuredHistoryEncoder(nn.Module):
    def __init__(
        self,
        d_event: int = 128,
        d_hidden: int = 256,
        d_cond: int = 256,
        layers: int = 2,
        use_grad_checkpoint: bool = True,
        norm_first: bool = False,
    ):
        super().__init__()
        self.event_encoder = EventEncoder(d_model=d_event)
        self.history_encoder = HistoryConditionEncoder(
            input_dim=d_event,
            hidden_dim=d_hidden,
            latent_dim=d_cond,
            layers=layers,
            use_grad_checkpoint=use_grad_checkpoint,
            norm_first=norm_first,
        )
        self.cond_dim = int(d_cond)
        self.cond_proj = nn.Identity() if self.cond_dim == 256 else nn.Linear(self.cond_dim, 256)

    def forward(self, context_events: torch.Tensor, hidden=None) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        event_emb = self.event_encoder(context_events)
        cond_seq, next_hidden = self.history_encoder(event_emb, hidden=hidden)
        cond_seq = self.cond_proj(cond_seq)
        cond_vec = cond_seq[:, -1, :]
        return cond_seq, cond_vec, next_hidden


class StructuredTargetStateBuilder(nn.Module):
    def __init__(
        self,
        dt_bins: int,
        num_size_classes: int,
        start_coarse_bins: int,
        start_fine_bins: int,
        attr_embed_dim: int = 64,
        d_state: int = 128,
    ):
        super().__init__()
        self.dt_proj = nn.Sequential(
            nn.Linear(1, int(attr_embed_dim)),
            nn.SiLU(),
            nn.Linear(int(attr_embed_dim), int(attr_embed_dim)),
        )
        self.start_proj = nn.Sequential(
            nn.Linear(1, int(attr_embed_dim)),
            nn.SiLU(),
            nn.Linear(int(attr_embed_dim), int(attr_embed_dim)),
        )
        self.op_embed = nn.Embedding(2, int(attr_embed_dim))
        self.size_embed = nn.Embedding(int(num_size_classes), int(attr_embed_dim))

        concat_dim = int(attr_embed_dim) * 4
        self.state_mlp = nn.Sequential(
            nn.Linear(concat_dim, 256),
            nn.SiLU(),
            nn.Linear(256, int(d_state)),
        )

    def forward(
        self,
        true_delta_t_norm: torch.Tensor,
        true_start_norm: torch.Tensor,
        op_label: torch.Tensor,
        size_label: torch.Tensor,
    ) -> torch.Tensor:
        dt = true_delta_t_norm.to(torch.float32)
        if dt.dim() == 1:
            dt = dt.unsqueeze(-1)
        st = true_start_norm.to(torch.float32)
        if st.dim() == 1:
            st = st.unsqueeze(-1)
        dt_feat = self.dt_proj(dt)
        st_feat = self.start_proj(st)
        h = torch.cat(
            [
                dt_feat,
                st_feat,
                self.op_embed(op_label),
                self.size_embed(size_label),
            ],
            dim=-1,
        )
        return self.state_mlp(h)


class StructuredEventHeads(nn.Module):
    def __init__(
        self,
        d_state: int,
        dt_bins: int,
        num_size_classes: int,
        start_coarse_bins: int,
        start_fine_bins: int,
        relative_address: bool = False,
    ):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(int(d_state), 256),
            nn.SiLU(),
        )
        self.dt_head = nn.Linear(256, 1)
        self.start_head = nn.Linear(256, 1)
        self.op_head = nn.Linear(256, 2)
        self.size_head = nn.Linear(256, int(num_size_classes))
        self.relative_head = None
        if relative_address:
            # Keep initialization of the shared parameters paired across trials.
            with torch.random.fork_rng(devices=[]):
                self.relative_head = nn.Linear(256, 2)

    def forward(self, state: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.shared(state)
        output = {
            "dt_pred": self.dt_head(h),
            "start_pred": self.start_head(h),
            "op_logits": self.op_head(h),
            "size_logits": self.size_head(h),
        }
        if self.relative_head is not None:
            output["relative_address"] = self.relative_head(h)
        return output


class StructuredDiffusionModel(nn.Module):
    def __init__(
        self,
        num_size_classes: int,
        d_state: int = 128,
        d_cond: int = 256,
        d_event: int = 128,
        d_hidden: int = 256,
        history_layers: int = 2,
        history_use_grad_checkpoint: bool = True,
        history_norm_first: bool = False,
        dt_bins: int = 256,
        start_coarse_bins: int = 256,
        start_fine_bins: int = 256,
        attr_embed_dim: int = 64,
        dit_depth: int = 6,
        relative_address: bool = False,
    ):
        super().__init__()
        self.d_state = int(d_state)
        self.d_cond = int(d_cond)

        self.history = StructuredHistoryEncoder(
            d_event=d_event,
            d_hidden=d_hidden,
            d_cond=d_cond,
            layers=history_layers,
            use_grad_checkpoint=history_use_grad_checkpoint,
            norm_first=history_norm_first,
        )
        self.target_state_builder = StructuredTargetStateBuilder(
            dt_bins=dt_bins,
            num_size_classes=num_size_classes,
            start_coarse_bins=start_coarse_bins,
            start_fine_bins=start_fine_bins,
            attr_embed_dim=attr_embed_dim,
            d_state=d_state,
        )
        self.structured_heads = StructuredEventHeads(
            d_state=d_state,
            dt_bins=dt_bins,
            num_size_classes=num_size_classes,
            start_coarse_bins=start_coarse_bins,
            start_fine_bins=start_fine_bins,
            relative_address=relative_address,
        )
        self.denoiser = ConditionalDiTDenoiser(
            latent_dim=d_state,
            cond_dim=256,
            token_dim=d_state,
            num_tokens=8,
            depth=dit_depth,
            heads=8,
            mlp_ratio=4.0,
        )

    def encode_condition_sequence(self, context_events: torch.Tensor, hidden=None):
        return self.history(context_events, hidden=hidden)

    def build_target_state(
        self,
        labels: Dict[str, torch.Tensor],
        true_delta_t_norm: torch.Tensor,
        true_start_norm: torch.Tensor,
    ) -> torch.Tensor:
        return self.target_state_builder(
            true_delta_t_norm=true_delta_t_norm,
            true_start_norm=true_start_norm,
            op_label=labels["op_label"],
            size_label=labels["size_label"],
        )

    def decode_structured(self, state: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.structured_heads(state)

    def forward(self, x_noisy: torch.Tensor, t: torch.Tensor, condition: Optional[torch.Tensor] = None):
        if condition is None:
            raise ValueError("condition must be provided for StructuredDiffusionModel.forward")
        return self.denoiser(x_noisy, t, condition)
