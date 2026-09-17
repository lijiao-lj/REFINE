"""M3T-HG V25.7 backbone: causal prediction conditioned directly on normal hypergraphs.

The detector is intentionally structured so that hypergraphs are not an auxiliary
score branch.  One-step causal prediction is computed from three inputs only:
  1) the previous value of the same channel,
  2) a temporal-hypergraph propagation of past values,
  3) a channel-hypergraph propagation of neighbour channels.

During Stage A, hypergraphs are induced from TRAIN-normal windows.  At the A->B
boundary one stable normal temporal/channel propagator is frozen per entity.
Stage B and inference use those fixed normal propagators and therefore avoid both
self-explaining test graphs and expensive dynamic graph reconstruction.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from .decoder_heads import DynamicRevIN
from .hypergraph_dynamics import MSHTransHypergraphModule, DynamicLagAwareChannelHypergraph


class CausalHGValuePredictor(nn.Module):
    """Shared channel-count-agnostic predictor from causal/HG scalar contexts."""
    def __init__(self, hidden: int = 64, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, previous, temporal_context, channel_context):
        feat = torch.stack([
            previous,
            temporal_context,
            channel_context,
            temporal_context * channel_context,
        ], dim=-1)
        return self.net(feat).squeeze(-1)


class M3TBackbone(nn.Module):
    """Causal forecasting backbone whose predictor is directly HG-conditioned."""

    def __init__(self, cfg: Dict):
        super().__init__()
        d = int(cfg["latent_dim"])
        dc = int(cfg["channel_token_dim"])
        drop = float(cfg.get("backbone_dropout", 0.02))
        self.revin = DynamicRevIN(strength=float(cfg.get("revin_strength", 0.15)))
        self.temporal_hg = MSHTransHypergraphModule(
            in_dim=12,
            hid_dim=d,
            seq_len=int(cfg["window_size"]),
            scales=tuple(cfg.get("temporal_hg_scales", [3, 5, 9, 15])),
            hypergraph_topk=int(cfg.get("temporal_hg_topk", 7)),
            temporal_kernel_temperature=float(cfg.get("temporal_kernel_temperature", 0.35)),
            diffusion_steps=int(cfg.get("hypergraph_diffusion_steps", 1)),
            dropout=drop,
        )
        self.channel_hg = DynamicLagAwareChannelHypergraph(
            token_dim=dc,
            topk_cap=int(cfg.get("channel_hg_topk_cap", 6)),
            lag_max_cap=int(cfg.get("channel_lag_max", 12)),
            lag_power=float(cfg.get("channel_lag_integral_power", 1.25)),
            lag_mix=float(cfg.get("channel_lag_spectral_mix", 0.70)),
            diffusion_steps=int(cfg.get("hypergraph_diffusion_steps", 1)),
            dropout=drop,
        )
        self.predictor = CausalHGValuePredictor(
            hidden=int(cfg.get("causal_predictor_hidden", 64)), dropout=drop
        )
        # Prediction-path ablations. Relation residuals are still computed from
        # the HG propagators, isolating the role of HG context in causal forecast.
        self.use_temporal_prediction_context = bool(cfg.get("use_temporal_prediction_context", True))
        self.use_channel_prediction_context = bool(cfg.get("use_channel_prediction_context", True))
        self.use_temporal_relation_evidence = bool(cfg.get("use_temporal_relation_evidence", True))
        self.use_channel_relation_evidence = bool(cfg.get("use_channel_relation_evidence", True))
        self.need_temporal_geometry = self.use_temporal_prediction_context or self.use_temporal_relation_evidence
        self.need_channel_geometry = self.use_channel_prediction_context or self.use_channel_relation_evidence

    @staticmethod
    def _summary_invariants(x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1)
        std = torch.sqrt(x.var(dim=-1, unbiased=False) + 1e-6)
        vmax = x.max(dim=-1).values
        vmin = x.min(dim=-1).values
        return torch.stack([mean, std, vmax, vmin], dim=-1)

    @classmethod
    def _temporal_invariants(cls, x: torch.Tensor) -> torch.Tensor:
        dx = torch.zeros_like(x)
        dx[:, 1:] = x[:, 1:] - x[:, :-1]
        ddx = torch.zeros_like(x)
        ddx[:, 1:] = dx[:, 1:] - dx[:, :-1]
        return torch.cat([
            cls._summary_invariants(x),
            cls._summary_invariants(dx),
            cls._summary_invariants(ddx),
        ], dim=-1)

    @staticmethod
    def _expand_P(P: torch.Tensor, batch: int, device, dtype):
        p = torch.as_tensor(P, device=device, dtype=dtype)
        if p.dim() == 2:
            p = p.unsqueeze(0)
        if p.size(0) == 1 and batch > 1:
            p = p.expand(batch, -1, -1)
        if p.size(0) != batch:
            raise ValueError(f"propagator batch mismatch P={p.size(0)} batch={batch}")
        return p

    @staticmethod
    def _strict_past(P: torch.Tensor) -> torch.Tensor:
        """Directed row-normalised propagator with strictly past temporal support."""
        n = P.size(-1)
        mask = torch.tril(torch.ones((n, n), device=P.device, dtype=P.dtype), diagonal=-1)
        q = P.clamp_min(0.0) * mask.unsqueeze(0)
        den = q.sum(dim=-1, keepdim=True)
        q = torch.where(den > 1e-8, q / den.clamp_min(1e-8), torch.zeros_like(q))
        return q

    @staticmethod
    def _offdiag_channel(P: torch.Tensor) -> torch.Tensor:
        n = P.size(-1)
        eye = torch.eye(n, device=P.device, dtype=P.dtype).unsqueeze(0)
        q = P.clamp_min(0.0) * (1.0 - eye)
        den = q.sum(dim=-1, keepdim=True)
        # If a channel is isolated, keep a zero neighbour context rather than self-copy.
        return torch.where(den > 1e-8, q / den.clamp_min(1e-8), torch.zeros_like(q))

    def set_progress(self, progress: float):
        self.temporal_hg.set_progress(progress)

    def forward(
        self,
        x: torch.Tensor,
        normal_revin_stats=None,
        temporal_reference_P: Optional[torch.Tensor] = None,
        channel_reference_P: Optional[torch.Tensor] = None,
        temporal_reference_is_atlas: bool = False,
        channel_reference_is_atlas: bool = False,
    ) -> Dict[str, torch.Tensor]:
        del temporal_reference_is_atlas, channel_reference_is_atlas
        x_norm, stats = self.revin.normalize(x, normal_stats=normal_revin_stats)
        b, t, c = x_norm.shape

        # Strict one-step causal context: position t sees x_{t-1}, never x_t.
        ctx = torch.zeros_like(x_norm)
        if t > 1:
            ctx[:, 1:] = x_norm[:, :-1]

        # Stage A/topology fitting: induce graphs from TRAIN-normal causal context.
        # Stage B/inference: fixed normal P is supplied and expensive dynamic graph
        # construction is skipped entirely.
        temporal_H = channel_H = None
        if not self.need_temporal_geometry:
            # True prediction-only / no-temporal-geometry ablation: avoid even
            # constructing a latent temporal graph when the branch is disabled.
            temporal_used = x_norm.new_zeros((b, t, t))
            temporal_current = temporal_used
        elif temporal_reference_P is None:
            _, temporal_H = self.temporal_hg(self._temporal_invariants(ctx))
            temporal_current = self.temporal_hg.last_current_P
            temporal_used = self.temporal_hg.last_P
        else:
            temporal_used = self._expand_P(temporal_reference_P, b, x.device, x.dtype)
            temporal_current = temporal_used

        if not self.need_channel_geometry:
            # Likewise skip cross-variable graph construction when both its
            # prediction context and relation evidence are disabled.
            channel_used = x_norm.new_zeros((b, c, c))
            channel_current = channel_used
            lag_idx = torch.zeros((b, c), device=x.device, dtype=torch.long)
        elif channel_reference_P is None:
            _, channel_H, lag_idx = self.channel_hg(ctx)
            channel_current = self.channel_hg.last_current_P
            channel_used = self.channel_hg.last_P
        else:
            channel_used = self._expand_P(channel_reference_P, b, x.device, x.dtype)
            channel_current = channel_used
            lag_idx = channel_used.argmax(dim=-1)

        pt = self._strict_past(temporal_used)
        pc = self._offdiag_channel(channel_used)

        # HG-conditioned causal forecast. Hypergraphs are in the prediction path,
        # not merely appended later as a score feature.
        temporal_ctx = torch.einsum("bts,bsc->btc", pt, ctx)
        channel_ctx = torch.einsum("bcd,btd->btc", pc, ctx)
        if not self.use_temporal_prediction_context:
            temporal_ctx = torch.zeros_like(temporal_ctx)
        if not self.use_channel_prediction_context:
            channel_ctx = torch.zeros_like(channel_ctx)
        pred_norm = self.predictor(ctx, temporal_ctx, channel_ctx)
        pred = self.revin.denormalize(pred_norm, stats)

        # Direct normal-HG relation residuals on the observed signal. These remain
        # simple, interpretable anomaly energies and use the same frozen normal P.
        temporal_expected = torch.einsum("bts,bsc->btc", pt, x_norm)
        channel_expected = torch.einsum("bcd,btd->btc", pc, x_norm)
        temporal_residual = x_norm - temporal_expected
        channel_residual = x_norm - channel_expected
        temporal_relation = temporal_residual.square().mean(dim=-1).add(1e-12).sqrt()
        channel_relation = channel_residual.square().mean(dim=-1).add(1e-12).sqrt()
        if t > 0:
            valid_t = torch.ones_like(temporal_relation)
            valid_t[:, 0] = 0.0
            temporal_relation = temporal_relation * valid_t

        return {
            "input_norm": x_norm,
            "norm_stats": stats,
            "causal_context_norm": ctx,
            "prediction_norm": pred_norm,
            "prediction": pred,
            # compatibility alias used by older external scripts
            "reconstruction_norm": pred_norm,
            "reconstruction": pred,
            "temporal_H": temporal_H,
            "channel_H": channel_H,
            "temporal_current_P": temporal_current,
            "channel_current_P": channel_current,
            "temporal_reference_P": temporal_used,
            "channel_reference_P": channel_used,
            "temporal_causal_P": pt,
            "channel_neighbour_P": pc,
            "temporal_relation_energy": temporal_relation,
            "channel_relation_energy": channel_relation,
            "temporal_relation_residual": temporal_residual,
            "channel_relation_residual": channel_residual,
            "lag_index": lag_idx,
        }
