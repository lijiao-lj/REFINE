"""M3T-HG V25.7: gradient-routed causal HG prediction + bandit relation anomalies.

Exactly three atomic optimisation losses exist:
    L_normal, L_boundary, L_rank.

The final anomaly score is deliberately simple and parameter-free:
    S(t) = mean(ReLU(z_pred(t)), ReLU(z_temporalHG(t)), ReLU(z_channelHG(t))).

No learned score fusion, Mahalanobis/Riemannian geometry, topology atlas,
prototype memory, persistence multiplier, test-label tuning, or neural anomaly
generator is present. Operator IDs may be supplied by the external algebraic contextual bandit; the bandit never enters the score.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .m3t_backbone import M3TBackbone

MODEL_BUILD_TAG = "M3T_HG_V25_7_GRADIENT_ROUTED_HG_3LOSS_20260826"
EVIDENCE_NAMES = (
    "causal_prediction",
    "temporal_hg_relation",
    "channel_hg_relation",
)


class V25ThreeLossModel(nn.Module):
    """Compatibility class name retained; implementation is V25.7."""

    OPERATOR_NAMES = (
        "temporal_lag",
        "segment_swap",
        "local_reverse",
        "channel_decouple",
        "hyperedge_break",
        "neighbour_mismatch",
    )

    def __init__(self, cfg: Dict, num_datasets: int = 3):
        super().__init__()
        del num_datasets
        self.cfg = dict(cfg)
        self.backbone = M3TBackbone(cfg)

        # EXACTLY THREE optimisation weights.
        self.lambda_normal = float(cfg.get("lambda_normal", 1.0))
        self.lambda_boundary = float(cfg.get("lambda_boundary", 0.75))
        self.lambda_rank = float(cfg.get("lambda_rank", 1.0))
        self.huber_delta = float(cfg.get("huber_delta", 1.0))
        self.rank_margin = float(cfg.get("rank_margin", 0.20))
        self.rank_temperature = float(cfg.get("rank_temperature", 0.18))
        self.hard_rank_fraction = float(cfg.get("hard_rank_fraction", 0.20))

        # Distribution-preserving relation anomaly bank.
        self.operator_support_lengths = [int(v) for v in cfg.get("operator_support_lengths", [4, 8, 16, 32])]
        self.operator_channel_fraction = float(cfg.get("operator_channel_fraction", 0.15))
        self.operator_lag_max = int(cfg.get("operator_lag_max", 12))
        self.operator_sampling_ids = [int(v) for v in cfg.get("operator_sampling_ids", [0,0,1,1,2,3,3,4,4,4,5,5])]
        self.operator_sampling_ids = [v for v in self.operator_sampling_ids if 0 <= v < len(self.OPERATOR_NAMES)] or list(range(len(self.OPERATOR_NAMES)))
        self.operator_boundary_delta_min = float(cfg.get("operator_boundary_delta_min", 0.55))
        self.operator_boundary_delta_max = float(cfg.get("operator_boundary_delta_max", 1.10))
        self.entity_hg_modulation_scale = float(cfg.get("entity_hg_modulation_scale", 2.0))
        self.operator_conditioned_routing = bool(cfg.get("operator_conditioned_routing", True))
        self.gradient_routing_enabled = bool(cfg.get("gradient_routing_enabled", True))
        self.use_prediction_evidence = bool(cfg.get("use_prediction_evidence", True))
        self.use_temporal_relation_evidence = bool(cfg.get("use_temporal_relation_evidence", True))
        self.use_channel_relation_evidence = bool(cfg.get("use_channel_relation_evidence", True))
        self.entity_relation_adapter_enabled = bool(cfg.get("entity_relation_adapter_enabled", True))
        if not (self.use_prediction_evidence or self.use_temporal_relation_evidence or self.use_channel_relation_evidence):
            raise ValueError("at least one anomaly evidence branch must be enabled")
        self.entity_hg_logits = nn.ParameterDict()

        # TRAIN-normal runtime state only.
        self._calibration: Dict[str, Dict[str, torch.Tensor]] = {}
        self._anchors: Dict[str, Dict[str, torch.Tensor]] = {}

    def active_evidence_names(self):
        flags = (
            self.use_prediction_evidence,
            self.use_temporal_relation_evidence,
            self.use_channel_relation_evidence,
        )
        return tuple(name for name, enabled in zip(EVIDENCE_NAMES, flags) if enabled)

    def evidence_mask(self, device=None, dtype=None):
        mask = torch.tensor([
            float(self.use_prediction_evidence),
            float(self.use_temporal_relation_evidence),
            float(self.use_channel_relation_evidence),
        ], device=device, dtype=dtype or torch.float32)
        return mask

    @staticmethod
    def _entity_token(key: str) -> str:
        return str(key).encode("utf-8").hex()

    def ensure_entity(self, key: str, num_channels: int = 0, dataset_id: int = 0):
        del num_channels, dataset_id
        key = str(key)
        self._anchors.setdefault(key, {})
        token = self._entity_token(key)
        if token not in self.entity_hg_logits:
            # Two relation branches x four channel-count-agnostic residual summaries.
            # Create on the backbone device so late ensure_entity calls remain safe.
            device = next(self.backbone.parameters()).device
            self.entity_hg_logits[token] = nn.Parameter(torch.zeros(2, 4, device=device))

    def entity_adapter_parameters(self):
        return list(self.entity_hg_logits.parameters())

    def normal_parameters(self):
        return list(self.backbone.parameters())

    def set_progress(self, progress: float, **_: dict):
        self.backbone.set_progress(progress)

    @property
    def anchors_ready(self) -> bool:
        return bool(self._anchors) and all("revin_mean" in r and "revin_std" in r for r in self._anchors.values())

    @property
    def topology_ready(self) -> bool:
        return bool(self._anchors) and all("temporal_P_ref" in r and "channel_P_ref" in r for r in self._anchors.values())

    @property
    def memory_ready(self) -> bool:
        return self.topology_ready

    @property
    def calibration_ready(self) -> bool:
        return bool(self._calibration)

    def clear_runtime_state(self):
        self._anchors.clear(); self._calibration.clear()

    def clear_score_calibration(self):
        self._calibration.clear()

    def clear_geometry_calibration(self, keep_revin: bool = True):
        self._calibration.clear()
        if keep_revin:
            self._anchors = {
                k: {n: v for n, v in r.items() if n in {"revin_mean", "revin_std", "robust_scale"}}
                for k, r in self._anchors.items() if "revin_mean" in r and "revin_std" in r
            }
        else:
            self._anchors.clear()

    def export_runtime_state(self):
        def cpu_dict(src):
            return {k: {n: v.detach().cpu() for n, v in r.items()} for k, r in src.items()}
        return {"calibration": cpu_dict(self._calibration), "anchors": cpu_dict(self._anchors)}

    def restore_runtime_state(self, state):
        state = state or {}
        self._calibration = {str(k): {str(n): torch.as_tensor(v).detach().cpu() for n, v in d.items()} for k, d in state.get("calibration", {}).items()}
        self._anchors = {str(k): {str(n): torch.as_tensor(v).detach().cpu() for n, v in d.items()} for k, d in state.get("anchors", {}).items()}

    @torch.no_grad()
    def fit_entity_revin(self, key: str, mean: torch.Tensor, std: torch.Tensor, robust_scale: Optional[torch.Tensor] = None):
        rec = self._anchors.setdefault(str(key), {})
        mean = torch.as_tensor(mean).detach().float().cpu().reshape(-1)
        std = torch.as_tensor(std).detach().float().cpu().reshape(-1).clamp_min(1e-5)
        rec["revin_mean"] = mean; rec["revin_std"] = std
        if robust_scale is None:
            robust_scale = std
        rs = torch.as_tensor(robust_scale).detach().float().cpu().reshape(-1)
        rec["robust_scale"] = torch.maximum(rs.clamp_min(1e-5), 0.10 * std)

    @staticmethod
    def _row_normalise(q: torch.Tensor):
        den = q.sum(dim=-1, keepdim=True)
        return torch.where(den > 1e-8, q / den.clamp_min(1e-8), torch.zeros_like(q))

    @torch.no_grad()
    def fit_entity_topology(self, key: str, temporal_P: torch.Tensor, channel_P: torch.Tensor):
        """Freeze one Stage-A TRAIN-normal hypergraph per entity.

        Temporal P is stored as a directed causal average (strict lower triangle).
        Channel P remains symmetric at the raw anchor level; the backbone removes
        self-loops and row-normalises it before neighbour propagation.
        """
        rec = self._anchors.setdefault(str(key), {})
        tp = torch.as_tensor(temporal_P).detach().float().cpu()
        cp = torch.as_tensor(channel_P).detach().float().cpu()
        if tp.dim() == 2: tp = tp.unsqueeze(0)
        if cp.dim() == 2: cp = cp.unsqueeze(0)
        tp = tp.mean(dim=0).clamp_min(0.0)
        n = tp.size(-1)
        tp = tp * torch.tril(torch.ones((n, n), dtype=tp.dtype), diagonal=-1)
        tp = self._row_normalise(tp)
        cp = 0.5 * (cp + cp.transpose(-1, -2))
        cp = cp.mean(dim=0)
        rec["temporal_P_ref"] = tp
        rec["channel_P_ref"] = cp

    fit_entity_topology_atlas = fit_entity_topology

    @torch.no_grad()
    def fit_entity_calibration(self, key: str, raw_evidence: torch.Tensor):
        raw = torch.as_tensor(raw_evidence).detach().float().cpu().reshape(-1, len(EVIDENCE_NAMES))
        raw = raw[torch.isfinite(raw).all(dim=-1)]
        if raw.size(0) < 16:
            raise RuntimeError(f"{key}: insufficient finite evidence for calibration")
        centre = torch.quantile(raw, 0.50, dim=0)
        q25 = torch.quantile(raw, 0.25, dim=0); q75 = torch.quantile(raw, 0.75, dim=0)
        scale = ((q75 - q25) / 1.349).clamp_min(1e-5)
        std = raw.std(dim=0, unbiased=False).clamp_min(1e-5)
        scale = torch.maximum(scale, 0.10 * std)
        self._calibration[str(key)] = {"centre": centre, "scale": scale}

    @staticmethod
    def _rms_channel(err: torch.Tensor) -> torch.Tensor:
        return err.square().mean(dim=-1).add(1e-12).sqrt()

    def _score(self, raw: torch.Tensor, key: str, use_calibration: bool):
        if (not use_calibration) or key not in self._calibration:
            evidence = torch.log1p(raw.clamp_min(0.0))
        else:
            rec = self._calibration[key]
            centre = rec["centre"].to(raw.device, raw.dtype)
            scale = rec["scale"].to(raw.device, raw.dtype).clamp_min(1e-6)
            # V25.7 deliberately has no upper z clipping: clipping created many
            # score ties at 12.0 and discarded ranking information.
            evidence = ((raw - centre) / scale).clamp_min(0.0)
            evidence = torch.nan_to_num(evidence, nan=0.0, posinf=1e6, neginf=0.0)
        # Progressive ablations can remove evidence branches while preserving the
        # three-coordinate tensor interface used by calibration/checkpoint code.
        mask = self.evidence_mask(device=evidence.device, dtype=evidence.dtype)
        den = mask.sum().clamp_min(1.0)
        weights_1d = mask / den
        evidence = evidence * mask.view(*([1] * (evidence.dim() - 1)), -1)
        weights = torch.ones_like(evidence) * weights_1d.view(*([1] * (evidence.dim() - 1)), -1)
        score = (evidence * weights).sum(dim=-1)
        return evidence, weights, score

    @staticmethod
    def _relation_features(residual: torch.Tensor) -> torch.Tensor:
        """Four cheap residual summaries; no learned score fusion is introduced."""
        a = residual.abs()
        rms = residual.square().mean(dim=-1).add(1e-12).sqrt()
        mae = a.mean(dim=-1)
        std = residual.var(dim=-1, unbiased=False).add(1e-12).sqrt()
        peak = a.amax(dim=-1) / max(float(residual.size(-1)) ** 0.5, 1.0)
        return torch.stack([rms, mae, std, peak], dim=-1)

    def _adapt_relation_energy(self, residual: torch.Tensor, entity_key: str, branch: int,
                               detach_features: bool) -> torch.Tensor:
        if detach_features:
            residual = residual.detach()
        feat = self._relation_features(residual)
        token = self._entity_token(entity_key)
        if token not in self.entity_hg_logits:
            self.ensure_entity(entity_key)
        # A light entity-specific HG modulation. Base logits prefer RMS; the
        # modulation can re-weight robust relation summaries without changing the
        # final three-evidence arithmetic-mean score.
        base_logits = feat.new_tensor([4.0, 0.0, 0.0, 0.0])
        if self.entity_relation_adapter_enabled:
            mod = self.entity_hg_modulation_scale * torch.tanh(self.entity_hg_logits[token][branch]).to(feat.dtype)
        else:
            # Fixed readout used before the Adapt. block in the progressive ablation.
            # The parameter tensor remains present only for checkpoint-shape compatibility.
            mod = torch.zeros_like(base_logits)
        weights = torch.softmax(base_logits + mod, dim=-1)
        return (feat * weights).sum(dim=-1)

    def forward(self, x: torch.Tensor, dataset_id: int, entity_key: str, use_calibration: bool = True,
                evidence_reference_stats=None, use_topology_anchors: bool = True,
                detach_hg_features: bool = False, backbone_no_grad: bool = False) -> Dict[str, torch.Tensor]:
        del dataset_id, evidence_reference_stats
        entity_key = str(entity_key)
        anchor = self._anchors.get(entity_key, {})
        revin_stats = None
        if "revin_mean" in anchor and "revin_std" in anchor:
            revin_stats = (anchor["revin_mean"], anchor["revin_std"])
        temporal_ref = anchor.get("temporal_P_ref") if use_topology_anchors else None
        channel_ref = anchor.get("channel_P_ref") if use_topology_anchors else None
        if backbone_no_grad:
            with torch.no_grad():
                base = self.backbone(x, normal_revin_stats=revin_stats,
                                     temporal_reference_P=temporal_ref, channel_reference_P=channel_ref)
        else:
            base = self.backbone(x, normal_revin_stats=revin_stats,
                                 temporal_reference_P=temporal_ref, channel_reference_P=channel_ref)

        pred_energy = self._rms_channel(base["prediction"] - x)
        if pred_energy.size(1) > 0:
            valid_t = torch.ones_like(pred_energy)
            valid_t[:, 0] = 0.0
            pred_energy = pred_energy * valid_t
        temporal_energy = self._adapt_relation_energy(
            base["temporal_relation_residual"], entity_key, branch=0, detach_features=detach_hg_features
        )
        channel_energy = self._adapt_relation_energy(
            base["channel_relation_residual"], entity_key, branch=1, detach_features=detach_hg_features
        )
        if temporal_energy.size(1) > 0:
            valid_t = torch.ones_like(temporal_energy)
            valid_t[:, 0] = 0.0
            temporal_energy = temporal_energy * valid_t
        raw = torch.stack([pred_energy, temporal_energy, channel_energy], dim=-1)
        evidence, evidence_weight, score = self._score(raw, entity_key, use_calibration)
        target_mask = torch.ones_like(x, dtype=torch.bool)
        if target_mask.size(1) > 0:
            target_mask[:, 0] = False

        out = dict(base)
        out.update({
            "input": x,
            "raw_evidence": raw,
            "evidence": evidence,
            "rank_evidence": evidence,
            "signed_evidence": evidence,
            "evidence_weight": evidence_weight,
            "evidence_reliability": torch.ones_like(evidence),
            "anomaly_score": score,
            "static_score": score,
            "causal_target_mask": target_mask,
        })
        return out

    def forward_from_backbone(self, x, cached_base, dataset_id, entity_key, use_calibration=True, **kwargs):
        del cached_base
        return self.forward(x, dataset_id, entity_key, use_calibration=use_calibration, **kwargs)

    # ------------------------------------------------------------------
    # Distribution-preserving anomaly operators
    # ------------------------------------------------------------------
    def _select_interval(self, t: int, device):
        supports = [max(2, min(t, int(v))) for v in self.operator_support_lengths if int(v) > 1] or [8]
        length = supports[int(torch.randint(0, len(supports), (1,), device=device).item())]
        start = int(torch.randint(0, max(1, t - length + 1), (1,), device=device).item())
        return start, length

    def _high_degree_channel(self, entity_key: str, c: int, device) -> int:
        if c <= 1: return 0
        ref = self._anchors.get(str(entity_key), {}).get("channel_P_ref")
        if ref is None or ref.shape[-1] != c:
            return int(torch.randint(0, c, (1,), device=device).item())
        p = ref.to(device=device)
        degree = p.sum(dim=-1) - torch.diagonal(p)
        topn = max(1, c // 2)
        choices = torch.topk(degree, k=topn).indices
        return int(choices[torch.randint(0, topn, (1,), device=device)].item())

    @torch.no_grad()
    def generate_synthetic(self, clean_x: torch.Tensor, dataset_id: int, entity_key: str, mode: str = "train",
                           operator_ids: Optional[torch.Tensor] = None):
        del dataset_id, mode
        x = clean_x.detach(); syn = x.clone()
        b, t, c = x.shape
        time_mask = torch.zeros((b, t), dtype=torch.bool, device=x.device)
        channel_mask = torch.zeros((b, c), dtype=torch.bool, device=x.device)
        if operator_ids is None:
            pool = torch.as_tensor(self.operator_sampling_ids, device=x.device, dtype=torch.long)
            op_ids = pool[torch.arange(b, device=x.device) % pool.numel()]
            op_ids = op_ids[torch.randperm(b, device=x.device)]
        else:
            op_ids = torch.as_tensor(operator_ids, device=x.device, dtype=torch.long).reshape(-1)
            if op_ids.numel() != b:
                raise ValueError(f"operator_ids must have batch length {b}, got {op_ids.numel()}")
            if bool(((op_ids < 0) | (op_ids >= len(self.OPERATOR_NAMES))).any()):
                raise ValueError("operator_ids contains an invalid anomaly operator id")

        for i in range(b):
            op = int(op_ids[i].item())
            start, length = self._select_interval(t, x.device); end = min(t, start + length)
            time_mask[i, start:end] = True
            n_ch = max(1, min(c, int(math.ceil(c * self.operator_channel_fraction))))
            ch = torch.randperm(c, device=x.device)[:n_ch]
            channel_mask[i, ch] = True

            if op == 0:  # temporal lag: values remain from the same normal channel
                lag = int(torch.randint(1, max(2, min(self.operator_lag_max, max(1, t - 1)) + 1), (1,), device=x.device).item())
                idx = (torch.arange(start, end, device=x.device) - lag).clamp_min(0)
                syn[i, start:end, ch] = x[i, idx][:, ch]
            elif op == 1:  # segment swap within same normal series/channel
                src = int(torch.randint(0, max(1, t - (end-start) + 1), (1,), device=x.device).item())
                syn[i, start:end, ch] = x[i, src:src + (end-start), ch]
            elif op == 2:  # local reversal preserves the exact marginal values
                syn[i, start:end, ch] = torch.flip(x[i, start:end, ch], dims=[0])
            elif op == 3:  # channel decouple using another normal window, same sensors
                if b > 1:
                    donor = (i + int(torch.randint(1, b, (1,), device=x.device).item())) % b
                    syn[i, start:end, ch] = x[donor, start:end, ch]
                else:
                    syn[i, start:end, ch] = torch.roll(x[i, start:end, ch], shifts=max(1, (end-start)//3), dims=0)
            elif op == 4:  # hyperedge break: one high-degree sensor violates its neighbours
                hc = self._high_degree_channel(entity_key, c, x.device)
                channel_mask[i].zero_(); channel_mask[i, hc] = True
                if b > 1 and torch.rand((), device=x.device) < 0.5:
                    donor = (i + int(torch.randint(1, b, (1,), device=x.device).item())) % b
                    syn[i, start:end, hc] = x[donor, start:end, hc]
                else:
                    lag = int(torch.randint(1, max(2, min(self.operator_lag_max, max(1, t - 1)) + 1), (1,), device=x.device).item())
                    idx = (torch.arange(start, end, device=x.device) - lag).clamp_min(0)
                    syn[i, start:end, hc] = x[i, idx, hc]
            else:  # neighbour mismatch: realistic subsequence from a distant normal time
                hc = self._high_degree_channel(entity_key, c, x.device)
                channel_mask[i].zero_(); channel_mask[i, hc] = True
                seg = end - start
                src = int(torch.randint(0, max(1, t - seg + 1), (1,), device=x.device).item())
                if abs(src - start) < max(2, seg // 2):
                    src = (src + max(2, seg)) % max(1, t - seg + 1)
                syn[i, start:end, hc] = x[i, src:src + seg, hc]

        dmin = min(self.operator_boundary_delta_min, self.operator_boundary_delta_max)
        dmax = max(self.operator_boundary_delta_min, self.operator_boundary_delta_max)
        shell = torch.empty((b, 1), device=x.device, dtype=x.dtype).uniform_(dmin, dmax).expand(-1, t)
        return {"x": syn.detach(), "time_mask": time_mask.detach(), "channel_mask": channel_mask.detach(),
                "operator_id": op_ids.detach(), "score_shell_delta": shell.detach()}

    # ------------------------------------------------------------------
    # EXACTLY THREE losses
    # ------------------------------------------------------------------
    def training_losses(self, clean_x: torch.Tensor, clean_out: Dict[str, torch.Tensor],
                        syn_out: Optional[Dict[str, torch.Tensor]], syn_spec: Optional[Dict[str, torch.Tensor]],
                        stage: str, intent_out=None, masked_out=None):
        del intent_out, masked_out
        m = clean_out["causal_target_mask"]
        if not bool(m.any()):
            raise RuntimeError("causal target mask unexpectedly empty")

        # LOSS 1: strict one-step causal forecasting on normal data.
        loss_normal = F.huber_loss(clean_out["prediction"][m], clean_x[m], reduction="mean", delta=self.huber_delta)
        zero = loss_normal.new_zeros(())
        loss_boundary = zero; loss_rank = zero
        boundary_gap_mean = zero; boundary_target_mae = zero; rank_satisfaction = zero

        anomaly_objectives_active = (self.lambda_boundary != 0.0 or self.lambda_rank != 0.0)
        if str(stage).upper() == "B" and anomaly_objectives_active:
            if syn_out is None or syn_spec is None:
                raise ValueError("Stage B requires analytical relation anomalies when boundary/rank is active")
            tm = syn_spec["time_mask"]
            if bool(tm.any()):
                # Route each analytical operator to the HG relation it actually
                # violates: temporal operators 0..2 -> temporal HG; 3..5 -> channel HG.
                # This keeps ONE L_boundary and ONE L_rank while preventing the
                # anomaly objectives from training an unrelated evidence branch.
                op_ids = syn_spec["operator_id"].long()
                if self.operator_conditioned_routing:
                    rel_idx = torch.where(op_ids <= 2, torch.ones_like(op_ids), torch.full_like(op_ids, 2))
                    gather_idx = rel_idx[:, None, None].expand(-1, clean_out["evidence"].size(1), 1)
                    clean_rel = torch.gather(clean_out["evidence"], dim=-1, index=gather_idx).squeeze(-1)
                    syn_rel = torch.gather(syn_out["evidence"], dim=-1, index=gather_idx).squeeze(-1)
                else:
                    # Ablation: all operators supervise both HG relation branches
                    # equally, removing semantic routing while retaining exactly
                    # one L_boundary and one L_rank. Prediction evidence is excluded.
                    clean_rel = clean_out["evidence"][..., 1:3].mean(dim=-1)
                    syn_rel = syn_out["evidence"][..., 1:3].mean(dim=-1)

                if not self.gradient_routing_enabled:
                    # Controlled no-G-Stop ablation.  The forward value of the
                    # relation objective is unchanged, but a zero-valued backward
                    # bridge lets anomaly supervision update the normal predictor:
                    #     y + (p - stopgrad(p))
                    # has the same forward value as y and d/dp = 1.  This isolates
                    # the gradient constraint without mixing prediction evidence into
                    # the anomaly score or changing L_boundary/L_rank numerically.
                    pred_bridge = syn_out["raw_evidence"][..., 0]
                    syn_rel = syn_rel + (pred_bridge - pred_bridge.detach())

                c = clean_rel.detach()[tm]
                s = syn_rel[tm]
                target = clean_rel.detach() + syn_spec["score_shell_delta"]

                # LOSS 2: operator-conditioned HG boundary fidelity.
                loss_boundary = F.huber_loss(s, target[tm], reduction="mean", delta=0.50)
                boundary_gap_mean = (s.detach() - c).mean()
                boundary_target_mae = (s.detach() - target[tm].detach()).abs().mean()

                # LOSS 3: hard clean-vs-synthetic ordering in the corresponding HG branch.
                n = min(c.numel(), s.numel())
                if n > 0:
                    frac = min(max(self.hard_rank_fraction, 0.02), 1.0)
                    k = max(1, min(n, int(math.ceil(n * frac))))
                    c_hard = torch.topk(c.reshape(-1), k=k, largest=True).values
                    s_hard = torch.topk(s.reshape(-1), k=k, largest=False).values
                    loss_rank = F.softplus((c_hard.mean() - s_hard.mean() + self.rank_margin) / max(self.rank_temperature, 1e-4))
                    rank_satisfaction = (s.detach().reshape(-1) > (c.reshape(-1) + self.rank_margin)).float().mean()

        total = self.lambda_normal * loss_normal + self.lambda_boundary * loss_boundary + self.lambda_rank * loss_rank
        diag = {"loss_normal": loss_normal, "loss_boundary": loss_boundary, "loss_rank": loss_rank,
                "loss": total, "causal_target_fraction": m.float().mean().detach(),
                "boundary_gap_mean": boundary_gap_mean.detach(),
                "boundary_target_mae": boundary_target_mae.detach(),
                "rank_satisfaction": rank_satisfaction.detach()}
        if syn_spec is not None:
            diag["operator_mean_id"] = syn_spec["operator_id"].float().mean().detach()
        return total, diag


def create_model(cfg: Dict, num_datasets: int = 3):
    return V25ThreeLossModel(cfg, num_datasets=num_datasets)


__all__ = ["MODEL_BUILD_TAG", "EVIDENCE_NAMES", "V25ThreeLossModel", "create_model"]
