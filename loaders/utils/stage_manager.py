"""V22-Balanced runtime responsibility module."""
from __future__ import annotations

import json
import math
import os
import random
from collections import OrderedDict
from types import SimpleNamespace
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch

from .model_config import DATASET_IDS, DATASET_RUNTIME
from models.anomaly_model import EVIDENCE_NAMES, V22BalancedAnomalyModel
from .dataflow import (
    RUNTIME_BUILD_TAG, STRICT_PROTOCOL_VERSION,
    EntitySpec, EntityLoaderPool, resolve_entity_specs, _model_input,
    _aggregate_windows, _aggregate_windows_blend, _temporal_pyramid_score,
    _aggregate_masked_windows, _rankdata_average, _safe_spearman,
    _evidence_spearman_matrix_and_effective_rank,
)

class RuntimeStageManagerMixin:
    @staticmethod
    def _serialize_metric_row(values):
        """Convert a flat/possibly mixed metric mapping into JSON-safe values.

        Health rows contain numeric metrics plus metadata such as ``stage="A"``.
        Forcing every value through ``float()`` breaks the Stage-A fallback path.
        This serializer preserves strings/bools/None while normalizing numpy and
        scalar tensor values for JSON output.
        """
        out = {}
        for k, v in (values or {}).items():
            key = str(k)
            if torch.is_tensor(v):
                if v.numel() == 1:
                    v = v.detach().cpu().item()
                else:
                    v = v.detach().cpu().tolist()
            if isinstance(v, np.generic):
                v = v.item()
            if isinstance(v, (str, bool)) or v is None:
                out[key] = v
            elif isinstance(v, (int, float)):
                out[key] = float(v)
            elif isinstance(v, (list, tuple)):
                out[key] = [
                    x.item() if isinstance(x, np.generic) else x
                    for x in v
                ]
            else:
                out[key] = str(v)
        return out

    def __init__(
        self,
        model: V22BalancedAnomalyModel,
        cfg: Dict,
        specs: List[EntitySpec],
        device="cpu",
        output_dir="./training_v10",
        seed: int = 0,
        dataset_root: str = "./dataset",
    ):
        self.model = model.to(device)
        self.cfg = dict(cfg)
        self.specs = list(specs)
        self.device = torch.device(device)
        # Store an absolute output path. Relative paths are fragile for long
        # nohup jobs if the process working directory is ever changed.
        self.output_dir = os.path.abspath(os.path.expanduser(str(output_dir)))
        self.dataset_root = dataset_root
        self.seed = int(seed)
        os.makedirs(self.output_dir, exist_ok=True)
        self.rng = random.Random(seed)
        loader_cache_size = int(cfg.get("loader_cache_size", min(max(8, len(specs)), 32)))
        self.pool = EntityLoaderPool(specs, cache_size=loader_cache_size, dataset_root=dataset_root)
        print(f"[LoaderPool] cache_size={loader_cache_size} entities={len(specs)}")

        self.thresholds: Dict[str, Dict] = {}
        self.selected_alpha: Dict[str, float] = {}
        self.memory_ready = False
        self.calibration_ready = False
        self.calibration_source: Optional[str] = None
        self.calibration_point_counts: Dict[str, int] = {}
        self.loaded_build_tag: Optional[str] = None
        self.selection_evidence_utility: Dict[str, Dict[str, float]] = {}
        # Number of completed epochs restored from a same-build V22 checkpoint.
        # train() resumes from this zero-based loop offset.
        self.resume_epoch = 0
        # V17.2 entity/operator correction memory.  Values are direct latent
        # departure scales (not model parameters) learned only from TRAIN
        # synthetic samples that survive the semantic fidelity gate.
        self.synthetic_correction_ema: Dict[str, torch.Tensor] = {}
        # V18 runtime decisions are derived from TRAIN synthetic diagnostics only.
        self.stop_after_stage_b = False
        self.fidelity_mode = "unresolved"
        self.ame_cache = []
        self.ame_val_cache = []
        self.stage_c_pre_state = None
        self.stage_c_validation_report = {}
        self.stage_c_best_state = None
        self.stage_c_best_report = None
        self.stage_c_best_score = float("-inf")
        self.stage_c_bad_checks = 0
        self.stage_b_recent_quality = {"qgood": 0.0, "proto": 0.0, "collision": 1.0, "effect_conf": 0.0}
        # V19: frozen clean backbone views for Stage-B knowledge learning.  Heads
        # remain fresh/trainable; only the expensive Stage-A representation is
        # cached after fitting the TRAIN-only normal memory.
        self.stage_b_clean_cache = []
        # Optional Stage-B plateau transition. The decision uses TRAIN synthetic
        # diagnostics only and is checkpointed so resume preserves the schedule.
        self.stage_b_early_stop_next_epoch: Optional[int] = None
        self.stage_b_early_stop_best = float("-inf")
        self.stage_b_early_stop_bad_epochs = 0
        self.stage_b_quality_history: List[float] = []
        # V18.4 Stage-A stability state. The best checkpoint contains backbone
        # tensors only; no holdout/test signal can enter this selection.
        self.stage_a_best_health = float("inf")
        self.stage_a_best_epoch = 0
        self.stage_a_best_metrics: Dict[str, float] = {}
        self.stage_a_health_reference_metrics: Dict[str, float] = {}
        self.stage_a_selected_training_metrics: Dict[str, float] = {}
        self.stage_a_last_training_metrics: Dict[str, float] = {}
        self.stage_a_last_training_epoch: int = 0
        self.stage_a_best_path = os.path.join(self.output_dir, "v22_stage_a_best_backbone.pt")
        self.stage_a_best_restored = False
        self.stage_a_anchor_path: Optional[str] = None
        self.stage_a_health_source = "training_epoch_mean"
        self.stage_a_health_entities: Dict[str, Dict[str, float]] = {}
        # V20.4: quality checks are closed-loop diagnostics/controllers, never
        # process-kill switches.  Runtime/data-integrity failures may still raise,
        # but model-quality/audit failures are recorded and execution continues.
        self.quality_events: List[Dict[str, object]] = []
        self.quality_failure_policy = "warn_repair_degrade_continue"
        self.abort_on_quality_failure = False

        backbone_params, decoder_head_params, future_head_params, context_head_params = [], [], [], []
        ame_params, other_params = [], []
        for name, p in self.model.named_parameters():
            if name.startswith("backbone.decoder."):
                decoder_head_params.append(p)
            elif name.startswith("backbone.future_predictor."):
                future_head_params.append(p)
            elif name.startswith("backbone.context_predictor."):
                context_head_params.append(p)
            elif name.startswith("backbone."):
                backbone_params.append(p)
            elif name.startswith("ame."):
                ame_params.append(p)
            else:
                other_params.append(p)
        self.optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": float(cfg["lr"]), "name": "backbone"},
                {"params": decoder_head_params, "lr": float(cfg["lr"]), "name": "decoder_head"},
                {"params": future_head_params, "lr": float(cfg["lr"]), "name": "future_head"},
                {"params": context_head_params, "lr": float(cfg["lr"]), "name": "context_head"},
                {"params": other_params, "lr": float(cfg["lr"]), "name": "other"},
                {"params": ame_params, "lr": float(cfg["lr"]), "name": "ame"},
            ],
            weight_decay=float(cfg["weight_decay"]),
        )

    def _quality_notice(
        self,
        module: str,
        status: str,
        reason: str,
        actions: Optional[Iterable[str]] = None,
        **metrics,
    ) -> Dict[str, object]:
        """Record a non-fatal quality event and continue execution.

        This helper is intentionally incapable of raising.  It is used only for
        model-quality, robustness and audit diagnostics.  Data corruption,
        non-finite global states and incompatible checkpoints stay on the normal
        exception path elsewhere in the runtime.
        """
        act = [str(x) for x in (actions or ["CONTINUE"])]
        rec: Dict[str, object] = {
            "module": str(module),
            "status": str(status).upper(),
            "reason": str(reason),
            "actions": act,
        }
        for k, v in metrics.items():
            if isinstance(v, (int, float, np.integer, np.floating)):
                fv = float(v)
                rec[str(k)] = fv if math.isfinite(fv) else str(fv)
            else:
                rec[str(k)] = str(v)
        self.quality_events.append(rec)
        details = " ".join(f"{k}={v}" for k, v in rec.items() if k not in {"module", "status", "reason", "actions"})
        print(
            f"[QualityController] module={rec['module']} status={rec['status']} "
            f"reason={rec['reason']} actions={','.join(act)}"
            + (f" {details}" if details else "")
        )
        return rec

    def _audit_close(
        self,
        name: str,
        reconstructed: np.ndarray,
        production: np.ndarray,
        atol: float = 2e-5,
        rtol: float = 2e-5,
    ) -> bool:
        """Non-fatal production-alignment audit.

        Production output is canonical.  A mismatch is reported with error
        magnitude, but it never aborts inference/evaluation.
        """
        a = np.asarray(reconstructed, dtype=np.float64)
        b = np.asarray(production, dtype=np.float64)
        same_shape = a.shape == b.shape
        ok = same_shape and np.allclose(a, b, atol=atol, rtol=rtol, equal_nan=True)
        if ok:
            return True
        if same_shape and a.size:
            err = np.abs(a - b)
            finite = err[np.isfinite(err)]
            max_err = float(finite.max()) if finite.size else float("nan")
            mean_err = float(finite.mean()) if finite.size else float("nan")
        else:
            max_err = float("nan")
            mean_err = float("nan")
        self._quality_notice(
            f"audit.{name}",
            "WARN",
            "audit reconstruction differs from canonical production output",
            ["KEEP_PRODUCTION_OUTPUT", "RECORD_MISMATCH", "CONTINUE_EVALUATION"],
            reconstructed_shape=a.shape,
            production_shape=b.shape,
            max_err=max_err,
            mean_err=mean_err,
        )
        return False

    def _write_quality_report(self) -> str:
        path = os.path.join(self.output_dir, "quality_events_v22_balanced.json")
        tmp = path + ".tmp"
        payload = {
            "build_tag": RUNTIME_BUILD_TAG,
            "protocol": STRICT_PROTOCOL_VERSION,
            "policy": self.quality_failure_policy,
            "abort_on_quality_failure": False,
            "events": list(self.quality_events),
        }
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
        return path

    def _stage_a_health_value(self, row: Dict[str, float]) -> float:
        """Adaptive TRAIN-only Stage-A checkpoint health score; lower is better."""
        names = (
            "rec_norm",
            "cross_scale_health",
            "latent_cycle_health",
            "hg_prediction_health",
        )
        weights = {
            "rec_norm": float(self.cfg.get("stage_a_health_rec_weight", 0.35)),
            "cross_scale_health": float(self.cfg.get("stage_a_health_cross_weight", 0.25)),
            "latent_cycle_health": float(self.cfg.get("stage_a_health_cycle_weight", 0.25)),
            "hg_prediction_health": float(self.cfg.get("stage_a_health_hg_weight", 0.15)),
        }
        vals = {name: float(row.get(name, float("inf"))) for name in names}
        if not all(math.isfinite(v) and v >= 0.0 for v in vals.values()):
            return float("inf")
        ref = self.stage_a_health_reference_metrics
        if ref and all(name in ref and math.isfinite(float(ref[name])) for name in names):
            ratios = {name: vals[name] / max(float(ref[name]), 1e-8) for name in names}
            denom = max(sum(max(0.0, weights[name]) for name in names), 1e-8)
            score = sum(max(0.0, weights[name]) * ratios[name] for name in names) / denom
        else:
            # Before the configured reference epoch use the same normalized
            # component weights directly; this value cannot certify the final gate.
            denom = max(sum(max(0.0, weights[name]) for name in names), 1e-8)
            score = sum(max(0.0, weights[name]) * vals[name] for name in names) / denom
        return float(score)

    def _stage_a_hg_mi_requirement(self, reference_mi: float, floor: float):
        """Return an adaptive HG-MI requirement and diagnostic mode.

        V20.1 incorrectly required every HG branch to improve by a fixed
        multiplier over the reference epoch.  That is appropriate only for a
        branch that is still near the collapse floor.  A branch that is already
        healthy at the reference epoch should instead be required to remain
        healthy and not regress materially.
        """
        floor = max(0.0, float(floor))
        ref = float(reference_mi) if math.isfinite(float(reference_mi)) else 0.0
        ref = max(0.0, ref)
        bootstrap_mult = max(1.0, float(self.cfg.get(
            "stage_a_health_hg_mi_bootstrap_multiplier",
            self.cfg.get("stage_a_health_hg_mi_reference_multiplier", 1.15),
        )))
        healthy_margin = max(1.0, float(self.cfg.get(
            "stage_a_health_hg_mi_healthy_margin", 2.0
        )))
        regression_ratio_min = min(max(float(self.cfg.get(
            "stage_a_health_hg_mi_regression_ratio_min", 0.85
        )), 0.0), 1.0)
        healthy_cut = floor * healthy_margin
        if ref < healthy_cut:
            # Collapsed / barely-healthy reference: require structural growth,
            # but cap the requirement at the healthy region boundary so an
            # already difficult branch is not assigned an impossible target.
            req = max(floor, min(healthy_cut, bootstrap_mult * ref))
            mode = "bootstrap_improve"
        else:
            # Already-healthy reference: preserve structure rather than forcing
            # an arbitrary percentage increase.
            req = max(floor, regression_ratio_min * ref)
            mode = "healthy_nonregress"
        return float(req), mode

    def _stage_a_hg_structure_status(self, row: Dict[str, float], *, include_js: bool = True):
        ref = self.stage_a_health_reference_metrics or {}
        t_floor = max(0.0, float(self.cfg.get("stage_a_health_temporal_mi_floor", 0.02)))
        c_floor = max(0.0, float(self.cfg.get("stage_a_health_channel_mi_floor", 0.02)))
        # V20.4: hard structural status is defined on the deployed/full graph.
        # Masked-student MI is intentionally excluded from fatal/eligibility logic.
        t_ref = float(ref.get("temporal_full_mi", ref.get("temporal_mi", 0.0)))
        c_ref = float(ref.get("channel_full_mi", ref.get("channel_mi", 0.0)))
        t_req, t_mode = self._stage_a_hg_mi_requirement(t_ref, t_floor)
        c_req, c_mode = self._stage_a_hg_mi_requirement(c_ref, c_floor)
        t_mi = float(row.get("temporal_full_mi", row.get("temporal_mi", float("nan"))))
        c_mi = float(row.get("channel_full_mi", row.get("channel_mi", float("nan"))))
        t_gh = float(row.get("temporal_full_global_entropy", row.get("temporal_global_entropy", float("nan"))))
        c_gh = float(row.get("channel_full_global_entropy", row.get("channel_global_entropy", float("nan"))))
        t_ch = float(row.get("temporal_full_cond_entropy", row.get("temporal_cond_entropy", float("nan"))))
        c_ch = float(row.get("channel_full_cond_entropy", row.get("channel_cond_entropy", float("nan"))))
        js = float(row.get("hg_consistency", float("nan")))
        g_min = float(self.cfg.get("stage_a_health_hg_global_entropy_min", 0.60))
        cond_max = float(self.cfg.get("stage_a_health_hg_cond_entropy_max", 0.80))
        js_max = float(self.cfg.get("stage_a_health_hg_js_max", 0.05))
        values = (t_mi, c_mi, t_gh, c_gh, t_ch, c_ch) + ((js,) if include_js else ())
        finite = all(math.isfinite(v) for v in values)
        temporal_ok = (
            math.isfinite(t_mi) and math.isfinite(t_gh) and math.isfinite(t_ch)
            and t_mi >= t_req and t_gh >= g_min and t_ch <= cond_max
        )
        channel_ok = (
            math.isfinite(c_mi) and math.isfinite(c_gh) and math.isfinite(c_ch)
            and c_mi >= c_req and c_gh >= g_min and c_ch <= cond_max
        )
        ok = (
            finite and temporal_ok and channel_ok
            and ((not include_js) or js <= js_max)
        )
        return {
            "ok": bool(ok),
            "temporal_ok": bool(temporal_ok), "channel_ok": bool(channel_ok),
            "temporal_mi": t_mi, "channel_mi": c_mi,
            "temporal_mi_required": t_req, "channel_mi_required": c_req,
            "temporal_mi_mode": t_mode, "channel_mi_mode": c_mode,
            "temporal_global_entropy": t_gh, "channel_global_entropy": c_gh,
            "temporal_cond_entropy": t_ch, "channel_cond_entropy": c_ch,
            "global_entropy_min": g_min, "conditional_entropy_max": cond_max,
            "js": js, "js_max": js_max,
        }

    def _apply_hg_quality_trust(self, hg_status: Dict[str, float]):
        """Turn Stage-A structure diagnostics into actual downstream trust."""
        min_trust = min(max(float(self.cfg.get("stage_a_hg_min_trust", 0.25)), 0.0), 1.0)

        def branch(prefix: str) -> float:
            if bool(hg_status.get(f"{prefix}_ok", False)):
                return 1.0
            mi = float(hg_status.get(f"{prefix}_mi", float("nan")))
            req = float(hg_status.get(f"{prefix}_mi_required", float("nan")))
            gh = float(hg_status.get(f"{prefix}_global_entropy", float("nan")))
            ch = float(hg_status.get(f"{prefix}_cond_entropy", float("nan")))
            gmin = float(hg_status.get("global_entropy_min", 0.60))
            cmax = float(hg_status.get("conditional_entropy_max", 0.80))
            ratios = []
            if math.isfinite(mi) and math.isfinite(req) and req > 0:
                ratios.append(mi / req)
            if math.isfinite(gh) and gmin > 0:
                ratios.append(gh / gmin)
            if math.isfinite(ch) and ch > 0 and cmax > 0:
                ratios.append(cmax / ch)
            if not ratios:
                return min_trust
            return min(max(min(ratios), min_trust), 1.0)

        t_trust, c_trust = branch("temporal"), branch("channel")
        # V20.7 cross-branch reality check: an adaptively weak branch must not
        # certify itself by comparing only with its own historically weak
        # reference.  This is especially important for MSL (.10 channel MI vs
        # ~.57 temporal MI in the latest run).
        if bool(self.cfg.get("hg_cross_branch_relative_trust_enabled", False)):
            t_mi = float(hg_status.get("temporal_mi", float("nan")))
            c_mi = float(hg_status.get("channel_mi", float("nan")))
            target_ratio = max(float(self.cfg.get("hg_channel_relative_target_ratio", 0.60)), 1e-6)
            if math.isfinite(t_mi) and math.isfinite(c_mi) and t_mi > 1e-8:
                relative = min(max((c_mi / t_mi) / target_ratio, min_trust), 1.0)
                c_trust = min(c_trust, relative)
        self.model.set_hg_trust(t_trust, c_trust)
        print(
            f"[HGTrustController] temporal={t_trust:.3f} channel={c_trust:.3f} "
            "action=APPLY_TO_RELATION_EVIDENCE"
        )
        if t_trust < 1.0 or c_trust < 1.0:
            self._quality_notice(
                "stage_a.hg_trust",
                "DEGRADED",
                "unhealthy full-graph branch is downweighted in downstream relation evidence",
                ["APPLY_BRANCH_TRUST", "CONTINUE_STAGE_B"],
                temporal_trust=t_trust,
                channel_trust=c_trust,
            )
        return t_trust, c_trust

    def _maybe_save_stage_a_best(self, row: Dict[str, float], epoch: int):
        self.stage_a_last_training_metrics = dict(row)
        self.stage_a_last_training_epoch = int(epoch)
        if not bool(self.cfg.get("stage_a_best_enabled", False)):
            return
        ref_epoch = max(1, int(self.cfg.get("stage_a_health_reference_epoch", 8)))
        if (not self.stage_a_health_reference_metrics) and int(epoch) >= ref_epoch:
            ref_names = (
                "rec_norm", "cross_scale_health", "latent_cycle_health",
                "hg_prediction_health", "temporal_mi", "channel_mi",
                "temporal_global_entropy", "channel_global_entropy",
                "temporal_cond_entropy", "channel_cond_entropy",
                "temporal_full_mi", "channel_full_mi",
                "temporal_full_global_entropy", "channel_full_global_entropy",
                "temporal_full_cond_entropy", "channel_full_cond_entropy",
                "hg_consistency",
            )
            candidate = {name: float(row.get(name, float("nan"))) for name in ref_names}
            if all(math.isfinite(v) and v >= 0.0 for v in candidate.values()):
                self.stage_a_health_reference_metrics = candidate
                print(
                    f"[StageAHealthRef] epoch={epoch} "
                    f"nrec={candidate['rec_norm']:.5f} xh={candidate['cross_scale_health']:.5f} "
                    f"cyh={candidate['latent_cycle_health']:.5f} hgh={candidate['hg_prediction_health']:.5f} "
                    f"fullMI={candidate['temporal_full_mi']:.3f}/{candidate['channel_full_mi']:.3f} maskMI={candidate['temporal_mi']:.3f}/{candidate['channel_mi']:.3f}"
                )
        if int(epoch) < max(1, int(self.cfg.get("stage_a_best_min_epoch", 8))):
            return
        progress = float(row.get("backbone_progress", 0.0))
        min_progress = min(max(float(self.cfg.get("stage_a_best_min_progress", 0.0)), 0.0), 1.0)
        if progress + 1e-12 < min_progress:
            return
        # V20.1 Stage-A best checkpoints are only eligible after the HG
        # structure bootstrap has had time to specialize.  A checkpoint with a
        # collapsed temporal/channel graph can no longer win on reconstruction.
        hg_elig_progress = min(max(float(self.cfg.get("stage_a_best_hg_eligibility_progress", 0.60)), 0.0), 1.0)
        if progress + 1e-12 < hg_elig_progress:
            return
        hg_status = self._stage_a_hg_structure_status(row, include_js=True)
        if not hg_status["ok"]:
            return
        health = self._stage_a_health_value(row)
        if not np.isfinite(health):
            return
        min_delta = max(0.0, float(self.cfg.get("stage_a_best_min_delta", 1e-6)))
        if health >= self.stage_a_best_health - min_delta:
            return
        payload = {
            "build_tag": RUNTIME_BUILD_TAG,
            "epoch": int(epoch),
            "health": float(health),
            "metrics": {
                "rec": float(row.get("rec", float("nan"))),
                "rec_norm": float(row.get("rec_norm", float("nan"))),
                "rec_train": float(row.get("rec_train", float("nan"))),
                "cross_scale": float(row.get("cross_scale", float("nan"))),
                "cross_scale_health": float(row.get("cross_scale_health", float("nan"))),
                "latent_cycle_l1": float(row.get("latent_cycle_l1", float("nan"))),
                "latent_cycle_cos": float(row.get("latent_cycle_cos", float("nan"))),
                "latent_cycle_scale": float(row.get("latent_cycle_scale", float("nan"))),
                "latent_cycle_health": float(row.get("latent_cycle_health", float("nan"))),
                "hg_prediction": float(row.get("hg_prediction", float("nan"))),
                "hg_prediction_health": float(row.get("hg_prediction_health", float("nan"))),
                "hg_consistency": float(row.get("hg_consistency", float("nan"))),
                "hg_usage": float(row.get("hg_usage", float("nan"))),
                "hg_sharp": float(row.get("hg_sharp", float("nan"))),
                "hg_edge_separation": float(row.get("hg_edge_separation", float("nan"))),
                "hg_mi_loss": float(row.get("hg_mi_loss", float("nan"))),
                "temporal_mi": float(row.get("temporal_mi", float("nan"))),
                "channel_mi": float(row.get("channel_mi", float("nan"))),
                "temporal_global_entropy": float(row.get("temporal_global_entropy", float("nan"))),
                "channel_global_entropy": float(row.get("channel_global_entropy", float("nan"))),
                "temporal_cond_entropy": float(row.get("temporal_cond_entropy", float("nan"))),
                "channel_cond_entropy": float(row.get("channel_cond_entropy", float("nan"))),
                "temporal_full_mi": float(row.get("temporal_full_mi", row.get("temporal_mi", float("nan")))),
                "channel_full_mi": float(row.get("channel_full_mi", row.get("channel_mi", float("nan")))),
                "temporal_full_global_entropy": float(row.get("temporal_full_global_entropy", row.get("temporal_global_entropy", float("nan")))),
                "channel_full_global_entropy": float(row.get("channel_full_global_entropy", row.get("channel_global_entropy", float("nan")))),
                "temporal_full_cond_entropy": float(row.get("temporal_full_cond_entropy", row.get("temporal_cond_entropy", float("nan")))),
                "channel_full_cond_entropy": float(row.get("channel_full_cond_entropy", row.get("channel_cond_entropy", float("nan")))),
                "hg_teacher_confidence": float(row.get("hg_teacher_confidence", float("nan"))),
                "hg_distill_scale": float(row.get("hg_distill_scale", float("nan"))),
                "backbone_progress": progress,
            },
            "health_reference": dict(self.stage_a_health_reference_metrics),
            "backbone": {
                k: v.detach().cpu().clone()
                for k, v in self.model.backbone.state_dict().items()
            },
        }
        tmp = self.stage_a_best_path + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, self.stage_a_best_path)
        self.stage_a_best_health = float(health)
        self.stage_a_best_epoch = int(epoch)
        self.stage_a_best_metrics = dict(payload["metrics"])
        print(
            f"[StageABest] epoch={epoch} gate_score={health:.6f} progress={progress:.3f} "
            f"rec={payload['metrics']['rec']:.5f} nrec={payload['metrics']['rec_norm']:.5f} "
            f"cross={payload['metrics']['cross_scale']:.5f}/xh={payload['metrics']['cross_scale_health']:.5f} "
            f"cyc={payload['metrics']['latent_cycle_l1']:.5f}/cyh={payload['metrics']['latent_cycle_health']:.5f} "
            f"hgh={payload['metrics']['hg_prediction_health']:.5f}/"
            f"fullMI={payload['metrics']['temporal_full_mi']:.3f}/{payload['metrics']['channel_full_mi']:.3f} "
            f"maskMI={payload['metrics']['temporal_mi']:.3f}/{payload['metrics']['channel_mi']:.3f}"
        )

    def _restore_stage_a_best(self) -> bool:
        if self.stage_a_anchor_path:
            return False
        if not bool(self.cfg.get("stage_a_best_enabled", False)):
            return False
        if self.stage_a_best_restored:
            return True
        if not os.path.exists(self.stage_a_best_path):
            row = dict(self.stage_a_last_training_metrics or {})
            progress = float(row.get("backbone_progress", 0.0)) if row else 0.0
            hg_status = self._stage_a_hg_structure_status(row, include_js=True) if row else {"ok": False}
            health = self._stage_a_health_value(row) if row else float("inf")
            min_progress = max(
                float(self.cfg.get("stage_a_best_min_progress", 0.0)),
                float(self.cfg.get("stage_a_best_hg_eligibility_progress", 0.60)),
            )
            fallback_ok = (
                bool(row) and progress + 1e-12 >= min_progress
                and bool(hg_status.get("ok", False))
                and math.isfinite(float(health))
            )
            if not fallback_ok:
                # V20.4 quality-controller policy: a quality miss is not a runtime error.
                # Continue from the final finite Stage-A state and mark DEGRADED.
                numeric_values = [
                    float(v) for k, v in row.items()
                    if isinstance(v, (int, float, np.floating)) and k not in {"epoch"}
                ]
                if (not row) or (not numeric_values) or (not all(math.isfinite(v) for v in numeric_values)):
                    raise RuntimeError("Stage-A final fallback contains non-finite numerics; cannot continue safely.")
                print(
                    "[StageABestDegradedFallback] no eligible best checkpoint; "
                    f"using final Stage-A epoch={self.stage_a_last_training_epoch} and continuing. "
                    f"progress={progress:.3f}/{min_progress:.3f} "
                    f"fullMI={float(hg_status.get('temporal_mi', float('nan'))):.3f}/"
                    f"{float(hg_status.get('channel_mi', float('nan'))):.3f}."
                )
                fallback_ok = True
            # Fail-safe selection path: the current backbone is exactly the final
            # Stage-A backbone.  It may be used only after passing the same HG
            # structure predicate as normal best checkpoints; deterministic TRAIN
            # health evaluation still runs immediately afterwards.
            self.stage_a_best_health = float(health)
            self.stage_a_best_epoch = int(self.stage_a_last_training_epoch)
            self.stage_a_best_metrics = dict(row)
            self.stage_a_selected_training_metrics = dict(row)
            self.stage_a_health_source = "final_training_certified_fallback"
            self.stage_a_best_restored = True
            print(
                f"[StageABestFallback] using final Stage-A epoch={self.stage_a_best_epoch} "
                f"gate_score={self.stage_a_best_health:.6f} because no earlier best file exists; "
                f"tMI={hg_status['temporal_mi']:.3f}/{hg_status['temporal_mi_required']:.3f} "
                f"cMI={hg_status['channel_mi']:.3f}/{hg_status['channel_mi_required']:.3f}. "
                "Deterministic TRAIN health evaluation will still report deployment drift without aborting."
            )
            return True
        try:
            payload = torch.load(self.stage_a_best_path, map_location=self.device, weights_only=False)
        except TypeError:
            payload = torch.load(self.stage_a_best_path, map_location=self.device)
        state = payload.get("backbone", payload)
        self.model.backbone.load_state_dict(state, strict=True)
        self.stage_a_best_health = float(payload.get("health", self.stage_a_best_health))
        self.stage_a_best_epoch = int(payload.get("epoch", self.stage_a_best_epoch))
        self.stage_a_best_metrics = {
            str(k): float(v) for k, v in (payload.get("metrics") or {}).items()
        }
        self.stage_a_selected_training_metrics = dict(self.stage_a_best_metrics)
        if payload.get("health_reference"):
            self.stage_a_health_reference_metrics = {
                str(k): float(v) for k, v in payload.get("health_reference", {}).items()
            }
        self.stage_a_health_source = "selected_training_epoch"
        self.stage_a_best_restored = True
        # Memory/calibration belong to the previous representation and must be refit.
        self.memory_ready = False
        self.calibration_ready = False
        self.calibration_source = None
        print(
            f"[StageARollback] restored epoch={self.stage_a_best_epoch} "
            f"gate_score={self.stage_a_best_health:.6f} before deterministic TRAIN health evaluation"
        )
        return True

    @torch.no_grad()
    def _evaluate_stage_a_health(self) -> Dict[str, float]:
        """Measure the deployed Stage-A coordinate system deterministically.

        The evaluator uses TRAIN only, disables dropout, fixes loader order and
        forces final backbone curriculum progress. Metrics are first averaged by
        window inside each entity and then macro-averaged across entities, which
        matches the entity-balanced training/evaluation objective without letting
        a long entity hide a failed small entity.
        """
        if not self.specs:
            raise RuntimeError("Stage-A deterministic health evaluation has no entities")

        self.model.set_progress(1.0, backbone_progress=1.0, alod_progress=0.0)
        was_training = bool(self.model.training)
        self.model.backbone.eval()
        rec_mix = min(max(float(self.cfg.get("stage_a_normalized_rec_mix", 0.0)), 0.0), 1.0)
        max_batches = max(0, int(self.cfg.get("stage_a_health_eval_max_batches_per_entity", 0)))
        fields = (
            "rec", "rec_norm", "rec_train", "cross_scale", "cross_scale_health",
            "latent_cycle_l1", "latent_cycle_cos", "latent_cycle_scale", "latent_cycle_health",
            "hg_prediction", "hg_prediction_health", "temporal_mi", "channel_mi",
            "temporal_global_entropy", "channel_global_entropy",
            "temporal_cond_entropy", "channel_cond_entropy",
            "temporal_full_mi", "channel_full_mi",
            "temporal_full_global_entropy", "channel_full_global_entropy",
            "temporal_full_cond_entropy", "channel_full_cond_entropy",
        )
        entity_rows = []
        entity_metrics = {}
        total_windows = 0
        try:
            for spec in self.specs:
                loader = self.pool.get(spec, "train")
                old_shuffle = bool(getattr(loader, "shuffle", False))
                if hasattr(loader, "shuffle"):
                    loader.shuffle = False
                sums = {name: 0.0 for name in fields}
                n_windows = 0
                entity_health_bad = False
                try:
                    for batch_idx, batch in enumerate(loader):
                        if max_batches > 0 and batch_idx >= max_batches:
                            break
                        x = _model_input(batch, self.device)
                        self.model.ensure_entity(spec.key, x.size(-1), spec.dataset_id)
                        base = self.model.backbone(x)
                        rec = torch.nn.functional.huber_loss(
                            base["reconstruction"], x, delta=float(self.cfg["huber_delta"])
                        )
                        rec_norm = torch.nn.functional.huber_loss(
                            base["reconstruction_norm"], base["input_norm"],
                            delta=float(self.cfg["huber_delta"]),
                        )
                        rec_train = (1.0 - rec_mix) * rec + rec_mix * rec_norm
                        cross = base["cross_scale_error"].mean()
                        cross_health = base["cross_scale_health"].mean()
                        x_cycle, _ = self.model.backbone.decode_latent(
                            base["latent_tokens"], base["channel_tokens"], base["norm_stats"]
                        )
                        cycle = self.model.backbone(x_cycle)
                        z_ref = base["latent_tokens"]
                        z_cycle = cycle["latent_tokens"]
                        cycle_l1 = torch.nn.functional.smooth_l1_loss(z_cycle, z_ref)
                        cycle_cos = (
                            1.0 - torch.nn.functional.cosine_similarity(z_cycle, z_ref, dim=-1)
                        ).mean()
                        zr = z_ref.square().mean(dim=-1).add(1e-8).sqrt()
                        zc = z_cycle.square().mean(dim=-1).add(1e-8).sqrt()
                        cycle_scale = torch.abs(torch.log(zc / zr)).mean()
                        cycle_health = 0.80 * cycle_cos + 0.20 * torch.tanh(cycle_scale)
                        hg = self.model.backbone.hypergraph_knowledge_losses(
                            base, aug=None, mask_ratio=float(self.cfg.get("hg_mask_ratio", 0.10)),
                            deterministic_mask=True,
                        )
                        values = {
                            "rec": rec,
                            "rec_norm": rec_norm,
                            "rec_train": rec_train,
                            "cross_scale": cross,
                            "cross_scale_health": cross_health,
                            "latent_cycle_l1": cycle_l1,
                            "latent_cycle_cos": cycle_cos,
                            "latent_cycle_scale": cycle_scale,
                            "latent_cycle_health": cycle_health,
                            "hg_prediction": hg["prediction"],
                            "hg_prediction_health": hg["prediction_health"],
                            "temporal_mi": hg["temporal_mi"],
                            "channel_mi": hg["channel_mi"],
                            "temporal_global_entropy": hg["temporal_global_entropy"],
                            "channel_global_entropy": hg["channel_global_entropy"],
                            "temporal_cond_entropy": hg["temporal_cond_entropy"],
                            "channel_cond_entropy": hg["channel_cond_entropy"],
                            "temporal_full_mi": hg["temporal_full_mi"],
                            "channel_full_mi": hg["channel_full_mi"],
                            "temporal_full_global_entropy": hg["temporal_full_global_entropy"],
                            "channel_full_global_entropy": hg["channel_full_global_entropy"],
                            "temporal_full_cond_entropy": hg["temporal_full_cond_entropy"],
                            "channel_full_cond_entropy": hg["channel_full_cond_entropy"],
                        }
                        if not all(bool(torch.isfinite(v).all().item()) for v in values.values()):
                            entity_health_bad = True
                            print(f"[StageAHealthEntitySkip] {spec.key} reason=nonfinite_health_metric action=CONTINUE")
                            break
                        batch_windows = int(x.size(0))
                        for name, value in values.items():
                            sums[name] += float(value) * batch_windows
                        n_windows += batch_windows
                finally:
                    if hasattr(loader, "shuffle"):
                        loader.shuffle = old_shuffle
                    self.pool.release(spec, "train")
                if entity_health_bad or n_windows <= 0:
                    if n_windows <= 0:
                        print(f"[StageAHealthEntitySkip] {spec.key} reason=empty_health_loader action=CONTINUE")
                    continue
                entity_row = {name: sums[name] / n_windows for name in fields}
                entity_rows.append(entity_row)
                entity_metrics[spec.key] = {
                    **entity_row,
                    "windows": int(n_windows),
                }
                total_windows += n_windows
        finally:
            if was_training:
                self.model.train()
            else:
                self.model.eval()

        if not entity_rows:
            raise RuntimeError("Stage-A health evaluation produced no usable entities; this is a global data/numerics failure.")
        metrics = {
            name: float(np.mean([row[name] for row in entity_rows]))
            for name in fields
        }
        metrics["backbone_progress"] = 1.0
        self.stage_a_best_metrics = metrics
        self.stage_a_best_health = self._stage_a_health_value(metrics)
        self.stage_a_health_source = "train_eval_final_progress"
        self.stage_a_health_entities = entity_metrics
        print(
            f"[StageAHealthEval] source={self.stage_a_health_source} "
            f"entities={len(entity_rows)} windows={total_windows} "
            f"gate_score={self.stage_a_best_health:.6f} "
            f"rec={metrics['rec']:.5f}/nrec={metrics['rec_norm']:.5f} "
            f"cross={metrics['cross_scale']:.5f}/xh={metrics['cross_scale_health']:.5f} "
            f"cycle={metrics['latent_cycle_l1']:.5f}/cyh={metrics['latent_cycle_health']:.5f} "
            f"hgh={metrics['hg_prediction_health']:.5f}/"
            f"fullMI={metrics['temporal_full_mi']:.3f}/{metrics['channel_full_mi']:.3f} "
            f"fullGH={metrics['temporal_full_global_entropy']:.3f}/{metrics['channel_full_global_entropy']:.3f} "
            f"fullCH={metrics['temporal_full_cond_entropy']:.3f}/{metrics['channel_full_cond_entropy']:.3f} "
            f"maskMI={metrics['temporal_mi']:.3f}/{metrics['channel_mi']:.3f}"
        )
        return metrics

    def _refresh_stage_a_health_for_gate(self):
        if not bool(self.cfg.get("stage_a_health_gate_enabled", False)):
            return
        if bool(self.cfg.get("stage_a_health_deterministic_eval", True)):
            self._evaluate_stage_a_health()

    def _check_stage_a_health_gate(self):
        if not bool(self.cfg.get("stage_a_health_gate_enabled", False)):
            return True
        m = self.stage_a_best_metrics
        if not m:
            self.stage_a_quality_status = "DEGRADED"
            self.stage_a_quality_trust = float(self.cfg.get("stage_a_degraded_trust", 0.50))
            print("[StageAHealthContinue] metrics unavailable; action=CONTINUE_DEGRADED")
            self._quality_notice(
                "stage_a.health",
                "DEGRADED",
                "Stage-A health metrics unavailable",
                ["LOWER_STAGE_A_TRUST", "CONTINUE_STAGE_B"],
                trust=self.stage_a_quality_trust,
            )
            return False

        names = ("rec_norm", "cross_scale_health", "latent_cycle_health", "hg_prediction_health")
        if not all(name in m and math.isfinite(float(m[name])) for name in names):
            self.stage_a_quality_status = "DEGRADED"
            self.stage_a_quality_trust = float(self.cfg.get("stage_a_degraded_trust", 0.50))
            print(f"[StageAHealthContinue] adaptive metrics incomplete {names}; action=CONTINUE_DEGRADED")
            self._quality_notice(
                "stage_a.health",
                "DEGRADED",
                "Stage-A adaptive health metrics incomplete",
                ["LOWER_STAGE_A_TRUST", "CONTINUE_STAGE_B"],
                trust=self.stage_a_quality_trust,
            )
            return False
        ref = self.stage_a_health_reference_metrics
        selected = self.stage_a_selected_training_metrics
        if not ref or not all(name in ref for name in names):
            ref = dict(m)
            print("[StageAHealthReferenceFallback] reference missing; using current deterministic TRAIN metrics as advisory reference")
        if not selected or not all(name in selected for name in names):
            selected = dict(m)
            print("[StageAHealthSelectedFallback] selected-training metrics missing; using deterministic TRAIN metrics for drift baseline")
        weights = {
            "rec_norm": float(self.cfg.get("stage_a_health_rec_weight", 0.35)),
            "cross_scale_health": float(self.cfg.get("stage_a_health_cross_weight", 0.25)),
            "latent_cycle_health": float(self.cfg.get("stage_a_health_cycle_weight", 0.25)),
            "hg_prediction_health": float(self.cfg.get("stage_a_health_hg_weight", 0.15)),
        }
        denom = max(sum(max(0.0, weights[n]) for n in names), 1e-8)
        quality_ratios = {n: float(m[n]) / max(float(ref[n]), 1e-8) for n in names}
        quality_score = sum(max(0.0, weights[n]) * quality_ratios[n] for n in names) / denom
        drift_ratios = {n: float(m[n]) / max(float(selected[n]), 1e-8) for n in names}
        relative_max = float(self.cfg.get("stage_a_health_relative_max", 0.97))
        regression_max = float(self.cfg.get("stage_a_health_metric_regression_max", 1.12))
        drift_max = float(self.cfg.get("stage_a_health_eval_drift_max", 1.35))
        finite_ok = all(math.isfinite(float(m[n])) and float(m[n]) >= 0.0 for n in names)
        quality_ok = quality_score <= relative_max
        regression_ok = max(quality_ratios.values()) <= regression_max
        drift_ok = max(drift_ratios.values()) <= drift_max

        # Deterministic evaluation supplies the graph statistics; JS is a
        # training-time benign-augmentation stability metric from the selected
        # checkpoint and is inserted here for the same unified HG gate.
        hg_eval_row = dict(m)
        hg_eval_row["hg_consistency"] = float(selected.get("hg_consistency", float("inf")))
        hg_status = self._stage_a_hg_structure_status(hg_eval_row, include_js=True)
        t_mi = hg_status["temporal_mi"]
        c_mi = hg_status["channel_mi"]
        t_req = hg_status["temporal_mi_required"]
        c_req = hg_status["channel_mi_required"]
        g_min = hg_status["global_entropy_min"]
        cond_max = hg_status["conditional_entropy_max"]
        js_max = hg_status["js_max"]
        selected_js = hg_status["js"]
        hg_ok = bool(hg_status["ok"])
        self._apply_hg_quality_trust(hg_status)
        ok = finite_ok and quality_ok and regression_ok and drift_ok and hg_ok
        # Mask robustness is advisory only. A single deterministic mask can
        # be atypical on heterogeneous MSL entities, so it must never kill a
        # run or invalidate an otherwise healthy deployed graph.
        t_mask = float(m.get("temporal_mi", float("nan")))
        c_mask = float(m.get("channel_mi", float("nan")))
        warn_ratio = min(max(float(self.cfg.get("stage_a_mask_robustness_warn_ratio", 0.50)), 0.0), 1.0)
        mask_sensitive = (
            (math.isfinite(t_mask) and t_mi > 1e-8 and t_mask < warn_ratio * t_mi)
            or (math.isfinite(c_mask) and c_mi > 1e-8 and c_mask < warn_ratio * c_mi)
        )
        print(
            f"[HGHealth] fullMI={t_mi:.3f}/{c_mi:.3f} req={t_req:.3f}/{c_req:.3f} "
            f"mode={hg_status['temporal_mi_mode']}/{hg_status['channel_mi_mode']} "
            f"tGH={float(m.get('temporal_full_global_entropy', m.get('temporal_global_entropy', float('nan')))):.3f}/{g_min:.3f} "
            f"cGH={float(m.get('channel_full_global_entropy', m.get('channel_global_entropy', float('nan')))):.3f}/{g_min:.3f} "
            f"tCH={float(m.get('temporal_full_cond_entropy', m.get('temporal_cond_entropy', float('nan')))):.3f}<={cond_max:.3f} "
            f"cCH={float(m.get('channel_full_cond_entropy', m.get('channel_cond_entropy', float('nan')))):.3f}<={cond_max:.3f} "
            f"JS={selected_js:.4f}<={js_max:.4f} status={'PASS' if hg_ok else 'WARN'}"
        )
        print(
            f"[HGMaskRobustness] maskMI={t_mask:.3f}/{c_mask:.3f} "
            f"vs_full={t_mask/max(t_mi,1e-8):.3f}/{c_mask/max(c_mi,1e-8):.3f} "
            f"status={'MASK_SENSITIVE' if mask_sensitive else 'OK'} action=CONTINUE"
        )
        if mask_sensitive:
            self._quality_notice(
                "stage_a.hg_mask_robustness",
                "WARN",
                "masked-student HG is sensitive while full graph remains the deployment reference",
                ["KEEP_FULL_GRAPH", "REPORT_MASK_SENSITIVITY", "CONTINUE_STAGE_B"],
                temporal_mask_mi=t_mask,
                channel_mask_mi=c_mask,
                temporal_full_mi=t_mi,
                channel_full_mi=c_mi,
            )
        print(
            f"[StageAGate] mode=adaptive_relative source={self.stage_a_health_source} "
            f"best_epoch={self.stage_a_best_epoch} quality={quality_score:.3f}/{relative_max:.3f} "
            f"worst_metric={max(quality_ratios.values()):.3f}/{regression_max:.3f} "
            f"eval_drift={max(drift_ratios.values()):.3f}/{drift_max:.3f} "
            f"HG={'PASS' if hg_ok else 'WARN'} status={'PASS' if ok else 'WARN'} action=CONTINUE"
        )
        report = {
            "mode": "adaptive_relative", "metrics": self._serialize_metric_row(m),
            "reference": self._serialize_metric_row(ref),
            "selected_training": self._serialize_metric_row(selected),
            "quality_ratios": quality_ratios, "quality_score": quality_score,
            "drift_ratios": drift_ratios, "hg": {
                "temporal_mi_required": t_req, "channel_mi_required": c_req,
                "temporal_mi_mode": hg_status["temporal_mi_mode"],
                "channel_mi_mode": hg_status["channel_mi_mode"],
                "global_entropy_min": g_min, "conditional_entropy_max": cond_max,
                "selected_js": selected_js, "js_max": js_max,
                "masked_temporal_mi": t_mask, "masked_channel_mi": c_mask,
                "mask_sensitive": bool(mask_sensitive), "mask_warn_ratio": warn_ratio,
                "status": "PASS" if hg_ok else "WARN",
            },
            "limits": {
                "relative_max": relative_max, "metric_regression_max": regression_max,
                "eval_drift_max": drift_max,
            },
            "status": "PASS" if ok else "WARN",
        }

        report.update({
            "build_tag": RUNTIME_BUILD_TAG, "protocol": STRICT_PROTOCOL_VERSION,
            "source": self.stage_a_health_source, "best_epoch": int(self.stage_a_best_epoch),
            "entities": self.stage_a_health_entities,
        })
        report_path = os.path.join(self.output_dir, "stage_a_health_v22_balanced.json")
        report_tmp = report_path + ".tmp"
        with open(report_tmp, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        os.replace(report_tmp, report_path)
        print(f"[StageAHealthReport] path={report_path}")
        if not ok:
            self.stage_a_quality_status = "DEGRADED"
            self.stage_a_quality_trust = float(self.cfg.get("stage_a_degraded_trust", 0.50))
            print(
                "[StageAHealthContinue] status=DEGRADED action=CONTINUE "
                f"trust={self.stage_a_quality_trust:.2f}; quality gates are corrective/advisory in V22."
            )
            self._quality_notice(
                "stage_a.health",
                "DEGRADED",
                "Stage-A quality gate is below target",
                ["LOWER_STAGE_A_TRUST", "PRESERVE_REPORT", "CONTINUE_STAGE_B"],
                trust=self.stage_a_quality_trust,
            )
        else:
            self.stage_a_quality_status = "PASS"
            self.stage_a_quality_trust = 1.0
        return ok

    def load_stage_a_anchor(self, path: str):
        """Load only backbone.* from a prior healthy normal-only checkpoint.

        This intentionally does not import old ALOD/AME/memory/calibration/thresholds.
        Current TRAIN memory is always refitted before Stage B.
        """
        path = os.path.abspath(os.path.expanduser(str(path)))
        try:
            source = torch.load(path, map_location=self.device, weights_only=False)
        except TypeError:
            source = torch.load(path, map_location=self.device)
        source_model = source.get("model") if isinstance(source, dict) else None
        if source_model is None and isinstance(source, dict) and isinstance(source.get("backbone"), dict):
            source_model = {f"backbone.{k}": v for k, v in source["backbone"].items()}
        if source_model is None:
            source_model = source
        if isinstance(source_model, dict) and not any(
            str(k).startswith("backbone.") for k in source_model
        ):
            # Also accept a raw ``backbone.state_dict()`` payload.
            source_model = {
                f"backbone.{k}": v for k, v in source_model.items() if torch.is_tensor(v)
            }
        target = self.model.state_dict()
        backbone_keys = [k for k in target if k.startswith("backbone.")]
        missing, mismatched, loaded = [], [], []
        for key in backbone_keys:
            value = source_model.get(key)
            if value is None:
                missing.append(key)
                continue
            if tuple(value.shape) != tuple(target[key].shape):
                mismatched.append((key, tuple(value.shape), tuple(target[key].shape)))
                continue
            target[key] = value
            loaded.append(key)
        if missing or mismatched:
            detail = []
            if missing:
                detail.append("missing=" + ",".join(missing[:12]))
            if mismatched:
                detail.append("mismatch=" + ";".join(f"{k}:{a}!={b}" for k, a, b in mismatched[:12]))
            raise RuntimeError("Stage-A anchor is not backbone-compatible: " + " | ".join(detail))
        self.model.load_state_dict(target, strict=True)
        self.stage_a_anchor_path = path
        self.stage_a_best_restored = True
        self.stage_a_best_metrics = {}
        self.stage_a_health_source = "stage_a_anchor_unmeasured"
        self.stage_a_health_entities = {}
        self.memory_ready = False
        self.calibration_ready = False
        self.calibration_source = None
        self.thresholds = {}
        self.selected_alpha = {}
        self.selection_evidence_utility = {}
        self.synthetic_correction_ema = {}
        self.optimizer.state.clear()
        _epochs, stage_a_end, _stage_b_end, _stage_c_end = self._stage_bounds()
        self.resume_epoch = int(stage_a_end)
        self.rng.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        print(
            f"[StageAAnchorLoad] source={path} loaded_backbone={len(loaded)} "
            f"start_epoch={self.resume_epoch + 1}; current TRAIN memory will be refit"
        )
        return source

    def _correction_scale_table(self, entity_key: str) -> torch.Tensor:
        k = int(self.model.alod.num_operators)
        table = self.synthetic_correction_ema.get(str(entity_key))
        if table is None or int(table.numel()) != k:
            table = torch.ones(k, dtype=torch.float32)
            self.synthetic_correction_ema[str(entity_key)] = table
        return table

    def _generate_synthetic_corrected(
        self, clean_out, dataset_id: int, entity_key: str, mode: str = "train",
        decode: bool = True,
    ):
        """Apply the learned table before the first decode, avoiding a re-decode."""
        table = None
        if bool(self.cfg.get("synthetic_correction_ema_enabled", True)):
            smin = float(self.cfg.get("synthetic_correction_ema_min", 0.25))
            smax = float(self.cfg.get("synthetic_correction_ema_max", 4.0))
            table = self._correction_scale_table(entity_key).clamp(smin, smax)
        return self.model.generate_synthetic(
            clean_out, dataset_id, entity_key, mode=mode,
            operator_scale_table=table, decode=decode,
        )

    @torch.no_grad()
    def _update_synthetic_correction_ema(
        self, entity_key: str, syn_spec, realized_ratio: torch.Tensor,
        proto_same: torch.Tensor,
    ) -> Dict[str, float]:
        """Update next-batch scale from the current realized/target ratio.

        The current expensive synthetic forward is reused: no retry or extra
        backbone call is introduced. Same-prototype rows provide a two-sided
        scale correction; prototype-switch rows are retained as a one-sided
        shrink signal because a switch is strong evidence of overshoot. A
        bounded inverse correction prevents one outlier from destabilizing EMA.
        """
        empty = {
            "updated_operators": 0.0,
            "valid_fraction": 0.0,
            "correction_mean": 1.0,
            "table_mean": 1.0,
        }
        if not bool(self.cfg.get("synthetic_correction_ema_enabled", True)):
            return empty
        table = self._correction_scale_table(entity_key)
        decay = min(max(float(self.cfg.get("synthetic_correction_ema_decay", 0.95)), 0.0), 0.9999)
        smin = float(self.cfg.get("synthetic_correction_ema_min", 0.25))
        smax = float(self.cfg.get("synthetic_correction_ema_max", 4.0))
        gain = max(0.0, float(self.cfg.get("synthetic_correction_gain", 0.50)))
        step_min = float(self.cfg.get("synthetic_correction_step_min", 0.80))
        step_max = float(self.cfg.get("synthetic_correction_step_max", 1.25))
        if not (0.0 < step_min <= 1.0 <= step_max):
            raise ValueError(
                "synthetic correction step bounds require 0 < min <= 1 <= max"
            )
        if not (0.0 < smin <= 1.0 <= smax):
            raise ValueError(
                "synthetic correction EMA bounds require 0 < min <= 1 <= max"
            )
        op_idx = syn_spec["operator_index"].detach().long().cpu()
        scales = syn_spec.get("refine_scale")
        if scales is None:
            return empty
        scales = scales.detach().float().cpu().clamp(smin, smax)
        ratio = realized_ratio.detach().float().cpu()
        valid = torch.isfinite(ratio) & (ratio > 0.0)
        same_proto = proto_same.detach().float().cpu() >= 0.5
        safe_ratio = ratio.clamp(1e-4, 1e4)
        correction = safe_ratio.pow(-gain).clamp(step_min, step_max)
        # V19: a prototype switch is not discarded.  It is a one-sided signal
        # that the requested perturbation was too aggressive, so it may shrink
        # the next proposal but can never enlarge it.
        switch_max = float(self.cfg.get("synthetic_correction_switch_max", 0.90))
        switch_corr = torch.minimum(correction, torch.full_like(correction, switch_max))
        correction = torch.where(same_proto, correction, switch_corr)
        observed = (scales * correction).clamp(smin, smax)
        updated = 0
        for op in range(int(table.numel())):
            sel = valid & (op_idx == op)
            if bool(sel.any()):
                target_scale = observed[sel].median()
                table[op] = decay * table[op] + (1.0 - decay) * target_scale
                updated += 1
        table.clamp_(smin, smax)
        valid_fraction = float(valid.float().mean()) if valid.numel() else 0.0
        correction_mean = float(correction[valid].mean()) if bool(valid.any()) else 1.0
        return {
            "updated_operators": float(updated),
            "valid_fraction": valid_fraction,
            "correction_mean": correction_mean,
            "table_mean": float(table.mean()),
        }

    def _stage_bounds(self):
        """Three-stage V22 schedule: A normal foundation, B anomaly boundary, C fusion."""
        e = int(self.cfg["epochs"])
        fa = float(self.cfg["stage_a_fraction"])
        fb = float(self.cfg["stage_b_fraction"])
        if min(fa, fb) <= 0.0 or fa + fb >= 1.0:
            raise ValueError("V22 schedule requires A,B > 0 and A+B < 1; Stage C uses the remainder")
        a = max(1, int(round(e * fa)))
        b = max(a + 1, int(round(e * (fa + fb))))
        return e, min(a, e), min(b, e), e

    def _stage(self, epoch: int):
        _e, a, b, _c = self._stage_bounds()
        if epoch < a:
            return "A"
        if (
            bool(self.cfg.get("stage_b_early_stop_enabled", False))
            and self.stage_b_early_stop_next_epoch is not None
            and epoch >= int(self.stage_b_early_stop_next_epoch)
            and epoch < b
        ):
            return "C"
        if epoch < b:
            return "B"
        return "C"

    def _curriculum_progress(self, epoch: int, stage: str):
        """Independent deterministic curricula for representation and EC-ALOD."""
        _e, a, b, _c = self._stage_bounds()
        if stage == "A":
            raw = float(epoch) / float(max(1, a - 1)) if a > 1 else 1.0
            # Finish the topology-temperature curriculum before Stage A ends,
            # then optimise for the remaining epochs in the exact coordinate
            # system used for memory fitting, Stage B and inference.
            warmup_fraction = float(self.cfg.get("stage_a_backbone_warmup_fraction", 1.0))
            if not 0.0 < warmup_fraction <= 1.0:
                raise ValueError("stage_a_backbone_warmup_fraction must be in (0, 1]")
            bp = raw / warmup_fraction
            return min(max(bp, 0.0), 1.0), 0.0
        if stage == "B":
            raw = float(epoch - a) / float(max(1, b - a - 1)) if b - a > 1 else 1.0
            warmup_fraction = float(self.cfg.get("stage_b_alod_warmup_fraction", 1.0))
            if not 0.0 < warmup_fraction <= 1.0:
                raise ValueError("stage_b_alod_warmup_fraction must be in (0, 1]")
            ap = raw / warmup_fraction
            return 1.0, min(max(ap, 0.0), 1.0)
        return 1.0, 1.0

    def _stage_b_semantic_progress(self, epoch: int, stage: str) -> float:
        if stage != "B":
            return 0.0 if stage == "A" else 1.0
        _e, a, b, _c = self._stage_bounds()
        raw = float(epoch - a) / float(max(1, b - a - 1)) if b - a > 1 else 1.0
        return min(max(raw, 0.0), 1.0)

    def _steps_for_stage(self, stage: str) -> int:
        """Return a positive stage-specific step budget.

        Zero-valued stage overrides inherit the legacy global budget. Cached
        Stage C may instead request complete shuffled cache passes.
        """
        base = max(1, int(self.cfg["steps_per_epoch"]))
        if (
            stage == "C"
            and bool(self.cfg.get("ame_cache_enabled", True))
            and self.ame_cache
        ):
            passes = int(self.cfg.get("stage_c_cache_passes_per_epoch", 0))
            if passes > 0:
                return max(1, len(self.ame_cache) * passes)
        key = {
            "A": "stage_a_steps_per_epoch",
            "B": "stage_b_steps_per_epoch",
            "C": "stage_c_steps_per_epoch",
        }.get(stage)
        configured = int(self.cfg.get(key, 0)) if key else 0
        return configured if configured > 0 else base

    def _update_stage_b_early_stop(
        self,
        row: Dict[str, float],
        epoch: int,
        stage_a_end: int,
        stage_b_end: int,
        alod_progress: float,
    ) -> bool:
        """Transition to cached Stage C after TRAIN-synthetic quality plateaus."""
        if not bool(self.cfg.get("stage_b_early_stop_enabled", False)):
            return False
        completed = int(epoch - stage_a_end + 1)
        minimum = max(1, int(self.cfg.get("stage_b_early_stop_min_epochs", 18)))
        # Observe plateaus only after boundary hardness and sparse routing have
        # reached the exact inference-time coordinate system.
        if completed < minimum or float(alod_progress) < 1.0 - 1e-12:
            return False
        qgood = float(row.get("synthetic_quality_saturation", float("nan")))
        proto = float(row.get("synthetic_proto_good", float("nan")))
        if not (math.isfinite(qgood) and math.isfinite(proto)):
            return False
        quality = max(0.0, qgood) * max(0.0, proto)
        self.stage_b_quality_history.append(float(quality))
        smooth_n = max(1, int(self.cfg.get("stage_b_early_stop_smoothing", 3)))
        if len(self.stage_b_quality_history) < smooth_n:
            return False
        smoothed = float(np.mean(self.stage_b_quality_history[-smooth_n:]))
        delta = max(0.0, float(self.cfg.get("stage_b_early_stop_min_delta", 0.002)))
        if smoothed > self.stage_b_early_stop_best + delta:
            self.stage_b_early_stop_best = smoothed
            self.stage_b_early_stop_bad_epochs = 0
        else:
            self.stage_b_early_stop_bad_epochs += 1
        patience = max(1, int(self.cfg.get("stage_b_early_stop_patience", 5)))
        if self.stage_b_early_stop_bad_epochs < patience or (epoch + 1) >= stage_b_end:
            return False
        self.stage_b_early_stop_next_epoch = int(epoch + 1)
        print(
            f"[StageBEarlyStop] completed={completed} quality={quality:.4f} "
            f"smooth={smoothed:.4f} best={self.stage_b_early_stop_best:.4f} "
            f"patience={self.stage_b_early_stop_bad_epochs}/{patience}; next_stage=C"
        )
        return True

    def _can_reuse_final_memory(self) -> bool:
        """Whether the fitted TRAIN entity geometry still matches the backbone."""
        if not self.memory_ready:
            return False
        if not bool(self.cfg.get("reuse_final_memory_when_backbone_frozen", True)):
            return False
        if float(self.cfg.get("stage_bc_backbone_lr_ratio", 0.0)) != 0.0:
            return False
        if float(self.cfg.get("stage_c_backbone_lr_ratio", 0.0)) != 0.0:
            return False
        return True

    def _print_compute_plan(self):
        """Print the deterministic efficient-path call budget before training."""
        epochs, stage_a_end, stage_b_end, stage_c_end = self._stage_bounds()
        del epochs
        a_steps = self._steps_for_stage("A")
        b_steps = self._steps_for_stage("B")
        cycle_i = max(1, int(self.cfg.get("stage_a_cycle_interval", 1)))
        idem_i = max(1, int(self.cfg.get("stage_a_idempotence_interval", 4)))
        aug_i = max(1, int(self.cfg.get("stage_a_normal_aug_interval", 1)))
        cycle_o = int(self.cfg.get("stage_a_cycle_offset", 0)) % cycle_i
        idem_o = int(self.cfg.get("stage_a_idempotence_offset", 0)) % idem_i
        aug_o = int(self.cfg.get("stage_a_normal_aug_offset", 0)) % aug_i

        def _due_count(interval: int, offset: int) -> int:
            return sum(1 for step in range(a_steps) if ((step - offset) % interval) == 0)

        a_calls_epoch = (
            a_steps
            + _due_count(cycle_i, cycle_o)
            + _due_count(idem_i, idem_o)
            + _due_count(aug_i, aug_o)
        )
        a_calls = stage_a_end * a_calls_epoch
        b_epochs = max(0, stage_b_end - stage_a_end)
        if bool(self.cfg.get("stage_b_clean_cache_enabled", True)):
            cache_per = max(1, int(self.cfg.get("stage_b_clean_cache_per_entity", 4)))
            if len(self.specs) == 1:
                cache_per = max(cache_per, int(self.cfg.get("stage_b_clean_cache_single_entity", 16)))
            clean_cache_calls = cache_per * len(self.specs)
        else:
            clean_cache_calls = 0
        realize_interval = max(1, int(self.cfg.get("stage_b_realization_interval", 4)))
        adaptive_realize = bool(self.cfg.get("stage_b_adaptive_realization", True))
        if bool(self.cfg.get("stage_b_clean_cache_enabled", True)):
            # Adaptive V20 spends more physical calls while qgood is poor and
            # automatically becomes cheaper after the operator is grounded.
            if adaptive_realize:
                b_calls_min = clean_cache_calls + b_epochs * math.ceil(b_steps / 8)
                b_calls_max = clean_cache_calls + b_epochs * b_steps
                b_calls = clean_cache_calls + b_epochs * math.ceil(b_steps / 2)
            else:
                b_calls = clean_cache_calls + b_epochs * math.ceil(b_steps / realize_interval)
                b_calls_min = b_calls_max = b_calls
        else:
            b_calls_per_step = 2 if bool(self.cfg.get("efficient_synthetic_single_pass", True)) else 3
            b_calls = b_epochs * b_steps * b_calls_per_step
            b_calls_min = b_calls_max = b_calls
        per_entity = max(0, int(self.cfg.get("ame_cache_train_per_entity", self.cfg.get("ame_cache_batches_per_entity", 0))))
        val_per_entity = max(0, int(self.cfg.get("ame_cache_val_per_entity", 0)))
        cache_records = (
            per_entity * len(self.specs)
            if per_entity > 0
            else max(1, int(self.cfg.get("ame_cache_batches", 96)))
        )
        candidates_per_entity = max(
            per_entity + val_per_entity,
            int(self.cfg.get("ame_cache_candidates_per_entity", 0)),
        )
        cache_candidates = (
            candidates_per_entity * len(self.specs)
            if per_entity > 0
            else cache_records
        )
        cache_calls = 2 * cache_candidates if bool(
            self.cfg.get("ame_cache_enabled", True)
        ) else 0
        c_epochs = max(0, stage_c_end - stage_b_end)
        cache_passes = max(
            0, int(self.cfg.get("stage_c_cache_passes_per_epoch", 0))
        )
        cached_updates_per_epoch = (
            cache_records * cache_passes
            if bool(self.cfg.get("ame_cache_enabled", True)) and cache_passes > 0
            else self._steps_for_stage("C")
        )
        print(
            f"[ComputePlan] StageA={stage_a_end}x{a_steps} "
            f"backbone_calls={a_calls} ({a_calls_epoch / max(1, a_steps):.3f}/step); "
            f"StageB={b_epochs}x{b_steps} calls~{b_calls}"
            + (f" adaptive_range={b_calls_min}-{b_calls_max}; " if adaptive_realize else "; ")
            + f"AMECache={cache_candidates} candidates->{cache_records} records/"
            f"{cache_calls} calls; "
            f"StageC={c_epochs}x{cached_updates_per_epoch} AME-only updates="
            f"{c_epochs * cached_updates_per_epoch}; "
            f"main_backbone_total~{a_calls + b_calls + cache_calls} "
            "(excludes mandatory health/calibration/final evaluation)."
        )

    def _set_stage_lr(self, stage: str):
        for group in self.optimizer.param_groups:
            name = group.get("name")
            backbone_groups = {"backbone", "decoder_head", "future_head", "context_head"}
            if stage == "A":
                ratio = float(self.cfg.get("stage_a_lr_scale", 1.0)) if name in backbone_groups else 0.0
            elif stage == "B":
                if name == "backbone":
                    ratio = float(self.cfg["stage_bc_backbone_lr_ratio"])
                elif name == "decoder_head":
                    ratio = float(self.cfg.get("stage_b_decoder_lr_ratio", self.cfg.get("stage_b_scoring_head_lr_ratio", 0.0)))
                elif name == "future_head":
                    ratio = float(self.cfg.get("stage_b_future_lr_ratio", self.cfg.get("stage_b_scoring_head_lr_ratio", 0.0)))
                elif name == "context_head":
                    ratio = float(self.cfg.get("stage_b_context_lr_ratio", self.cfg.get("stage_b_scoring_head_lr_ratio", 0.0)))
                elif name == "other":
                    ratio = float(self.cfg["stage_bc_other_lr_ratio"])
                else:
                    ratio = 0.0
            elif stage == "C":
                if name in backbone_groups:
                    ratio = float(self.cfg.get("stage_c_backbone_lr_ratio", 0.0))
                elif name == "other":
                    ratio = float(self.cfg.get("stage_c_alod_lr_ratio", 0.0))
                else:
                    ratio = float(self.cfg.get("stage_c_ame_lr_ratio", 1.0))
            else:
                raise ValueError(f"unknown V22 training stage: {stage}")
            group["lr"] = float(self.cfg["lr"]) * ratio
            trainable = bool(ratio > 0.0)
            for param in group["params"]:
                param.requires_grad_(trainable)
