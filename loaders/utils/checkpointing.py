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

class RuntimeCheckpointingMixin:
    def _checkpoint_nonfinite_keys(self, state, limit: int = 20):
        bad_keys = []
        for key, value in (state.get("model") or {}).items():
            if torch.is_tensor(value) and (value.is_floating_point() or value.is_complex()):
                if not torch.isfinite(value).all():
                    bad_keys.append(key)
                    if len(bad_keys) >= int(limit):
                        break
        return bad_keys

    def save(self, path: str, epoch: int):
        # Defensive checkpointing: recreate the parent at the exact moment of
        # saving and use an atomic rename so a killed process cannot leave a
        # half-written checkpoint at the final filename.
        path = os.path.abspath(os.path.expanduser(str(path)))
        parent = os.path.dirname(path)
        os.makedirs(parent, exist_ok=True)
        tmp_path = path + ".tmp"
        state = {
            "build_tag": RUNTIME_BUILD_TAG,
            "protocol": {
                "version": STRICT_PROTOCOL_VERSION,
                "entity_memory_source": "train",
                "evidence_ecdf_source": self.calibration_source,
                "threshold_source": "conformal_pvalue",
                "test_label_access": "after_prediction_freeze_only",
                "ame_router_mode": str(self.model.ame.router_mode),
                "ame_mono_prior_strength": float(self.cfg.get("ame_mono_prior_strength", 0.05)),
                "ame_direction_strength": float(self.cfg.get("ame_direction_strength", 0.15)),
                "ame_evidence_logit_scale": float(self.cfg.get("ame_evidence_logit_scale", 2.5)),
                "ame_context_logit_cap": float(self.cfg.get("ame_context_logit_cap", 0.15)),
                "operator_realized_target_mix": float(self.cfg.get("operator_realized_target_mix", 1.00)),
                "operator_quality_power": float(self.cfg.get("operator_quality_power", 1.0)),
                "operator_target_confidence_floor": float(self.cfg.get("operator_target_confidence_floor", 0.20)),
                "operator_target_confidence_full": float(self.cfg.get("operator_target_confidence_full", 0.60)),
                "ame_safe_beta_max": float(self.cfg.get("ame_safe_beta_max", 0.60)),
                "ame_robust_quantile": float(self.cfg.get("ame_robust_quantile", 0.75)),
                "ame_reliability_gamma": float(self.cfg.get("ame_reliability_gamma", 1.50)),
                "conformal_alpha_selection_mode": str(self.cfg.get("conformal_alpha_selection_mode", "fixed")),
                "operator_router_curriculum": bool(self.cfg.get("operator_router_curriculum", True)),
                "stage_c_calibration_source": str(self.cfg.get("stage_c_calibration_source", "score_fit")),
                "final_calibration_source": str(self.cfg.get("final_calibration_source", "score_fit")),
                "anchor_reuse_memory": bool(self.cfg.get("anchor_reuse_memory", True)),
                "stage_a_cycle_interval": int(self.cfg.get("stage_a_cycle_interval", 1)),
                "stage_a_idempotence_interval": int(self.cfg.get("stage_a_idempotence_interval", 4)),
                "stage_a_normal_aug_interval": int(self.cfg.get("stage_a_normal_aug_interval", 1)),
                "stage_b_steps_per_epoch": int(
                    self.cfg.get("stage_b_steps_per_epoch", 0)
                    or self.cfg.get("steps_per_epoch", 320)
                ),
                "ame_cache_batches_per_entity": int(
                    self.cfg.get("ame_cache_batches_per_entity", 0)
                ),
                "ame_cache_candidates_per_entity": int(
                    self.cfg.get("ame_cache_candidates_per_entity", 0)
                ),
                "ame_cache_qgood_threshold": float(
                    self.cfg.get("ame_cache_qgood_threshold", 0.80)
                ),
                "ame_cache_quality_weight": float(
                    self.cfg.get("ame_cache_quality_weight", 0.60)
                ),
                "ame_cache_proto_weight": float(
                    self.cfg.get("ame_cache_proto_weight", 0.30)
                ),
                "ame_cache_operator_entropy_weight": float(
                    self.cfg.get("ame_cache_operator_entropy_weight", 0.10)
                ),
                "stage_c_cache_passes_per_epoch": int(
                    self.cfg.get("stage_c_cache_passes_per_epoch", 0)
                ),
                "synthetic_correction_ema_enabled": bool(
                    self.cfg.get("synthetic_correction_ema_enabled", True)
                ),
                "synthetic_correction_ema_decay": float(
                    self.cfg.get("synthetic_correction_ema_decay", 0.95)
                ),
                "synthetic_correction_gain": float(
                    self.cfg.get("synthetic_correction_gain", 0.50)
                ),
                "synthetic_correction_step_min": float(
                    self.cfg.get("synthetic_correction_step_min", 0.80)
                ),
                "synthetic_correction_step_max": float(
                    self.cfg.get("synthetic_correction_step_max", 1.25)
                ),
                "stage_b_early_stop_enabled": bool(
                    self.cfg.get("stage_b_early_stop_enabled", False)
                ),
                "reuse_final_memory_when_backbone_frozen": bool(
                    self.cfg.get("reuse_final_memory_when_backbone_frozen", True)
                ),
            },
            "epoch": int(epoch),
            "cfg": self.cfg,
            "memory_metadata": self.model.memory.metadata(),
            "model": self.model.state_dict(),
            "thresholds": self.thresholds,
            "selected_alpha": self.selected_alpha,
            "selection_evidence_utility": self.selection_evidence_utility,
            "synthetic_correction_ema": {
                k: v.detach().cpu() for k, v in self.synthetic_correction_ema.items()
            },
            "fidelity_mode": self.fidelity_mode,
            "production_fusion_mode": str(self.model.production_fusion_mode),
            "stop_after_stage_b": bool(self.stop_after_stage_b),
            "stage_b_early_stop_next_epoch": self.stage_b_early_stop_next_epoch,
            "stage_b_early_stop_best": float(self.stage_b_early_stop_best),
            "stage_b_early_stop_bad_epochs": int(self.stage_b_early_stop_bad_epochs),
            "stage_b_quality_history": list(self.stage_b_quality_history),
            "stage_b_recent_quality": dict(self.stage_b_recent_quality),
            "stage_c_pre_state": self.stage_c_pre_state,
            "stage_c_validation_report": dict(self.stage_c_validation_report),
            "calibration_point_counts": dict(self.calibration_point_counts),
            "memory_ready": bool(self.memory_ready),
            "calibration_ready": bool(self.calibration_ready),
            "calibration_source": self.calibration_source,
            "stage_a_anchor_path": self.stage_a_anchor_path,
            "stage_a_best_health": float(self.stage_a_best_health),
            "stage_a_best_epoch": int(self.stage_a_best_epoch),
            "stage_a_health_reference_metrics": dict(self.stage_a_health_reference_metrics),
            "stage_a_selected_training_metrics": dict(self.stage_a_selected_training_metrics),
            "stage_a_last_training_metrics": dict(self.stage_a_last_training_metrics),
            "stage_a_last_training_epoch": int(self.stage_a_last_training_epoch),
            "stage_a_best_metrics": dict(self.stage_a_best_metrics),
            "stage_a_health_source": str(self.stage_a_health_source),
            "stage_a_health_entities": self.stage_a_health_entities,
            "quality_events": list(self.quality_events),
            "quality_failure_policy": self.quality_failure_policy,
            "optimizer": self.optimizer.state_dict(),
            "python_rng_state": self.rng.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        try:
            torch.save(state, tmp_path)
            os.replace(tmp_path, path)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            finally:
                raise
        print(f"[CheckpointSaved] epoch={int(epoch)} path={path}")

    def load(self, path: str):
        try:
            state = torch.load(path, map_location=self.device, weights_only=False)
        except TypeError:
            state = torch.load(path, map_location=self.device)

        # Never resume from a checkpoint that already contains NaN/Inf tensors.
        bad_keys = self._checkpoint_nonfinite_keys(state)
        if bad_keys:
            raise RuntimeError(
                "Checkpoint contains non-finite model tensors and cannot be safely resumed: "
                + ", ".join(bad_keys)
            )

        self.loaded_build_tag = state.get("build_tag")
        if self.loaded_build_tag != RUNTIME_BUILD_TAG:
            raise RuntimeError(
                f"V22 accepts only same-build checkpoints ({RUNTIME_BUILD_TAG}); got {self.loaded_build_tag!r}. "
                "Legacy checkpoint compatibility was intentionally removed from the clean codebase."
            )
        self.model.memory.restore_metadata(state.get("memory_metadata", {}))
        source_router = str((state.get("cfg") or {}).get("ame_router_mode", self.model.ame.router_mode)).lower()
        if source_router != self.model.ame.router_mode:
            raise RuntimeError(
                f"Checkpoint router_mode={source_router!r} but current config requests {self.model.ame.router_mode!r}."
            )
        self.model.load_state_dict(state["model"], strict=True)

        selected_fusion = str(state.get("production_fusion_mode", (state.get("cfg") or {}).get("production_fusion_mode", self.model.production_fusion_mode)))
        self.model.production_fusion_mode = selected_fusion
        self.cfg["production_fusion_mode"] = selected_fusion
        self.thresholds = state.get("thresholds", {})
        self.selected_alpha = {k: float(v) for k, v in state.get("selected_alpha", {}).items()}
        self.selection_evidence_utility = {k: {kk: float(vv) for kk, vv in d.items()} for k, d in state.get("selection_evidence_utility", {}).items()}
        loaded_correction = {}
        expected_operators = int(self.model.alod.num_operators)
        for key, value in state.get("synthetic_correction_ema", {}).items():
            table = torch.as_tensor(
                value, dtype=torch.float32
            ).detach().cpu().reshape(-1).clone()
            if (
                int(table.numel()) != expected_operators
                or not bool(torch.isfinite(table).all())
                or bool((table <= 0.0).any())
            ):
                raise RuntimeError(
                    f"invalid synthetic correction table in checkpoint: {key}"
                )
            loaded_correction[str(key)] = table
        self.synthetic_correction_ema = loaded_correction
        self.fidelity_mode = str(state.get("fidelity_mode", "unresolved"))
        self.stop_after_stage_b = bool(state.get("stop_after_stage_b", False))
        next_epoch = state.get("stage_b_early_stop_next_epoch")
        self.stage_b_early_stop_next_epoch = (
            None if next_epoch is None else int(next_epoch)
        )
        self.stage_b_early_stop_best = float(
            state.get("stage_b_early_stop_best", float("-inf"))
        )
        self.stage_b_early_stop_bad_epochs = int(
            state.get("stage_b_early_stop_bad_epochs", 0)
        )
        self.stage_b_quality_history = [
            float(v) for v in state.get("stage_b_quality_history", [])
        ]
        self.stage_b_recent_quality = {str(k): float(v) for k, v in state.get("stage_b_recent_quality", self.stage_b_recent_quality).items()}
        self.stage_c_pre_state = state.get("stage_c_pre_state")
        self.stage_c_validation_report = dict(state.get("stage_c_validation_report", {}))
        self.calibration_point_counts = {str(k): int(v) for k, v in state.get("calibration_point_counts", {}).items()}
        self.ame_cache = []
        self.ame_val_cache = []
        memory_keys = list((state.get("memory_metadata") or {}).keys())
        memory_fitted = bool(memory_keys) and all(
            bool(self.model.memory.get(k).prototype.fitted.item())
            and bool(self.model.memory.get(k).token_manifold.fitted.item())
            for k in memory_keys
        )
        # Metadata alone is not evidence that geometry is ready: Stage-A
        # checkpoints already contain lazily-created entity states.  Persist and
        # validate the readiness flag so a resumed Stage-A run still performs
        # the mandatory TRAIN-only memory fit at the A->B boundary.
        self.memory_ready = bool(state.get("memory_ready", memory_fitted)) and memory_fitted
        calibration_fitted = self.memory_ready and bool(memory_keys) and all(
            bool(self.model.memory.get(k).evidence_calibrator.ecdf_fitted.item())
            for k in memory_keys
        )
        self.calibration_ready = bool(
            state.get("calibration_ready", calibration_fitted)
        ) and calibration_fitted
        self.calibration_source = state.get(
            "calibration_source", (state.get("protocol") or {}).get("evidence_ecdf_source")
        )
        self.stage_a_anchor_path = state.get("stage_a_anchor_path")
        self.stage_a_best_health = float(state.get("stage_a_best_health", self.stage_a_best_health))
        self.stage_a_best_epoch = int(state.get("stage_a_best_epoch", self.stage_a_best_epoch))
        def _restore_stage_a_metric_row(values):
            """Restore Stage-A metric rows without assuming every field is numeric.

            Training rows intentionally contain metadata such as ``stage='A'`` in
            addition to scalar metrics.  Older checkpoints therefore cannot be
            deserialized by blindly applying ``float`` to every value.  Keep
            non-numeric metadata verbatim while normalizing numeric scalars.
            """
            restored = {}
            for k, v in (values or {}).items():
                key = str(k)
                if isinstance(v, bool) or v is None or isinstance(v, str):
                    restored[key] = v
                    continue
                try:
                    restored[key] = float(v)
                except (TypeError, ValueError):
                    restored[key] = v
            return restored

        self.stage_a_health_reference_metrics = _restore_stage_a_metric_row(
            state.get("stage_a_health_reference_metrics", {})
        )
        self.stage_a_selected_training_metrics = _restore_stage_a_metric_row(
            state.get("stage_a_selected_training_metrics", {})
        )
        self.stage_a_last_training_metrics = _restore_stage_a_metric_row(
            state.get("stage_a_last_training_metrics", {})
        )
        self.stage_a_last_training_epoch = int(state.get("stage_a_last_training_epoch", 0))
        self.stage_a_best_metrics = _restore_stage_a_metric_row(
            state.get("stage_a_best_metrics") or {}
        )
        self.stage_a_health_source = str(
            state.get("stage_a_health_source", "checkpoint_training_epoch_mean")
        )
        self.stage_a_health_entities = {
            str(key): _restore_stage_a_metric_row(values)
            for key, values in (state.get("stage_a_health_entities") or {}).items()
        }
        self.quality_events = list(state.get("quality_events") or [])
        self.quality_failure_policy = "warn_repair_degrade_continue"

        # Only same-build V22 checkpoints are resumable; no legacy model branch
        # is kept in the upgraded code path.
        self.resume_epoch = max(0, int(state.get("epoch", 0)))

        opt_state = state.get("optimizer")
        if opt_state is not None:
            try:
                self.optimizer.load_state_dict(opt_state)
                print("[Resume] optimizer state restored")
            except Exception as exc:
                print(f"[Resume] optimizer state not restored ({exc}); using fresh AdamW moments")
        elif self.resume_epoch > 0:
            print("[Resume] checkpoint has no optimizer state; using fresh AdamW moments")

        if state.get("python_rng_state") is not None:
            try:
                self.rng.setstate(state["python_rng_state"])
            except Exception:
                pass
        if state.get("numpy_rng_state") is not None:
            try:
                np.random.set_state(state["numpy_rng_state"])
            except Exception:
                pass
        if state.get("torch_rng_state") is not None:
            try:
                torch.set_rng_state(state["torch_rng_state"].cpu())
            except Exception:
                pass
        if torch.cuda.is_available() and state.get("cuda_rng_state_all") is not None:
            try:
                torch.cuda.set_rng_state_all(state["cuda_rng_state_all"])
            except Exception:
                pass

        # Same coordinate system used by the final Stage-A manifold and all
        # strict inference/calibration paths.  A resumed training loop will set
        # the appropriate stage-specific values before its next optimization step.
        self.model.set_progress(1.0, backbone_progress=1.0, alod_progress=1.0)
        return state
