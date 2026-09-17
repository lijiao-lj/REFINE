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
    EntitySpec, EntityLoaderPool, resolve_entity_specs, _model_input,
    _aggregate_windows, _aggregate_windows_blend, _temporal_pyramid_score,
    _aggregate_masked_windows, _rankdata_average, _safe_spearman,
    _evidence_spearman_matrix_and_effective_rank,
)

class RuntimeTrainingMixin:
    def train(self):
        epochs = int(self.cfg["epochs"])
        history = []
        start_epoch = max(0, min(int(self.resume_epoch), epochs))
        prev_stage = self._stage(start_epoch - 1) if start_epoch > 0 else None
        if start_epoch > 0:
            print(f"[Resume] continuing from completed_epoch={start_epoch}; next_epoch={start_epoch + 1}")
        self._print_compute_plan()

        for epoch in range(start_epoch, epochs):
            stage = self._stage(epoch)
            if stage == "C" and self.stop_after_stage_b:
                print(
                    f"[QualityDegradedStageSkip] stage={stage} mode={self.fidelity_mode} "
                    "neural update skipped; experiment continues with persisted safe fallback."
                )
                continue
            backbone_progress, alod_progress = self._curriculum_progress(epoch, stage)
            semantic_progress = self._stage_b_semantic_progress(epoch, stage)
            self.model.set_progress(
                max(backbone_progress, alod_progress),
                backbone_progress=backbone_progress,
                alod_progress=alod_progress,
                semantic_progress=semantic_progress,
            )
            # Readiness checks are explicit rather than relying only on a stage
            # transition.  This makes resume from any same-build checkpoint safe,
            # including a Stage-A checkpoint whose entity metadata exists but
            # whose statistical manifold has not yet been fitted.
            if stage in {"B", "C"} and not self.memory_ready:
                if stage == "B":
                    self._restore_stage_a_best()
                    self._refresh_stage_a_health_for_gate()
                    self._check_stage_a_health_gate()
                print("[StageBoundary] fitting TRAIN-only entity geometry/topology/token memories...")
                self.fit_all_memories(fit_token_manifold=True)
                if stage == "B":
                    self.build_stage_b_clean_cache()
                # Persist an exact post-Stage-A boundary checkpoint.  This avoids
                # losing the final few A epochs if the first B step uncovers a
                # downstream integration bug, and includes the freshly fitted
                # TRAIN-only statistical memory needed by Stage B.
                if stage == "B":
                    _e0, _stage_a_end, _stage_b_end, _stage_c_end = self._stage_bounds()
                    if epoch == _stage_a_end:
                        self.save(
                            os.path.join(self.output_dir, "v22_balanced_stage_a.pt"),
                            _stage_a_end,
                        )
                        print(f"[StageAAnchor] checkpoint epoch={_stage_a_end}")
            # Resuming directly into Stage B can restore statistical memory from
            # a checkpoint while the ephemeral CPU clean-feature cache is empty.
            # Rebuild it once; otherwise the resumed run silently falls back to
            # one clean-backbone forward per training step.
            if (
                stage == "B"
                and self.memory_ready
                and bool(self.cfg.get("stage_b_clean_cache_enabled", True))
                and not self.stage_b_clean_cache
            ):
                self.build_stage_b_clean_cache()
            if stage == "C" and not self.calibration_ready:
                source = str(self.cfg.get("stage_c_calibration_source", "score_fit")).strip().lower()
                if source not in {"train", "score_fit"}:
                    raise ValueError(f"unsupported stage_c_calibration_source={source!r}")
                print(f"[StageBoundary] fitting {source.upper()} six-evidence ECDFs for Stage {stage}...")
                self.fit_all_calibrators(group=source)

            if stage == "C" and self.stage_c_pre_state is None:
                self.stage_c_pre_state = {k: v.detach().cpu().clone() for k, v in self.model.ame.state_dict().items()}
                # Optimize the candidate path during Stage C; production trust is
                # still granted only by held-out validation.  V20.4 kept trust=0
                # here, which made AP/BCE optimize the fallback instead of the
                # candidate residual once the fallback became truly static.
                self.model.ame.set_validation_trust(1.0)

            if (
                stage == "C"
                and bool(self.cfg.get("ame_cache_enabled", True))
                and not self.ame_cache
                and not self.stop_after_stage_b
            ):
                self.build_ame_cache()
                if self.stop_after_stage_b:
                    print("[StageCSkip] no sufficiently grounded TRAIN-synthetic cache; using validated strong baseline only and continuing")
                    continue

            # V22 Stage B keeps the shared normal backbone fixed; no
            # representation-memory refit is permitted here.
            prev_stage = stage

            self._set_stage_lr(stage)
            self.model.train()
            if stage in {"B", "C"}:
                # Even when B/D allow small backbone gradients, deterministic
                # eval-mode dropout keeps the coordinate system compatible with
                # the fitted normal manifold.  eval() does not disable gradients.
                self.model.backbone.eval()
            if stage == "C":
                self.model.context_encoder.eval()
                self.model.alod.eval()
                self.model.ame.train()
            sums: Dict[str, float] = {}
            metric_counts: Dict[str, int] = {}
            valid_steps = 0
            stage_steps = self._steps_for_stage(stage)
            cache_order: List[int] = []
            if stage == "C" and bool(self.cfg.get("ame_cache_enabled", True)):
                if not self.ame_cache:
                    print("[StageCSkipEpoch] empty AME cache; keeping safe baseline and continuing")
                    continue
                # Shuffle without replacement. If a legacy fixed step budget is
                # larger than the cache, start another shuffled complete pass.
                while len(cache_order) < stage_steps:
                    block = list(range(len(self.ame_cache)))
                    self.rng.shuffle(block)
                    cache_order.extend(block)
                cache_order = cache_order[:stage_steps]

            for step_idx in range(stage_steps):
                spec = None
                x = None
                cached_base = None
                realized_syn = None
                step_entity_key = "cached"
                _pred_realize_interval = self._adaptive_stage_b_realization_interval() if stage == "B" else 1
                use_b_cache = (
                    stage == "B"
                    and bool(self.cfg.get("stage_b_clean_cache_enabled", True))
                    and bool(self.stage_b_clean_cache)
                )
                if use_b_cache:
                    cached_clean = self._sample_stage_b_clean_cache()
                    if cached_clean is not None:
                        spec = EntitySpec(cached_clean["dataset"], cached_clean["entity"])
                        x = cached_clean["x"]
                        cached_base = cached_clean["base"]
                        step_entity_key = spec.key
                    else:
                        use_b_cache = False
                if not use_b_cache and not (stage == "C" and bool(self.cfg.get("ame_cache_enabled", True))):
                    spec, batch = self.pool.next_train_batch(self.rng)
                    x = _model_input(batch, self.device)
                    self.model.ensure_entity(spec.key, x.size(-1), spec.dataset_id)
                    step_entity_key = spec.key
                self.optimizer.zero_grad(set_to_none=True)

                if stage == "C" and bool(self.cfg.get("ame_cache_enabled", True)):
                    cached = self._tree_to_device(self.ame_cache[cache_order[step_idx]])
                    step_entity_key = str(cached.get("entity_key", "cached"))
                    loss, ld = self.model.cached_ame_losses(cached)
                elif stage == "A":
                    base = self.model.backbone(x)
                    backbone_calls = 1
                    rec_base = torch.nn.functional.huber_loss(
                        base["reconstruction"], x, delta=float(self.cfg["huber_delta"])
                    )
                    rec_norm = torch.nn.functional.huber_loss(
                        base["reconstruction_norm"], base["input_norm"],
                        delta=float(self.cfg["huber_delta"]),
                    )
                    rec_mix = min(max(float(self.cfg.get("stage_a_normalized_rec_mix", 0.0)), 0.0), 1.0)
                    rec_train = (1.0 - rec_mix) * rec_base + rec_mix * rec_norm

                    idem_interval = max(1, int(self.cfg.get("stage_a_idempotence_interval", 4)))
                    cycle_interval = max(1, int(self.cfg.get("stage_a_cycle_interval", 1)))
                    aug_interval = max(1, int(self.cfg.get("stage_a_normal_aug_interval", 1)))
                    idem_offset = int(self.cfg.get("stage_a_idempotence_offset", 0)) % idem_interval
                    cycle_offset = int(self.cfg.get("stage_a_cycle_offset", 0)) % cycle_interval
                    aug_offset = int(self.cfg.get("stage_a_normal_aug_offset", 0)) % aug_interval
                    idem_due = ((step_idx - idem_offset) % idem_interval) == 0
                    cycle_due = ((step_idx - cycle_offset) % cycle_interval) == 0
                    aug_due = ((step_idx - aug_offset) % aug_interval) == 0

                    zero = rec_base.new_tensor(0.0)
                    idem = None
                    cycle_l1 = None
                    cycle_cos = None
                    cycle_scale = None
                    cycle_health = None
                    idem_loss = zero
                    cycle_l1_loss = zero
                    cycle_cos_loss = zero

                    # Keep the original gradient semantics: cycle retains the
                    # decode path, while fixed-point idempotence sees a detached
                    # reconstruction. The V18.4 MSL offsets make their sparse
                    # schedules disjoint, so no redundant same-step forward is
                    # introduced in the production profile.
                    if cycle_due:
                        x_cycle, _ = self.model.backbone.decode_latent(
                            base["latent_tokens"], base["channel_tokens"], base["norm_stats"]
                        )
                        cycle_out = self.model.backbone(x_cycle)
                        backbone_calls += 1
                        z_ref = base["latent_tokens"].detach()
                        z_cycle = cycle_out["latent_tokens"]
                        cycle_l1 = torch.nn.functional.smooth_l1_loss(z_cycle, z_ref)
                        cycle_cos = (
                            1.0 - torch.nn.functional.cosine_similarity(
                                z_cycle, z_ref, dim=-1
                            )
                        ).mean()
                        zr = z_ref.square().mean(dim=-1).add(1e-8).sqrt()
                        zc = z_cycle.square().mean(dim=-1).add(1e-8).sqrt()
                        cycle_scale = torch.abs(torch.log(zc / zr)).mean()
                        cycle_health = 0.80 * cycle_cos + 0.20 * torch.tanh(cycle_scale)
                        cycle_l1_loss = float(cycle_interval) * cycle_l1
                        cycle_cos_loss = float(cycle_interval) * cycle_cos
                    if idem_due:
                        fixed = self.model.backbone(base["reconstruction"].detach())
                        backbone_calls += 1
                        idem = torch.nn.functional.smooth_l1_loss(
                            fixed["reconstruction"], base["reconstruction"].detach()
                        )
                        idem_loss = float(idem_interval) * idem

                    cross = base["cross_scale_error"].mean()
                    cross_health = base["cross_scale_health"].mean()
                    # P2: normal-preserving consistency regularization.  Mild
                    # jitter/scale augmentations should map to the same latent
                    # normal representation, improving downstream memory stability.
                    consistency = None
                    consistency_loss = zero
                    aug = None
                    if aug_due:
                        jitter_std = float(self.cfg.get("normal_aug_jitter_std", 0.01))
                        scale_std = float(self.cfg.get("normal_aug_scale_std", 0.02))
                        scale = 1.0 + scale_std * torch.randn(
                            (x.size(0), 1, x.size(-1)), device=x.device, dtype=x.dtype
                        )
                        x_aug = x * scale + jitter_std * torch.randn_like(x)
                        aug = self.model.backbone(x_aug)
                        backbone_calls += 1
                        g_ref = torch.nn.functional.normalize(base["global"].detach(), dim=-1)
                        g_aug = torch.nn.functional.normalize(aug["global"], dim=-1)
                        consistency = torch.nn.functional.smooth_l1_loss(g_aug, g_ref)
                        consistency_loss = float(aug_interval) * consistency

                    hg_losses = self.model.backbone.hypergraph_knowledge_losses(
                        base, aug=aug, mask_ratio=float(self.cfg.get("hg_mask_ratio", 0.10))
                    )
                    hg_prediction = hg_losses["prediction"]
                    hg_prediction_health = hg_losses["prediction_health"]
                    hg_consistency = hg_losses["consistency"]
                    hg_usage = hg_losses["usage"]
                    hg_sharp = hg_losses["sharp"]
                    hg_edge_separation = hg_losses["edge_separation"]
                    hg_mi_loss = hg_losses["mi_loss"]
                    hg_distill = hg_losses.get("distill", hg_prediction.new_tensor(0.0))
                    hg_distill_scale = hg_losses.get("distill_scale", hg_prediction.new_tensor(0.0))
                    context_valid = base.get("context_prediction_valid")
                    if context_valid is not None:
                        context_each = torch.nn.functional.smooth_l1_loss(
                            base["context_prediction"], base["latent_tokens"].detach(), reduction="none"
                        ).mean(dim=-1)
                        context_prediction = (context_each * context_valid).sum() / context_valid.sum().clamp_min(1.0)
                    else:
                        context_prediction = hg_prediction.new_tensor(0.0)
                    future_prediction = base.get("future_prediction_loss")
                    if future_prediction is None:
                        future_prediction = hg_prediction.new_tensor(0.0)

                    tinm_loss = zero
                    if bool(self.cfg.get("tinm_enabled", False)):
                        tinm_loss = 0.50 * idem_loss + 0.35 * cycle_l1_loss + 0.15 * cycle_cos_loss
                    loss = (
                        rec_train
                        + (0.0 if bool(self.cfg.get("tinm_enabled", False)) else float(self.cfg.get("lambda_idempotence", 0.35))) * idem_loss
                        + float(self.cfg.get("lambda_tinm", 0.12)) * tinm_loss
                        + float(self.cfg.get("lambda_cross_scale", 0.20)) * cross
                        + float(self.cfg.get("lambda_normal_consistency", 0.05)) * consistency_loss
                        + (0.0 if bool(self.cfg.get("tinm_enabled", False)) else float(self.cfg.get("lambda_latent_cycle_l1", 0.10))) * cycle_l1_loss
                        + (0.0 if bool(self.cfg.get("tinm_enabled", False)) else float(self.cfg.get("lambda_latent_cycle_cos", 0.05))) * cycle_cos_loss
                        + float(self.cfg.get("lambda_hg_prediction", 0.10)) * hg_prediction
                        + float(self.cfg.get("lambda_hg_consistency", 0.05)) * hg_consistency
                        + float(self.cfg.get("lambda_hg_usage", 0.05)) * hg_usage
                        + float(self.cfg.get("lambda_hg_sharp", 0.03)) * hg_sharp
                        + float(self.cfg.get("lambda_hg_edge_separation", 0.03)) * hg_edge_separation
                        + float(self.cfg.get("lambda_hg_mi", 0.01)) * hg_mi_loss
                        + float(self.cfg.get("lambda_hg_distill", 0.02)) * hg_distill_scale * hg_distill
                        + float(self.cfg.get("lambda_context_prediction", 0.10)) * context_prediction
                        + float(self.cfg.get("lambda_future_prediction", 0.15)) * future_prediction
                    )
                    ld = {
                        # Keep logging semantics honest: ``loss`` is the full
                        # Stage-A objective, while ``rec`` is reconstruction only.
                        # V15.0 accidentally logged rec=loss, which made the two
                        # columns identical and hid the regularizer contribution.
                        "rec": rec_base, "rec_base": rec_base,
                        "rec_norm": rec_norm, "rec_train": rec_train,
                        "cross_scale": cross,
                        "cross_scale_health": cross_health,
                        "tinm": tinm_loss,
                        "hg_prediction": hg_prediction,
                        "hg_prediction_health": hg_prediction_health,
                        "hg_usage": hg_usage,
                        "hg_sharp": hg_sharp,
                        "hg_edge_separation": hg_edge_separation,
                        "future_prediction": future_prediction,
                        "hg_mi_loss": hg_mi_loss,
                        "temporal_mi": hg_losses["temporal_mi"],
                        "channel_mi": hg_losses["channel_mi"],
                        "temporal_global_entropy": hg_losses["temporal_global_entropy"],
                        "channel_global_entropy": hg_losses["channel_global_entropy"],
                        "temporal_cond_entropy": hg_losses["temporal_cond_entropy"],
                        "channel_cond_entropy": hg_losses["channel_cond_entropy"],
                        "temporal_full_mi": hg_losses["temporal_full_mi"],
                        "channel_full_mi": hg_losses["channel_full_mi"],
                        "temporal_full_global_entropy": hg_losses["temporal_full_global_entropy"],
                        "channel_full_global_entropy": hg_losses["channel_full_global_entropy"],
                        "temporal_full_cond_entropy": hg_losses["temporal_full_cond_entropy"],
                        "channel_full_cond_entropy": hg_losses["channel_full_cond_entropy"],
                        "hg_distill": hg_distill,
                        "hg_distill_scale": hg_distill_scale,
                        "hg_teacher_confidence": hg_losses.get("teacher_confidence", hg_prediction.new_tensor(0.0)),
                        "hg_teacher_update_eligible": hg_losses.get("teacher_update_eligible", hg_prediction.new_tensor(0.0)),
                        "context_prediction": context_prediction,
                        "stage_a_backbone_calls": rec_base.new_tensor(float(backbone_calls)),
                    }
                    # Sparse diagnostics are omitted rather than recorded as
                    # zeros; metric_counts below averages only measured steps.
                    if idem is not None:
                        ld["idempotence"] = idem
                    if consistency is not None:
                        ld["normal_consistency"] = consistency
                    if aug is not None:
                        # Average graph JS only on steps where the benign
                        # augmentation graph was actually evaluated.
                        ld["hg_consistency"] = hg_consistency
                    if cycle_l1 is not None and cycle_cos is not None:
                        ld["latent_cycle_l1"] = cycle_l1
                        ld["latent_cycle_cos"] = cycle_cos
                        ld["latent_cycle_scale"] = cycle_scale
                        ld["latent_cycle_health"] = cycle_health
                else:
                    # V19 Stage-B uses frozen cached clean backbone views whenever
                    # possible.  Context/ALOD/AME heads are recomputed fresh.
                    if cached_base is not None:
                        clean = self.model.forward_from_backbone(
                            x, cached_base, spec.dataset_id, spec.key,
                            use_calibration=(stage == "C"),
                        )
                    else:
                        clean = self.model(
                            x, spec.dataset_id, spec.key,
                            use_calibration=(stage == "C"),
                        )

                    # Use the exact clean evidence coordinate system for paired
                    # synthetic effect signatures during Stage B.  This avoids
                    # clean/synthetic self-normalization cancelling the mechanism.
                    evidence_reference_stats = None
                    if stage == "B":
                        state = self.model.memory.get(spec.key)
                        evidence_reference_stats = state.evidence_calibrator.stats_from(
                            clean["raw_evidence"].detach()
                        )

                    realize_interval = _pred_realize_interval
                    do_realize = stage != "B" or (step_idx % realize_interval == 0)
                    syn_spec = self._generate_synthetic_corrected(
                        clean, spec.dataset_id, spec.key, decode=do_realize
                    )

                    intent_out = None
                    if stage == "B":
                        intent_out = self.model.analyze_synthetic_intent(
                            clean, syn_spec, spec.dataset_id, spec.key
                        )

                    if stage == "B" and not do_realize:
                        # Cheap mechanism step: no synthetic backbone forward.
                        loss, ld = self.model.fast_operator_knowledge_losses(
                            clean, syn_spec, intent_out
                        )
                        ld["stage_b_realization_anchor"] = x.new_tensor(0.0)
                    else:
                        if "x" not in syn_spec:
                            syn_spec = self.model._decode_synthetic_spec(
                                clean, syn_spec, spec.key
                            )
                        syn = self.model(
                            syn_spec["x"], spec.dataset_id, spec.key,
                            use_calibration=(stage == "C"),
                            evidence_reference_stats=evidence_reference_stats,
                        )
                        realized_syn = syn
                        ratio, boundary_q, proto_same, semantic_q = self.model.synthetic_fidelity_sample(
                            clean, syn, syn_spec
                        )
                        correction_diag = {
                            "updated_operators": 0.0, "valid_fraction": 0.0,
                            "correction_mean": 1.0, "table_mean": 1.0,
                        }
                        if stage == "B":
                            correction_diag = self._update_synthetic_correction_ema(
                                spec.key, syn_spec, ratio, proto_same
                            )
                        loss, ld = self.model.training_losses(
                            x, clean, syn, syn_spec, stage, intent_out=intent_out
                        )
                        ld["stage_b_realization_anchor"] = x.new_tensor(1.0 if stage == "B" else 0.0)
                        ld["synthetic_refine_steps"] = x.new_tensor(0.0)
                        ld["synthetic_reject_retries"] = x.new_tensor(0.0)
                        ld["synthetic_refine_quality_pre"] = boundary_q.mean().to(x.dtype)
                        ld["synthetic_refine_quality_post"] = boundary_q.mean().to(x.dtype)
                        ld["synthetic_refine_proto_pre"] = proto_same.mean().to(x.dtype)
                        ld["synthetic_refine_proto_post"] = proto_same.mean().to(x.dtype)
                        ld["synthetic_refine_semantic_post"] = semantic_q.mean().to(x.dtype)
                        ld["synthetic_refine_scale_abs"] = syn_spec.get(
                            "refine_scale", torch.ones(x.size(0), device=x.device, dtype=x.dtype)
                        ).abs().mean().to(x.dtype)
                        ld["synthetic_correction_updated_ops"] = x.new_tensor(correction_diag["updated_operators"])
                        ld["synthetic_correction_valid_fraction"] = x.new_tensor(correction_diag["valid_fraction"])
                        ld["synthetic_correction_step_mean"] = x.new_tensor(correction_diag["correction_mean"])
                        ld["synthetic_correction_table_mean"] = x.new_tensor(correction_diag["table_mean"])
                        if stage == "B":
                            _pre_coll = ld.get("pre_alod_effect_collision") if bool(self.cfg.get("pre_alod_enabled", False)) else None
                            self.stage_b_recent_quality = {
                                "qgood": float(ld.get("synthetic_quality_saturation", x.new_tensor(0.0)).detach()),
                                "proto": float(ld.get("synthetic_proto_good", ld.get("operator_proto_gate", x.new_tensor(0.0))).detach()),
                                "collision": float((_pre_coll if _pre_coll is not None else ld.get("operator_local_collision_rate", x.new_tensor(1.0))).detach()),
                                "effect_conf": float((1.0 - _pre_coll.detach()).clamp(0.0, 1.0)) if _pre_coll is not None else float(ld.get("operator_effect_code_confidence", x.new_tensor(0.0)).detach()),
                            }
                            ld["stage_b_realization_interval"] = x.new_tensor(float(realize_interval))

                if not torch.isfinite(loss).all():
                    print(
                        f"[NumericsSkip] epoch={epoch+1} stage={stage} entity={step_entity_key} "
                        f"reason=nonfinite_loss"
                    )
                    self.optimizer.zero_grad(set_to_none=True)
                    continue

                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), float(self.cfg["max_grad_norm"])
                )
                grad_norm_t = torch.as_tensor(grad_norm, device=self.device)
                if not torch.isfinite(grad_norm_t).all():
                    # clip_grad_norm_ does not make NaN/Inf gradients safe.  Never
                    # allow such a step to enter AdamW state or corrupt parameters.
                    print(
                        f"[NumericsSkip] epoch={epoch+1} stage={stage} entity={step_entity_key} "
                        f"reason=nonfinite_grad_norm"
                    )
                    self.optimizer.zero_grad(set_to_none=True)
                    continue

                self.optimizer.step()
                if stage == "A":
                    teacher_start = float(self.cfg.get("hg_distill_start_progress", 0.30))
                    eligible = bool(
                        backbone_progress >= teacher_start
                        and float(hg_losses.get("teacher_update_eligible", x.new_tensor(0.0)).detach()) >= 0.5
                    )
                    teacher_updated = self.model.backbone.update_hypergraph_teachers(eligible=eligible)
                    sums["hg_teacher_updated"] = sums.get("hg_teacher_updated", 0.0) + float(teacher_updated)
                    metric_counts["hg_teacher_updated"] = metric_counts.get("hg_teacher_updated", 0) + 1
                if stage == "B":
                    # V19 removes the dataset-level qgood bootstrap deadlock.
                    # Only realization anchors may update the bank, and the
                    # existing per-sample semantic-quality gate inside ALOD
                    # decides which residuals are trustworthy enough.
                    progress_start = float(self.cfg.get("operator_bank_ema_progress_start", 0.30))
                    if alod_progress >= progress_start and realized_syn is not None:
                        _, _, _, ema_semantic_q = self.model.synthetic_fidelity_sample(
                            clean, realized_syn, syn_spec
                        )
                        if bool(self.cfg.get("operator_bank_collision_gate_enabled", True)):
                            coll = float(ld.get("operator_local_collision_rate", x.new_tensor(1.0)).detach())
                            power = max(0.0, float(self.cfg.get("operator_bank_collision_power", 2.0)))
                            guard = max(0.0, 1.0 - min(max(coll, 0.0), 1.0)) ** power
                            ema_semantic_q = ema_semantic_q * float(guard)
                            ld["operator_bank_collision_guard"] = x.new_tensor(float(guard))
                        ema_diag = self.model.alod.ema_update_operator_bank(
                            realized_syn["alod_residual"],
                            realized_syn["alod_operator_similarity"],
                            syn_spec["time_mask"],
                            requested_index=syn_spec["operator_index"],
                            sample_quality=ema_semantic_q,
                        )
                    else:
                        ema_diag = {"updated": 0.0, "confidence": 0.0}
                    sums["operator_bank_ema_updated"] = sums.get("operator_bank_ema_updated", 0.0) + float(ema_diag["updated"])
                    sums["operator_bank_ema_confidence"] = sums.get("operator_bank_ema_confidence", 0.0) + float(ema_diag["confidence"])
                for k, v in ld.items():
                    if torch.is_tensor(v) and v.numel() == 1:
                        sums[k] = sums.get(k, 0.0) + float(v.detach())
                        metric_counts[k] = metric_counts.get(k, 0) + 1
                sums["loss"] = sums.get("loss", 0.0) + float(loss.detach())
                metric_counts["loss"] = metric_counts.get("loss", 0) + 1
                valid_steps += 1

            if valid_steps == 0:
                raise RuntimeError(
                    f"No numerically valid optimization steps in epoch {epoch+1} stage={stage}. "
                    "Inspect [NumericsSkip] lines instead of continuing with a corrupted model."
                )
            row = {
                k: v / max(1, metric_counts.get(k, valid_steps))
                for k, v in sums.items()
            }
            row.update({
                "epoch": epoch + 1,
                "stage": stage,
                "planned_steps": int(stage_steps),
                "valid_steps": int(valid_steps),
                "backbone_progress": float(backbone_progress),
                "alod_progress": float(alod_progress),
                "semantic_progress": float(semantic_progress),
            })
            history.append(row)
            if stage == "A":
                self._maybe_save_stage_a_best(row, epoch + 1)
            # Stage-aware logging: only print quantities that are active or
            # diagnostically useful in the current stage.  The full ``row`` is
            # still retained in history.json for post-hoc analysis.
            prefix = (
                f"Epoch {epoch+1:03d}/{epochs} [{stage}] "
                f"steps={valid_steps}/{stage_steps}"
            )
            if stage == "A":
                reg = max(0.0, row.get("loss", 0.0) - row.get("rec_train", row.get("rec", 0.0)))
                print(
                    f"{prefix} loss={row.get('loss', 0):.5f} rec={row.get('rec', 0):.5f} "
                    f"nrec={row.get('rec_norm', 0):.5f} trainrec={row.get('rec_train', row.get('rec', 0)):.5f} "
                    f"reg={reg:.5f} idem={row.get('idempotence', 0):.5f} "
                    f"cross={row.get('cross_scale', 0):.5f}/xh={row.get('cross_scale_health', 0):.5f} "
                    f"ncons={row.get('normal_consistency', 0):.5f} "
                    f"hg={row.get('hg_prediction', 0):.4f}/hgh={row.get('hg_prediction_health', 0):.4f}/"
                    f"js={row.get('hg_consistency', 0):.4f} "
                    f"fullMI={row.get('temporal_full_mi', 0):.3f}/{row.get('channel_full_mi', 0):.3f} "
                    f"maskMI={row.get('temporal_mi', 0):.3f}/{row.get('channel_mi', 0):.3f} "
                    f"GH={row.get('temporal_full_global_entropy', 0):.2f}/{row.get('channel_full_global_entropy', 0):.2f} "
                    f"CH={row.get('temporal_full_cond_entropy', 0):.2f}/{row.get('channel_full_cond_entropy', 0):.2f} "
                    f"str={row.get('hg_usage', 0):.3f}/{row.get('hg_sharp', 0):.3f}/{row.get('hg_edge_separation', 0):.3f} "
                    f"teach={row.get('hg_teacher_confidence', 0):.2f}/{row.get('hg_distill_scale', 0):.2f} "
                    f"cyc={row.get('latent_cycle_l1', 0):.5f}/{row.get('latent_cycle_cos', 0):.5f}/"
                    f"cyh={row.get('latent_cycle_health', 0):.5f} "
                    f"bbcalls={row.get('stage_a_backbone_calls', 0):.2f}/step "
                    f"progress={backbone_progress:.3f}"
                )
            elif stage == "B":
                print(
                    f"{prefix} loss={row.get('loss', 0):.5f} rec={row.get('rec', 0):.5f} "
                    f"bin={row.get('binary', 0):.4f} rank={row.get('rank', 0):.4f} "
                    f"op={row.get('operator', 0):.4f} op_post={row.get('operator_posterior', 0):.4f} "
                    f"op1/2={row.get('op_acc', 0):.3f}/{row.get('op_top2', 0):.3f} "
                    f"intent1/2={row.get('intent_op_acc', 0):.3f}/{row.get('intent_op_top2', 0):.3f} "
                    f"route1/2={row.get('route_acc', 0):.3f}/{row.get('route_top2', 0):.3f} "
                    f"iroute1/2={row.get('intent_route_acc', 0):.3f}/{row.get('intent_route_top2', 0):.3f} "
                    f"sparse1/2={row.get('route_sparse_acc', 0):.3f}/{row.get('route_sparse_top2', 0):.3f} "
                    f"tconf/gate={row.get('operator_target_confidence', 0):.3f}/{row.get('operator_target_gate', 0):.3f} "
                    f"fid/proto={row.get('operator_fidelity_gate', 0):.3f}/{row.get('operator_proto_gate', 0):.3f} "
                    f"qgood={row.get('synthetic_quality_saturation', 0):.3f} "
                    f"refq={row.get('synthetic_refine_quality_pre', 0):.3f}->{row.get('synthetic_refine_quality_post', 0):.3f} "
                    f"refp={row.get('synthetic_refine_proto_pre', 0):.3f}->{row.get('synthetic_refine_proto_post', 0):.3f} "
                    f"rstep/retry={row.get('synthetic_refine_steps', 0):.1f}/{row.get('synthetic_reject_retries', 0):.1f} sem={row.get('stage_b_semantic_gate', 0):.2f} "
                    f"pswitch={row.get('synthetic_proto_switch_rate', 0):.3f} "
                    f"opKL/rank={row.get('operator_intent_realized_kl', 0):.3f}/{row.get('operator_anomaly_rank', 0):.3f} "
                    f"opcos/coll={row.get('operator_local_max_cos', 0):.3f}/{row.get('operator_local_collision_rate', 0):.3f} "
                    f"anchor={row.get('stage_b_realization_anchor', 0):.2f} "
                    f"real={row.get('operator_realization_direction', 0):.3f}/{row.get('operator_realization_scale', 0):.3f} "
                    f"effect={row.get('operator_effect_signature', 0):.3f}/{row.get('operator_effect_realization', 0):.3f}/"
                    f"c{row.get('operator_effect_code_confidence', 0):.2f} "
                    f"PREap={row.get('pre_alod_soft_ap', 0):.3f}/{row.get('pre_alod_range_ap', 0):.3f} PREtail={row.get('pre_alod_normal_tail', 0):.4f} "
                    f"PREeff={row.get('pre_alod_effect_separation', 0):.3f}/"
                    f"{row.get('pre_alod_effect_consistency', 0):.3f}/c{row.get('pre_alod_effect_collision', 0):.2f} "
                    f"mech={row.get('operator_mechanism_balance', 0):.3f}/{row.get('operator_mechanism_separation', 0):.3f} "
                    f"bankema={row.get('operator_bank_ema_updated', 0):.3f}/{row.get('operator_bank_ema_confidence', 0):.3f} "
                    f"corr={row.get('synthetic_correction_valid_fraction', 0):.3f}/"
                    f"{row.get('synthetic_correction_step_mean', 1):.3f}/"
                    f"{row.get('synthetic_correction_table_mean', 1):.3f} "
                    f"progress={alod_progress:.3f}/sem={semantic_progress:.3f}"
                )
            else:
                # Stage C optimizes the validated reliability-safe fusion only.
                extra_op = ""
                print(
                    f"{prefix} loss={row.get('loss', 0):.5f} bin={row.get('binary', 0):.4f} "
                    f"rank={row.get('rank', 0):.4f} AP={row.get('soft_ap', 0):.4f}/{row.get('range_ap', 0):.4f} rel={row.get('ame_reliability', 0):.4f} "
                    f"route={row.get('ame_route', 0):.4f} pair={row.get('ame_pairwise', 0):.4f} bal={row.get('ame_load_balance', 0):.4f} dir={row.get('ame_direction', 0):.4f} "
                    f"regret={row.get('ame_regret', 0):.4f} H={row.get('ame_weight_entropy', 0):.3f} "
                    f"conf={row.get('ame_route_confidence', 0):.3f} ame={row.get('ame_objective', 0):.4f} "
                    f"frozen={row.get('frozen_objective', 0):.4f} preserve={row.get('preserve', 0):.4f}"
                    f"{extra_op}"
                )

            # Compact health report every 10 epochs.  These are diagnostics,
            # not additional losses or checkpoint-selection criteria.
            if (epoch + 1) % 10 == 0:
                if stage == "A":
                    print(
                        f"[Health:A] epoch={epoch+1} rec={row.get('rec', 0):.5f} "
                        f"nrec={row.get('rec_norm', 0):.5f} cross={row.get('cross_scale', 0):.5f}/xh={row.get('cross_scale_health', 0):.5f} "
                        f"cycle={row.get('latent_cycle_l1', 0):.5f}/cyh={row.get('latent_cycle_health', 0):.5f} "
                        f"ncons={row.get('normal_consistency', 0):.5f} "
                        f"hg={row.get('hg_prediction', 0):.4f}/hgh={row.get('hg_prediction_health', 0):.4f}/"
                        f"js={row.get('hg_consistency', 0):.4f} "
                        f"fullMI={row.get('temporal_full_mi', 0):.3f}/{row.get('channel_full_mi', 0):.3f} "
                        f"maskMI={row.get('temporal_mi', 0):.3f}/{row.get('channel_mi', 0):.3f} "
                        f"GH={row.get('temporal_full_global_entropy', 0):.2f}/{row.get('channel_full_global_entropy', 0):.2f} "
                        f"CH={row.get('temporal_full_cond_entropy', 0):.2f}/{row.get('channel_full_cond_entropy', 0):.2f} "
                        f"best_epoch={self.stage_a_best_epoch} best_health={self.stage_a_best_health:.6f}"
                    )
                elif stage == "B":
                    print(
                        f"[Health:B] epoch={epoch+1} route2={row.get('route_top2', 0):.3f} "
                        f"sparse2={row.get('route_sparse_top2', 0):.3f} "
                        f"op_post={row.get('operator_posterior', 0):.4f} "
                        f"tconf={row.get('operator_target_confidence', 0):.3f} "
                        f"gate={row.get('operator_target_gate', 0):.3f} "
                        f"fid={row.get('operator_fidelity_gate', 0):.3f} "
                        f"proto={row.get('synthetic_proto_good', 0):.3f} "
                        f"qgood={row.get('synthetic_quality_saturation', 0):.3f} "
                        f"pswitch={row.get('synthetic_proto_switch_rate', 0):.3f} "
                        f"coll={row.get('operator_local_collision_rate', 0):.3f} "
                        f"real={row.get('operator_realization_direction', 0):.3f} "
                        f"effect={row.get('operator_effect_realization', 0):.3f}"
                    )
                else:
                    print(
                        f"[Health:{stage}] epoch={epoch+1} rel={row.get('ame_reliability', 0):.4f} "
                        f"route={row.get('ame_route', 0):.4f} pair={row.get('ame_pairwise', 0):.4f} bal={row.get('ame_load_balance', 0):.4f} dir={row.get('ame_direction', 0):.4f} "
                        f"regret={row.get('ame_regret', 0):.4f} H={row.get('ame_weight_entropy', 0):.3f} "
                        f"conf={row.get('ame_route_confidence', 0):.3f} ame={row.get('ame_objective', 0):.4f}"
                    )

            # V20.5 compute-neutral Stage-C controller.  Probe held-out synthetic generalization
            # periodically and stop spending AME-only epochs when the candidate
            # repeatedly fails to beat static/mean/median/top2 baselines.
            if stage == "C" and bool(self.cfg.get("stage_c_early_stop_enabled", True)):
                interval = max(1, int(self.cfg.get("stage_c_validation_interval", 10)))
                _bounds = self._stage_bounds()
                c_local_epoch = (epoch + 1) - int(_bounds[2])
                if c_local_epoch > 0 and (c_local_epoch % interval == 0):
                    probe_ok, probe_report = self._validate_stage_c_and_set_trust(commit=False)
                    probe_score = float(probe_report.get("candidate", {}).get("combined", float("-inf")))
                    if probe_ok and probe_score > self.stage_c_best_score + 1e-8:
                        self.stage_c_best_score = probe_score
                        self.stage_c_best_report = probe_report
                        self.stage_c_best_state = {
                            k: v.detach().cpu().clone() for k, v in self.model.ame.state_dict().items()
                        }
                        self.stage_c_bad_checks = 0
                        print(f"[StageCBest] epoch={epoch+1} combined={probe_score:.4f}")
                    else:
                        self.stage_c_bad_checks += 1
                    patience = max(1, int(self.cfg.get("stage_c_validation_patience", 3)))
                    if self.stage_c_bad_checks >= patience:
                        if self.stage_c_best_state is not None:
                            self.model.ame.load_state_dict(
                                {k: v.to(self.device) for k, v in self.stage_c_best_state.items()}, strict=True
                            )
                            self.model.ame.set_validation_trust(
                                float(self.cfg.get("stage_c_validation_trust_on_pass", 1.0))
                            )
                            source = "BEST_VALIDATED_AME"
                        else:
                            if self.stage_c_pre_state is not None:
                                self.model.ame.load_state_dict(
                                    {k: v.to(self.device) for k, v in self.stage_c_pre_state.items()}, strict=True
                                )
                            self.model.ame.set_validation_trust(0.0)
                            source = "TRUE_STATIC_FALLBACK"
                        self.stop_after_stage_b = True
                        self.save(
                            os.path.join(self.output_dir, "v22_balanced_stage_c.pt"),
                            epoch + 1,
                        )
                        print(
                            f"[StageCEarlyStop] epoch={epoch+1} bad_checks={self.stage_c_bad_checks}/{patience} "
                            f"source={source} action=SKIP_REMAINING_STAGE_C_COMPUTE"
                        )
                        self._quality_notice(
                            "stage_c.early_stop", "DEGRADED" if source == "TRUE_STATIC_FALLBACK" else "WARN",
                            "held-out synthetic validation plateaued; remaining AME-only epochs are skipped",
                            [source, "SKIP_REMAINING_STAGE_C_COMPUTE", "CONTINUE_FINAL_EVALUATION"],
                            bad_checks=self.stage_c_bad_checks, patience=patience,
                        )
            if (epoch + 1) % 10 == 0:
                self.save(os.path.join(self.output_dir, "v22_balanced_last.pt"), epoch + 1)
            _e, _a, _b, _c = self._stage_bounds()
            # Early B1 fidelity health check. V20.4 never stops Stage B here;
            # it only reports the issue and leaves adaptive realization active.
            b1_frac = float(self.cfg.get("stage_b_fidelity_fraction", 0.30))
            b1_end = _a + max(1, int(math.ceil((_b - _a) * b1_frac)))
            if stage == "B" and (epoch + 1) == b1_end:
                target_refq = float(self.cfg.get("vp50_target_refine_quality_post", 0.45))
                target_b1_proto = float(self.cfg.get("vp50_target_b1_proto_good", 0.80))
                refq_now = float(row.get("synthetic_refine_quality_post", 0.0))
                proto_now = float(row.get("synthetic_refine_proto_post", row.get("synthetic_proto_good", 0.0)))
                ok_b1 = refq_now >= target_refq and proto_now >= target_b1_proto
                print(
                    f"[VP50Gate:B1] refq={refq_now:.3f}/{target_refq:.3f} "
                    f"proto={proto_now:.3f}/{target_b1_proto:.3f} status={'PASS' if ok_b1 else 'WARN'} action=CONTINUE"
                )
                if not ok_b1:
                    print("[VP50Gate:B1Continue] status=WARN action=CONTINUE; adaptive realization remains active")
                    self._quality_notice(
                        "stage_b.fidelity_b1",
                        "WARN",
                        "early physical-realization fidelity is below target",
                        ["KEEP_ADAPTIVE_REALIZATION", "CONTINUE_STAGE_B"],
                        refine_quality=refq_now,
                        refine_quality_target=target_refq,
                        proto_good=proto_now,
                        proto_target=target_b1_proto,
                    )
            stage_b_early_stopped = False
            if stage == "B":
                stage_b_early_stopped = self._update_stage_b_early_stop(
                    row, epoch, _a, _b, alod_progress
                )
            stage_b_complete = stage == "B" and (
                (epoch + 1) == _b or stage_b_early_stopped
            )
            if bool(self.cfg.get("audit_save_stage_b_checkpoint", True)) and stage_b_complete:
                target_qgood = float(self.cfg.get("vp50_target_qgood", 0.40))
                target_proto = float(self.cfg.get("vp50_target_proto_good", 0.85))
                target_route2 = float(self.cfg.get("vp50_target_route_top2", 0.55))
                qgood_now = float(row.get("synthetic_quality_saturation", 0.0))
                proto_now = float(row.get("synthetic_proto_good", 0.0))
                boundary_now = float(row.get("synthetic_boundary_good", 0.0))
                route2_now = float(row.get("route_top2", 0.0))
                require_route2 = bool(self.cfg.get("vp50_require_route_top2", False))
                ok = (
                    qgood_now >= target_qgood
                    and proto_now >= target_proto
                    and ((not require_route2) or route2_now >= target_route2)
                )
                adaptive = bool(self.cfg.get("fidelity_adaptive_fusion_enabled", True))
                self.fidelity_mode = self.model.set_fusion_fidelity_from_qgood(qgood_now)
                if adaptive and self.fidelity_mode == "low" and bool(
                    self.cfg.get("stop_ame_training_on_low_fidelity", True)
                ):
                    # V20.4: low fidelity is a quality state, not a stop signal.
                    # Continue into Stage C; hard cache screening + held-out synthetic
                    # validation/rollback provide the safety boundary.
                    self.stop_after_stage_b = False
                    self._quality_notice(
                        "stage_b.synthetic_fidelity",
                        "WARN",
                        "synthetic fidelity is low",
                        ["INCREASE_REALIZATION", "DOWNWEIGHT_OPERATOR", "HARD_SCREEN_AME_CACHE", "CONTINUE_STAGE_C"],
                        qgood=qgood_now,
                        proto_good=proto_now,
                        route_top2=route2_now,
                    )
                print(
                    f"[VP50Gate:B] boundary={boundary_now:.3f} qgood={qgood_now:.3f}/{target_qgood:.3f} "
                    f"proto={proto_now:.3f}/{target_proto:.3f} "
                    f"route2={route2_now:.3f}/{target_route2:.3f} require_route2={require_route2} "
                    f"status={'PASS' if ok else 'ADAPT'} fidelity_mode={self.fidelity_mode}"
                )
                # V18 adaptive fusion converts a failed synthetic teacher into a
                # conservative fallback policy instead of throwing away strong
                # evidence or spending 81 more expensive epochs on bad targets.
                if not ok:
                    print("[VP50Gate:BContinue] status=ADAPT action=CONTINUE; low-quality synthetic teachers are downweighted/rejected")
                    self._quality_notice(
                        "stage_b.vp50",
                        "WARN",
                        "Stage-B synthetic/operator quality is below target",
                        ["ADAPT_REALIZATION", "DOWNWEIGHT_LOW_FIDELITY", "REJECT_BAD_SYNTHETIC", "CONTINUE"],
                        qgood=qgood_now,
                        qgood_target=target_qgood,
                        proto_good=proto_now,
                        proto_target=target_proto,
                        route_top2=route2_now,
                        route_top2_target=target_route2,
                    )
                self.save(os.path.join(self.output_dir, "v22_balanced_stage_b.pt"), epoch + 1)
                print(f"[StageBAnchor] fidelity policy persisted epoch={epoch+1}")
            if (epoch + 1) == _c:
                ok_c, _c_report = self._validate_stage_c_and_set_trust()
                self.save(os.path.join(self.output_dir, "v22_balanced_stage_c.pt"), epoch + 1)
                if not ok_c:
                    print("[StageCContinue] validation=ROLLBACK action=CONTINUE with safe baseline")

        # Entity memory depends only on backbone coordinates. If the backbone
        # remained frozen after the mandatory A->B fit, reuse that exact state.
        if self._can_reuse_final_memory():
            print("[FinalFit] reusing exact TRAIN entity memories; backbone unchanged after fit...")
        else:
            print("[FinalFit] refitting entity memories from TRAIN only...")
            self.fit_all_memories(fit_token_manifold=True)

        final_source = str(self.cfg.get("final_calibration_source", "score_fit")).strip().lower()
        if final_source not in {"train", "score_fit"}:
            raise ValueError(f"unsupported final_calibration_source={final_source!r}")
        if self.calibration_ready and self.calibration_source == final_source:
            print(f"[FinalFit] keeping existing {final_source.upper()} six-evidence ECDFs...")
        else:
            print(f"[FinalFit] fitting final six-evidence ECDFs from {final_source.upper()} only...")
            self.fit_all_calibrators(group=final_source)
        print("[Audit] measuring SELECTION evidence utility (diagnostic only)...")
        self.audit_all_selection_evidence_utility()
        print(f"[FinalFit] conformal alpha mode={self.cfg.get('conformal_alpha_selection_mode', 'fixed')} (no test labels)...")
        self.select_all_conformal_alphas()
        print("[FinalFit] fitting final thresholds from CONFORMAL normal only...")
        self.fit_thresholds()
        self.save(os.path.join(self.output_dir, "v22_balanced_final.pt"), epochs)

        with open(os.path.join(self.output_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
        qpath = self._write_quality_report()
        print(f"[QualityReport] path={qpath} events={len(self.quality_events)}")
        return history
