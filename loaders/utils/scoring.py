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
    RUNTIME_BUILD_TAG,
    EntitySpec, EntityLoaderPool, resolve_entity_specs, _model_input,
    _aggregate_windows, _aggregate_windows_blend, _temporal_pyramid_score,
    _aggregate_masked_windows, _rankdata_average, _safe_spearman,
    _evidence_spearman_matrix_and_effective_rank,
)

class RuntimeScoringMixin:
    @torch.no_grad()
    def _entity_point_outputs(self, spec: EntitySpec, group: str, include_aux: bool = False):
        """Inference from features only.  This method has no label access."""
        loader = self.pool.get(spec, group)
        self.model.eval()
        point_first_static = bool(self.cfg.get("point_first_calibration_enabled", False)) and (
            (not bool(self.cfg.get("ame_production_enabled", False)))
            or (
                str(self.cfg.get("ame_router_mode", "reliability_safe")).lower() == "reliability_safe"
                and float(self.model.ame.validation_trust) <= 1e-8
            )
        )
        score_w, starts, valids = [], [], []
        raw_w, evidence_w, rank_evidence_w, signed_w, safe_evidence_w, weight_w, reliability_w = [], [], [], [], [], [], []
        fusion_reliability_w = []
        pre_alod_conf_w = []
        unknown_w, known_w, structural_w, opconf_w, opidconf_w, posterior_w, beta_w = [], [], [], [], [], [], []
        learned_w, specialist_w, robust_w = [], [], []
        routing_logits_w, prior_logits_w = [], []

        for batch in loader:
            x = _model_input(batch, self.device)
            out = self.model(x, spec.dataset_id, spec.key, use_calibration=True)
            score_w.append(out["anomaly_score"].detach().cpu().numpy())
            starts.append(torch.as_tensor(batch["window_start"]).cpu().numpy())
            valids.append(torch.as_tensor(batch["valid_length"]).cpu().numpy())
            if include_aux or point_first_static:
                raw_w.append(out["raw_evidence"].detach().cpu().numpy())
            if point_first_static and bool(self.cfg.get("pre_alod_enabled", False)):
                pre_alod_conf_w.append(out["alod_operator_anomaly_confidence"].detach().cpu().numpy())
            if point_first_static and not include_aux:
                reliability_w.append(out["evidence_reliability"].detach().cpu().numpy())
                fusion_reliability_w.append(out.get("fusion_reliability", out["evidence_reliability"]).detach().cpu().numpy())
            if include_aux:
                evidence_w.append(out["evidence"].detach().cpu().numpy())
                rank_evidence_w.append(out["rank_evidence"].detach().cpu().numpy())
                signed_w.append(out["signed_evidence"].detach().cpu().numpy())
                safe_evidence_w.append(out["ame_safe_evidence"].detach().cpu().numpy())
                weight_w.append(out["evidence_weight"].detach().cpu().numpy())
                reliability_w.append(out["evidence_reliability"].detach().cpu().numpy())
                fusion_reliability_w.append(out.get("fusion_reliability", out["evidence_reliability"]).detach().cpu().numpy())
                unknown_w.append(out["alod_unknown_prob"].detach().cpu().numpy())
                known_w.append(out["alod_known_score"].detach().cpu().numpy())
                structural_w.append(out["alod_structural_score"].detach().cpu().numpy())
                opconf_w.append(out["alod_operator_confidence"].detach().cpu().numpy())
                opidconf_w.append(out["alod_operator_id_confidence"].detach().cpu().numpy())
                posterior_w.append(out["alod_operator_posterior_point"].detach().cpu().numpy())
                beta_w.append(out["ame_specialist_beta"].detach().cpu().numpy())
                learned_w.append(out["ame_learned"].detach().cpu().numpy())
                specialist_w.append(out["ame_specialist"].detach().cpu().numpy())
                robust_w.append(out["ame_robust"].detach().cpu().numpy())
                routing_logits_w.append(out["ame_routing_logits"].detach().cpu().numpy())
                prior_logits_w.append(out["ame_prior_logits"].detach().cpu().numpy())

        t = int(self.cfg["window_size"])
        sw = np.concatenate(score_w, axis=0) if score_w else np.zeros((0, t), dtype=np.float32)
        st = np.concatenate(starts, axis=0) if starts else np.zeros((0,), dtype=np.int64)
        vl = np.concatenate(valids, axis=0) if valids else np.zeros((0,), dtype=np.int64)
        q = float(self.cfg.get("point_aggregation_quantile", 0.75))
        reducer = str(self.cfg.get("point_aggregation_reducer", "quantile")).lower()
        mix = float(self.cfg.get("point_aggregation_mix", 0.50))
        def _finalize_point_score(point_score: np.ndarray) -> np.ndarray:
            point_score = np.asarray(point_score, dtype=np.float64)
            # V22 composes multi-scale temporal aggregation and boundary
            # persistence instead of making them mutually exclusive.
            if bool(self.cfg.get("temporal_pyramid_enabled", True)):
                point_score = _temporal_pyramid_score(
                    point_score,
                    kernels=tuple(self.cfg.get("temporal_pyramid_kernels", [1,3,7,15,31])),
                    weights=tuple(self.cfg.get("temporal_pyramid_weights", [0.50,0.20,0.15,0.10,0.05])),
                )
            if bool(self.cfg.get("boundary_preserving_aggregation_enabled", True)):
                def _ma(a,k):
                    if k<=1:return a
                    ker=np.ones(k,dtype=np.float64)/float(k); return np.convolve(a,ker,mode='same')
                short=_ma(point_score,3); long=0.6*_ma(point_score,7)+0.4*_ma(point_score,15)
                thr=float(self.cfg.get("boundary_persist_threshold",0.60)); tau=max(float(self.cfg.get("boundary_persist_temperature",0.08)),1e-4)
                gate=1.0/(1.0+np.exp(-np.clip((short-thr)/tau,-30.0,30.0)))
                lam=float(self.cfg.get("boundary_persist_lambda",0.20))
                point_score=point_score+lam*gate*np.maximum(long-point_score,0.0)
            return np.asarray(point_score,dtype=np.float64)

        scores = _finalize_point_score(
            _aggregate_windows_blend(sw, st, vl, reducer=reducer, quantile=q, mix=mix)
        )
        point_first_evidence = None
        point_first_upper = None
        point_first_lower = None
        point_first_signed = None
        point_first_static_score = None
        if point_first_static and raw_w:
            raw_point = _aggregate_windows_blend(
                np.concatenate(raw_w, axis=0), st, vl,
                reducer=reducer, quantile=q, mix=mix,
            )
            state = self.model.memory.get(spec.key)
            cal = state.point_evidence_calibrator
            if bool(cal.ecdf_fitted.item()):
                raw_t = torch.as_tensor(raw_point, device=self.device, dtype=torch.float32).unsqueeze(0)
                calibration_mode = str(self.cfg.get("production_calibration_mode", "probability")).strip().lower()
                if calibration_mode == "rank_bounded" and bool(self.cfg.get("rank_preserving_calibration_enabled", True)):
                    ev_t, _up_t, _lo_t, _sg_t = cal.bounded_rank_tail_evidence(
                        raw_t, stats=None, tau=float(self.cfg.get("rank_bounded_tau", 4.0))
                    )
                else:
                    ev_t, _up_t, _lo_t, _sg_t = cal.tail_evidence(raw_t, stats=None)
                rel = cal.calibration_reliability(ev_t.dtype, ev_t.device).clamp_min(1e-5)
                # Preserve model-level HG/regime reliability in final point-first
                # scoring instead of reconstructing a different fusion contract.
                model_rel_win = np.concatenate(fusion_reliability_w,axis=0) if fusion_reliability_w else None
                if model_rel_win is not None:
                    model_rel_point=_aggregate_windows(model_rel_win,st,vl,reducer="mean")
                    rel_t=torch.as_tensor(model_rel_point,device=self.device,dtype=ev_t.dtype).unsqueeze(0).clamp_min(1e-5)
                else:
                    rel_t=rel.view(1,1,-1).expand_as(ev_t)
                prod_ev_t = self.model._production_directional_evidence(ev_t, _up_t, _lo_t)
                point_score_t = self.model._production_static_fusion(prod_ev_t, rel_t)
                point_first_evidence = prod_ev_t.squeeze(0).detach().cpu().numpy()
                point_first_upper = _up_t.squeeze(0).detach().cpu().numpy()
                point_first_lower = _lo_t.squeeze(0).detach().cpu().numpy()
                point_first_signed = _sg_t.squeeze(0).detach().cpu().numpy()
                point_first_static_score = point_score_t.squeeze(0).detach().cpu().numpy()
                scores = _finalize_point_score(point_first_static_score)
                _pf_mode = f"POINT_FIRST_{calibration_mode.upper()}_{self.model.production_fusion_mode.upper()}"
                print(
                    f"[PointFirstCalibration] {spec.key} group={group} points={len(scores)} "
                    f"mode={_pf_mode}"
                )
        out = {"scores": scores}

        if include_aux and score_w:
            evw = np.concatenate(evidence_w, axis=0)
            rank_evw = np.concatenate(rank_evidence_w, axis=0) if rank_evidence_w else evw
            safe_evw = np.concatenate(safe_evidence_w, axis=0)
            signed_win = np.concatenate(signed_w, axis=0)
            relw = np.concatenate(reliability_w, axis=0)
            ww = np.concatenate(weight_w, axis=0)
            learned_win = np.concatenate(learned_w, axis=0)
            specialist_win = np.concatenate(specialist_w, axis=0)
            robust_win = np.concatenate(robust_w, axis=0)
            beta_win = np.concatenate(beta_w, axis=0)
            routing_logits_win = np.concatenate(routing_logits_w, axis=0)
            prior_logits_win = np.concatenate(prior_logits_w, axis=0)

            # Fusion branches: no labels are used here and every branch uses the
            # exact production point reducer, so they are strict post-inference
            # diagnostics rather than test-time model selection.
            fixed_mean6_w = evw.mean(axis=-1)
            fixed_median6_w = np.median(evw, axis=-1)
            fixed_max6_w = evw.max(axis=-1)
            fixed_top2_w = np.partition(evw, -2, axis=-1)[..., -2:].mean(axis=-1)
            fusion_audit = {
                "current": scores,
                "learned": _finalize_point_score(_aggregate_windows_blend(learned_win, st, vl, reducer=reducer, quantile=q, mix=mix)),
                "specialist": _finalize_point_score(_aggregate_windows_blend(specialist_win, st, vl, reducer=reducer, quantile=q, mix=mix)),
                "robust": _finalize_point_score(_aggregate_windows_blend(robust_win, st, vl, reducer=reducer, quantile=q, mix=mix)),
                "mean6": _finalize_point_score(_aggregate_windows_blend(fixed_mean6_w, st, vl, reducer=reducer, quantile=q, mix=mix)),
                "median6": _finalize_point_score(_aggregate_windows_blend(fixed_median6_w, st, vl, reducer=reducer, quantile=q, mix=mix)),
                "max6": _finalize_point_score(_aggregate_windows_blend(fixed_max6_w, st, vl, reducer=reducer, quantile=q, mix=mix)),
                "top2mean": _finalize_point_score(_aggregate_windows_blend(fixed_top2_w, st, vl, reducer=reducer, quantile=q, mix=mix)),
            }

            # Family-diverse specialist audit for the V20.7 evidence bank.
            # rec/local remain one reconstruction-context family; frequency,
            # density, relation/raw-frequency, and contrast each retain their
            # own vote so new information is not hidden by legacy grouping.
            if bool(self.cfg.get("audit_family_diverse_top2", True)):
                candidate = evw * (0.50 + 0.50 * relw)
                families = ((0, 1), (2,), (3,), (4,), (5,))
                family_candidate, family_evidence = [], []
                for ids in families:
                    sub_c = candidate[..., list(ids)]
                    sub_e = evw[..., list(ids)]
                    arg = np.argmax(sub_c, axis=-1)
                    pick = np.take_along_axis(sub_e, arg[..., None], axis=-1)[..., 0]
                    family_candidate.append(np.max(sub_c, axis=-1))
                    family_evidence.append(pick)
                fc = np.stack(family_candidate, axis=-1)
                fe = np.stack(family_evidence, axis=-1)
                top_family = np.argsort(fc, axis=-1)[..., -2:][..., ::-1]
                top_fe = np.take_along_axis(fe, top_family, axis=-1)
                a = float(self.cfg.get("ame_specialist_top1_weight", 0.70))
                family_top2_w = a * top_fe[..., 0] + (1.0 - a) * top_fe[..., 1]
                fusion_audit["family_top2"] = _finalize_point_score(
                    _aggregate_windows_blend(family_top2_w, st, vl, reducer=reducer, quantile=q, mix=mix)
                )

            if point_first_evidence is not None:
                # In true-static point-first mode, diagnostics must reflect the
                # evidence coordinate that actually produced ``current``.
                pev = np.asarray(point_first_evidence, dtype=np.float64)
                fusion_audit["robust"] = scores
                fusion_audit["mean6"] = _finalize_point_score(pev.mean(axis=-1))
                fusion_audit["median6"] = _finalize_point_score(np.median(pev, axis=-1))
                fusion_audit["max6"] = _finalize_point_score(pev.max(axis=-1))
                fusion_audit["top2mean"] = _finalize_point_score(
                    np.partition(pev, -2, axis=-1)[..., -2:].mean(axis=-1)
                )

            # Exact production fusion counterfactuals.  V20+ reliability-safe
            # fusion is a bounded residual around the robust baseline. Every
            # audit branch is passed through the exact same point post-processing
            # (including the temporal pyramid) as the canonical score.
            v15_safe = str(self.cfg.get("ame_router_mode", "reliability_safe")).lower() == "reliability_safe"
            if v15_safe:
                beta_max = float(self.cfg.get("ame_residual_beta_cap", 0.30))
                residual_cap = float(self.cfg.get("ame_residual_score_cap", 0.20))
                for scale in self.cfg.get("audit_beta_scales", [0.0, 0.5, 1.0, 1.5]):
                    scale = float(scale)
                    b2 = np.clip(beta_win * scale, 0.0, beta_max)
                    delta2 = np.clip(learned_win - robust_win, -residual_cap, residual_cap)
                    s2 = robust_win + b2 * delta2
                    tag = str(scale).replace(".", "p")
                    fusion_audit[f"beta_x{tag}"] = _finalize_point_score(
                        _aggregate_windows_blend(s2, st, vl, reducer=reducer, quantile=q, mix=mix)
                    )
                    if abs(scale - 1.0) < 1e-12 and not bool(self.cfg.get("pre_alod_enabled", False)):
                        self._audit_close(
                            "bounded_residual_beta_reconstruction",
                            fusion_audit[f"beta_x{tag}"],
                            scores,
                        )
            else:
                brw = float(self.cfg.get("ame_base_robust_weight", 0.15))
                base_win = (1.0 - brw) * learned_win + brw * robust_win
                beta_max = float(self.cfg.get("ame_specialist_beta_max", 0.35))
                for scale in self.cfg.get("audit_beta_scales", [0.0, 0.5, 1.0, 1.5]):
                    scale = float(scale)
                    b2 = np.clip(beta_win * scale, 0.0, beta_max)
                    s2 = (1.0 - b2) * base_win + b2 * specialist_win
                    tag = str(scale).replace(".", "p")
                    fusion_audit[f"beta_x{tag}"] = _finalize_point_score(
                        _aggregate_windows_blend(s2, st, vl, reducer=reducer, quantile=q, mix=mix)
                    )

            old_floor = float(self.cfg.get("ame_min_evidence_weight", 0.002))
            denom = max(1e-8, 1.0 - 6.0 * old_floor)
            wsoft = np.clip((ww - old_floor) / denom, 0.0, None)
            wsoft = wsoft / np.clip(wsoft.sum(axis=-1, keepdims=True), 1e-8, None)
            for floor in self.cfg.get("audit_weight_floors", [0.0, 0.005, 0.02, 0.05, 0.08]):
                floor = float(floor)
                if floor < 0.0 or 6.0 * floor >= 1.0:
                    continue
                w2 = floor + (1.0 - 6.0 * floor) * wsoft
                learned2 = ((safe_evw if v15_safe else evw) * w2).sum(axis=-1)
                if v15_safe:
                    residual_cap = float(self.cfg.get("ame_residual_score_cap", 0.20))
                    delta2 = np.clip(learned2 - robust_win, -residual_cap, residual_cap)
                    score2 = robust_win + beta_win * delta2
                else:
                    brw = float(self.cfg.get("ame_base_robust_weight", 0.15))
                    base2 = (1.0 - brw) * learned2 + brw * robust_win
                    score2 = (1.0 - beta_win) * base2 + beta_win * specialist_win
                tag = str(floor).replace(".", "p")
                fusion_audit[f"floor_{tag}"] = _finalize_point_score(
                    _aggregate_windows_blend(score2, st, vl, reducer=reducer, quantile=q, mix=mix)
                )
                if abs(floor - old_floor) < 1e-12:
                    self._audit_close(
                        "evidence_weight_floor_reconstruction",
                        fusion_audit[f"floor_{tag}"],
                        scores,
                    )

            reducer_audit = {
                "mean": _finalize_point_score(_aggregate_windows(sw, st, vl, reducer="mean")),
                "q50": _finalize_point_score(_aggregate_windows(sw, st, vl, reducer="quantile", quantile=0.50)),
                "q60": _finalize_point_score(_aggregate_windows(sw, st, vl, reducer="quantile", quantile=0.60)),
                "q75": _finalize_point_score(_aggregate_windows(sw, st, vl, reducer="quantile", quantile=0.75)),
                "q90": _finalize_point_score(_aggregate_windows(sw, st, vl, reducer="quantile", quantile=0.90)),
                "mean_q75": _finalize_point_score(_aggregate_windows_blend(sw, st, vl, reducer="mean_quantile", quantile=0.75, mix=0.50)),
            }
            out.update({
                "raw_evidence": _aggregate_windows_blend(np.concatenate(raw_w, axis=0), st, vl, reducer=reducer, quantile=q, mix=mix),
                "evidence": _aggregate_windows_blend(evw, st, vl, reducer=reducer, quantile=q, mix=mix),
                "rank_evidence": _aggregate_windows_blend(rank_evw, st, vl, reducer=reducer, quantile=q, mix=mix),
                "signed_evidence": _aggregate_windows(np.concatenate(signed_w, axis=0), st, vl, reducer="mean"),
                "evidence_weight": _aggregate_windows(ww, st, vl, reducer="mean"),
                "ame_routing_logits": _aggregate_windows(routing_logits_win, st, vl, reducer="mean"),
                "ame_prior_logits": _aggregate_windows(prior_logits_win, st, vl, reducer="mean"),
                "evidence_reliability": _aggregate_windows(relw, st, vl, reducer="mean"),
                "fusion_reliability": _aggregate_windows(
                    np.concatenate(fusion_reliability_w, axis=0), st, vl, reducer="mean"
                ) if fusion_reliability_w else _aggregate_windows(relw, st, vl, reducer="mean"),
                "unknown_prob": _aggregate_windows(np.concatenate(unknown_w, axis=0), st, vl, reducer="mean"),
                "known_score": _aggregate_windows(np.concatenate(known_w, axis=0), st, vl, reducer="mean"),
                "structural_score": _aggregate_windows(np.concatenate(structural_w, axis=0), st, vl, reducer="mean"),
                "operator_confidence": _aggregate_windows(np.concatenate(opconf_w, axis=0), st, vl, reducer="mean"),
                "operator_id_confidence": _aggregate_windows(np.concatenate(opidconf_w, axis=0), st, vl, reducer="mean"),
                "operator_posterior": _aggregate_windows(np.concatenate(posterior_w, axis=0), st, vl, reducer="mean"),
                "specialist_beta": _aggregate_windows(beta_win, st, vl, reducer="mean"),
                "upper_tail_evidence": _aggregate_windows_blend(np.clip(signed_win, 0.0, None), st, vl, reducer=reducer, quantile=q, mix=mix),
                "lower_tail_evidence": _aggregate_windows_blend(np.clip(-signed_win, 0.0, None), st, vl, reducer=reducer, quantile=q, mix=mix),
                "fusion_audit": fusion_audit,
                "reducer_audit": reducer_audit,
            })

            if point_first_evidence is not None:
                # ``evidence`` is the production point-calibrated evidence in this
                # mode. Keep raw_evidence unchanged for raw-vs-calibrated audits.
                out["evidence"] = point_first_evidence
                out["rank_evidence"] = point_first_evidence
                out["upper_tail_evidence"] = point_first_upper
                out["lower_tail_evidence"] = point_first_lower
                out["signed_evidence"] = point_first_signed
                out["point_first_evidence"] = point_first_evidence
                out["point_first_static_robust"] = point_first_static_score

        self.pool.release(spec, group)
        return out

    @torch.no_grad()
    def _selection_synthetic_scores(self, spec: EntitySpec):
        """Normal and hard-synthetic SELECTION scores after the production point aggregator."""
        loader = self.pool.get(spec, "selection")
        self.model.eval()
        clean_w, syn_w, mask_w, starts, valids = [], [], [], [], []
        max_batches = max(1, int(self.cfg.get("selection_synthetic_batches", 8)))
        for ib, batch in enumerate(loader):
            if ib >= max_batches:
                break
            x = _model_input(batch, self.device)
            clean = self.model(x, spec.dataset_id, spec.key, use_calibration=True)
            syn_spec = self.model.generate_synthetic(clean, spec.dataset_id, spec.key, mode="selection_hard")
            syn = self.model(syn_spec["x"], spec.dataset_id, spec.key, use_calibration=True)
            clean_w.append(clean["anomaly_score"].detach().cpu().numpy())
            syn_w.append(syn["anomaly_score"].detach().cpu().numpy())
            mask_w.append((syn_spec["time_mask"].detach().cpu().numpy() > 0.5))
            starts.append(torch.as_tensor(batch["window_start"]).cpu().numpy())
            valids.append(torch.as_tensor(batch["valid_length"]).cpu().numpy())
        self.pool.release(spec, "selection")

        if not clean_w:
            return np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.float64)
        cw = np.concatenate(clean_w, axis=0)
        aw = np.concatenate(syn_w, axis=0)
        mw = np.concatenate(mask_w, axis=0)
        st = np.concatenate(starts, axis=0)
        vl = np.concatenate(valids, axis=0)
        q = float(self.cfg.get("point_aggregation_quantile", 0.75))
        reducer = str(self.cfg.get("point_aggregation_reducer", "quantile")).lower()
        mix = float(self.cfg.get("point_aggregation_mix", 0.50))
        normal = _aggregate_windows_blend(cw, st, vl, reducer=reducer, quantile=q, mix=mix)
        synthetic = _aggregate_masked_windows(aw, mw, st, vl, quantile=q, reducer=reducer, mix=mix)
        return normal.astype(np.float64), synthetic.astype(np.float64)

    @torch.no_grad()
    def audit_selection_evidence_utility(self, spec: EntitySpec):
        """Label-free SELECTION diagnostic: which evidence separates synthetic from normal?"""
        loader = self.pool.get(spec, "selection")
        self.model.eval()
        clean_chunks, syn_chunks = [], []
        max_batches = max(1, int(self.cfg.get("audit_selection_utility_batches", 8)))
        for ib, batch in enumerate(loader):
            if ib >= max_batches:
                break
            x = _model_input(batch, self.device)
            clean = self.model(x, spec.dataset_id, spec.key, use_calibration=True)
            syn_spec = self.model.generate_synthetic(clean, spec.dataset_id, spec.key, mode="selection_hard")
            syn = self.model(syn_spec["x"], spec.dataset_id, spec.key, use_calibration=True)
            ce = clean["evidence"].detach().cpu().numpy().reshape(-1, 6)
            se = syn["evidence"].detach().cpu().numpy()
            mask = (syn_spec["time_mask"].detach().cpu().numpy() > 0.5)
            clean_chunks.append(ce)
            if np.any(mask):
                syn_chunks.append(se[mask])
        self.pool.release(spec, "selection")
        if not clean_chunks or not syn_chunks:
            return {}
        normal = np.concatenate(clean_chunks, axis=0)
        synthetic = np.concatenate(syn_chunks, axis=0)
        util = {}
        for i, name in enumerate(self.model.active_evidence_names()):
            q95n = float(np.quantile(normal[:, i], 0.95))
            q50s = float(np.quantile(synthetic[:, i], 0.50))
            util[name] = q50s - q95n
        self.selection_evidence_utility[spec.key] = util
        print("[SelectionEvidenceUtility] " + spec.key + " " + " ".join(f"{k}={v:.4f}" for k, v in util.items()))
        return util

    @torch.no_grad()
    def audit_all_selection_evidence_utility(self):
        for spec in self.specs:
            self.audit_selection_evidence_utility(spec)

    @torch.no_grad()
    def select_conformal_alpha(self, spec: EntitySpec):
        """Select alpha without real anomalies or test data.

        ``fixed`` is the strict V14 default.  F1 depends on anomaly prevalence,
        which cannot be identified from normal-only calibration data, and the
        previous equal-prior synthetic-F1 proxy was not predictive of real MSL
        utility.  ``synthetic_f1`` is retained only for controlled ablations.
        """
        grid = sorted({float(x) for x in self.cfg.get("conformal_alpha_grid", [0.02])})
        default = float(self.cfg.get("conformal_alpha_default", 0.02))
        mode = str(self.cfg.get("conformal_alpha_selection_mode", "fixed")).strip().lower()
        if mode not in {"fixed", "synthetic_f1"}:
            raise ValueError(f"unsupported conformal_alpha_selection_mode={mode!r}")
        if mode == "fixed":
            alpha = float(np.clip(default, 1e-4, 0.20))
            self.selected_alpha[spec.key] = alpha
            print(f"[AlphaSelect] {spec.key}: alpha={alpha:.4f} source=fixed_predeclared")
            return alpha

        min_points = int(self.cfg.get("selection_min_points", 64))
        normal, synthetic = self._selection_synthetic_scores(spec)
        if normal.size < min_points or synthetic.size < min_points:
            self.selected_alpha[spec.key] = default
            print(
                f"[AlphaSelect] {spec.key}: alpha={default:.4f} source=default "
                f"normal={normal.size} synthetic={synthetic.size}"
            )
            return default

        # Deterministic equal-class subsampling avoids an artificial synthetic
        # class prior affecting the proxy F1.
        n = min(normal.size, synthetic.size, 20000)
        rng = np.random.RandomState(self.seed + 1009 * (spec.dataset_id + 1) + sum(map(ord, spec.entity)))
        normal = normal[rng.choice(normal.size, n, replace=False)]
        synthetic = synthetic[rng.choice(synthetic.size, n, replace=False)]

        best = None
        details = []
        for alpha in grid:
            alpha = float(np.clip(alpha, 1e-4, 0.20))
            threshold = float(np.quantile(normal, 1.0 - alpha))
            fpr = float(np.mean(normal >= threshold))
            tpr = float(np.mean(synthetic >= threshold))
            # Equal-prior precision proxy; all labels here are known because the
            # positive examples were generated by the model itself.
            precision = tpr / max(tpr + fpr, 1e-12)
            f1_proxy = 2.0 * precision * tpr / max(precision + tpr, 1e-12)
            details.append({"alpha": alpha, "fpr": fpr, "tpr": tpr, "f1_proxy": f1_proxy})
            candidate = (f1_proxy, -fpr, -alpha, alpha)
            if best is None or candidate > best:
                best = candidate

        alpha = float(best[-1]) if best is not None else default
        self.selected_alpha[spec.key] = alpha
        chosen = next(x for x in details if abs(x["alpha"] - alpha) < 1e-12)
        print(
            f"[AlphaSelect] {spec.key}: alpha={alpha:.4f} "
            f"proxy_f1={chosen['f1_proxy']:.4f} TPRsyn={chosen['tpr']:.4f} FPRnormal={chosen['fpr']:.4f}"
        )
        return alpha

    @torch.no_grad()
    def select_all_conformal_alphas(self):
        for spec in self.specs:
            self.select_conformal_alpha(spec)

    @torch.no_grad()
    def fit_thresholds(self):
        from .metrics_scoring import fit_conformal_threshold

        for spec in self.specs:
            scores = self._entity_point_outputs(spec, "conformal", include_aux=False)["scores"]
            alpha = float(self.selected_alpha.get(spec.key, self.cfg.get("conformal_alpha_default", 0.02)))
            cal = fit_conformal_threshold(scores, alpha=alpha)
            cal["selection_alpha"] = alpha
            cal["decision_rule"] = "upper_conformal_pvalue"
            reducer = str(self.cfg.get("point_aggregation_reducer", "quantile"))
            q = float(self.cfg.get("point_aggregation_quantile", 0.75))
            mix = float(self.cfg.get("point_aggregation_mix", 0.50))
            cal["score_aggregation"] = f"{reducer}:q={q:.2f}:mix={mix:.2f}"
            self.thresholds[spec.key] = cal
            print(
                f"[Threshold] {spec.key}: {cal.get('threshold', float('nan')):.6f} "
                f"source={cal.get('source')} alpha={alpha:.4f} n={cal.get('n', 0)}"
            )

    def _threshold_is_strict(self, spec: EntitySpec) -> bool:
        cal = self.thresholds.get(spec.key, {})
        return str(cal.get("source", "")).startswith("normal_conformal")

    @torch.no_grad()
    def recalibrate_for_inference(self):
        """Re-fit V22 statistical state only; the neural checkpoint is unchanged."""
        if self.loaded_build_tag != RUNTIME_BUILD_TAG:
            raise RuntimeError("--recalibrate-only requires a same-build V22 checkpoint")
        print("[Recalibrate] no optimizer step will be executed")
        print("[Recalibrate] TRAIN -> final entity memory")
        self.fit_all_memories(fit_token_manifold=True)
        final_source = str(self.cfg.get("final_calibration_source", "score_fit")).strip().lower()
        if final_source not in {"train", "score_fit"}:
            raise ValueError(f"unsupported final_calibration_source={final_source!r}")
        print(f"[Recalibrate] {final_source.upper()} -> final six-evidence ECDF")
        self.fit_all_calibrators(group=final_source)
        print(f"[Recalibrate] alpha mode={self.cfg.get('conformal_alpha_selection_mode', 'fixed')} (no test labels)")
        self.select_all_conformal_alphas()
        print("[Recalibrate] CONFORMAL normal -> threshold")
        self.fit_thresholds()
        path = os.path.join(self.output_dir, "v22_balanced_recalibrated.pt")
        self.save(path, epoch=-1)
        print(f"[Recalibrate] saved {path}")
        return path

    @torch.no_grad()
    def _freeze_test_prediction(self, spec: EntitySpec):
        if not self._threshold_is_strict(spec):
            raise RuntimeError(
                f"{spec.key} has no strict conformal threshold. "
                "Run --recalibrate-only with the checkpoint before evaluation."
            )
        from .metrics_scoring import conformal_upper_pvalues

        outputs = self._entity_point_outputs(spec, "test_all", include_aux=True)
        scores = np.asarray(outputs["scores"], dtype=np.float32)
        calibration = self.thresholds[spec.key]
        threshold = float(calibration["threshold"])  # reference order statistic for diagnostics
        alpha = float(calibration.get("alpha", self.cfg.get("conformal_alpha_default", 0.02)))
        pvalues = conformal_upper_pvalues(scores, calibration).astype(np.float32)
        pred = (pvalues <= alpha).astype(np.uint8)
        outputs["conformal_pvalue"] = pvalues

        freeze_dir = os.path.join(self.output_dir, "frozen_predictions")
        os.makedirs(freeze_dir, exist_ok=True)
        safe_name = spec.key.replace(":", "__").replace("/", "_")
        path = os.path.join(freeze_dir, f"{safe_name}.npz")
        _evidence_names = np.asarray(self.model.active_evidence_names(), dtype="U32")
        np.savez_compressed(
            path,
            scores=scores,
            evidence_names=_evidence_names,
            predictions=pred,
            threshold=np.asarray(threshold, dtype=np.float32),
            conformal_alpha=np.asarray(alpha, dtype=np.float32),
            conformal_pvalue=np.asarray(pvalues, dtype=np.float32),
            raw_evidence=np.asarray(outputs.get("raw_evidence", []), dtype=np.float32),
            evidence=np.asarray(outputs.get("evidence", []), dtype=np.float32),
            rank_evidence=np.asarray(outputs.get("rank_evidence", []), dtype=np.float32),
            signed_evidence=np.asarray(outputs.get("signed_evidence", []), dtype=np.float32),
            evidence_weight=np.asarray(outputs.get("evidence_weight", []), dtype=np.float32),
            ame_routing_logits=np.asarray(outputs.get("ame_routing_logits", []), dtype=np.float32),
            ame_prior_logits=np.asarray(outputs.get("ame_prior_logits", []), dtype=np.float32),
            evidence_reliability=np.asarray(outputs.get("evidence_reliability", []), dtype=np.float32),
            fusion_reliability=np.asarray(outputs.get("fusion_reliability", outputs.get("evidence_reliability", [])), dtype=np.float32),
            unknown_prob=np.asarray(outputs.get("unknown_prob", []), dtype=np.float32),
            known_score=np.asarray(outputs.get("known_score", []), dtype=np.float32),
            structural_score=np.asarray(outputs.get("structural_score", []), dtype=np.float32),
            operator_confidence=np.asarray(outputs.get("operator_confidence", []), dtype=np.float32),
            operator_id_confidence=np.asarray(outputs.get("operator_id_confidence", []), dtype=np.float32),
            operator_posterior=np.asarray(outputs.get("operator_posterior", []), dtype=np.float32),
            specialist_beta=np.asarray(outputs.get("specialist_beta", []), dtype=np.float32),
            upper_tail_evidence=np.asarray(outputs.get("upper_tail_evidence", []), dtype=np.float32),
            lower_tail_evidence=np.asarray(outputs.get("lower_tail_evidence", []), dtype=np.float32),
            **{f"fusion__{k}": np.asarray(v, dtype=np.float32) for k, v in (outputs.get("fusion_audit") or {}).items()},
            **{f"reducer__{k}": np.asarray(v, dtype=np.float32) for k, v in (outputs.get("reducer_audit") or {}).items()},
        )
        # Make accidental in-process mutation obvious after the persistence
        # boundary.  Label access occurs only after this point.
        for value in outputs.values():
            if isinstance(value, np.ndarray):
                value.setflags(write=False)
            elif isinstance(value, dict):
                for nested in value.values():
                    if isinstance(nested, np.ndarray):
                        nested.setflags(write=False)
        pred.setflags(write=False)
        print(
            f"[PredictionFrozen] {spec.key}: points={len(scores)} "
            f"conformal_alpha={alpha:.4f} reference_threshold={threshold:.6f} -> {path}"
        )
        return outputs, pred, path
