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
    STRICT_PROTOCOL_VERSION,
    EntitySpec,
    EntityLoaderPool,
    resolve_entity_specs,
    _model_input,
    _aggregate_windows,
    _aggregate_windows_blend,
    _temporal_pyramid_score,
    _aggregate_masked_windows,
    _rankdata_average,
    _safe_spearman,
    _evidence_spearman_matrix_and_effective_rank,
)

class RuntimeEvaluatorMixin:
    @staticmethod
    def _slice_aux_to_labels(outputs: Dict[str, np.ndarray], n: int):
        sliced = {}
        for k, v in outputs.items():
            if isinstance(v, np.ndarray) and v.ndim >= 1:
                sliced[k] = v[:n]
            elif isinstance(v, dict):
                sliced[k] = {kk: (vv[:n] if isinstance(vv, np.ndarray) and vv.ndim >= 1 else vv) for kk, vv in v.items()}
            else:
                sliced[k] = v
        return sliced

    @torch.no_grad()
    def evaluate(self, only: Optional[List[str]] = None):
        evidence_names = tuple(self.model.active_evidence_names())
        from loaders.load import load_test_labels_after_inference
        from .metrics_scoring import (
            evaluate_scores,
            evidence_diagnostics,
            evidence_direction_diagnostics,
        )

        rows = []
        skipped = []
        wanted = set(only or [])
        # Older VP40 checkpoints do not contain this AUDIT-only metadata.
        # Recompute it strictly from SELECTION features before any test labels
        # are opened so direct --test-only audit of msl_11 is possible.
        if bool(self.cfg.get("audit_enabled", True)) and not self.selection_evidence_utility:
            if self.memory_ready and self.calibration_ready:
                print("[Audit] computing missing SELECTION evidence utility before test inference...")
                self.audit_all_selection_evidence_utility()

        for spec in self.specs:
            if wanted and spec.key not in wanted and spec.entity not in wanted:
                continue
            try:
                # -------- FEATURE-ONLY inference + persistent freeze --------
                outputs, pred, frozen_path = self._freeze_test_prediction(spec)
            except FileNotFoundError as exc:
                msg = str(exc)
                if "feature" not in msg.lower() or "missing" not in msg.lower():
                    raise
                reason = f"missing test feature files: {msg}"
                skipped.append({"dataset": spec.dataset, "entity": spec.entity, "reason": reason})
                self.pool.release(spec, "test_all")
                print(f"[SkipEval] {spec.key}: {reason}")
                continue
            except RuntimeError as exc:
                if "empty loader" not in str(exc).lower():
                    raise
                reason = f"no usable test samples: {exc}"
                skipped.append({"dataset": spec.dataset, "entity": spec.entity, "reason": reason})
                self.pool.release(spec, "test_all")
                print(f"[SkipEval] {spec.key}: {reason}")
                continue

            # ================================================================
            # LABEL ACCESS BOUNDARY.  Nothing below may alter scores/thresholds.
            # ================================================================
            label_map = load_test_labels_after_inference(
                dataset=spec.dataset,
                entities=[spec.entity],
                downsampling=1,
                root_dir=self.dataset_root,
            )
            labels = np.asarray(label_map[spec.entity], dtype=np.int64).reshape(-1)
            if labels.size != outputs["scores"].size:
                raise RuntimeError(
                    f"{spec.key}: strict score/label length mismatch: "
                    f"scores={outputs['scores'].size} labels={labels.size}"
                )
            n = int(labels.size)
            if n <= 0:
                raise RuntimeError(f"{spec.key}: empty aligned score/label sequence")
            outputs = self._slice_aux_to_labels(outputs, n)
            scores = outputs["scores"]
            threshold = float(self.thresholds[spec.key]["threshold"])
            print(
                f"[GT AFTER FREEZE] dataset={spec.dataset} entity={spec.entity} "
                f"points={n} anomaly_points={int(labels.sum())} ratio={float(labels.mean()):.6f}"
            )

            metrics = evaluate_scores(
                scores, labels, threshold, window_size=int(self.cfg["window_size"]), predictions=pred[:n]
            )
            cal_diag = evidence_diagnostics(outputs.get("evidence"), labels, names=evidence_names, window_size=int(self.cfg["window_size"]))
            raw_diag = evidence_diagnostics(outputs.get("raw_evidence"), labels, names=evidence_names, window_size=int(self.cfg["window_size"]), compute_vus=False)
            dir_diag = evidence_direction_diagnostics(outputs.get("signed_evidence"), labels, names=evidence_names)
            upper_tail_diag = evidence_diagnostics(outputs.get("upper_tail_evidence"), labels, names=evidence_names, window_size=int(self.cfg["window_size"]))
            lower_tail_diag = evidence_diagnostics(outputs.get("lower_tail_evidence"), labels, names=evidence_names, window_size=int(self.cfg["window_size"]))
            fusion_audit = {}
            for name, s_audit in (outputs.get("fusion_audit") or {}).items():
                fusion_audit[name] = evaluate_scores(s_audit, labels, 0.5, window_size=int(self.cfg["window_size"]))
            reducer_audit = {}
            for name, s_audit in (outputs.get("reducer_audit") or {}).items():
                reducer_audit[name] = evaluate_scores(s_audit, labels, 0.5, window_size=int(self.cfg["window_size"]))

            evidence_points = np.asarray(outputs.get("evidence", []), dtype=np.float64)
            weights = np.asarray(outputs.get("evidence_weight", []), dtype=np.float64)
            weight_mean = {
                name: float(weights[:, i].mean())
                for i, name in enumerate(evidence_names)
                if weights.ndim == 2 and i < weights.shape[1]
            }
            routing_logits = np.asarray(outputs.get("ame_routing_logits", []), dtype=np.float64)
            prior_logits = np.asarray(outputs.get("ame_prior_logits", []), dtype=np.float64)

            def _argmax_usage(arr):
                if arr.ndim != 2 or arr.shape[1] != len(evidence_names) or arr.shape[0] == 0:
                    return {name: float("nan") for name in evidence_names}
                idx = np.argmax(arr, axis=-1)
                return {name: float(np.mean(idx == i)) for i, name in enumerate(evidence_names)}

            ame_argmax_usage = _argmax_usage(weights)
            evidence_argmax_usage = _argmax_usage(evidence_points)
            prior_argmax_usage = _argmax_usage(prior_logits)
            if weights.ndim == 2 and evidence_points.ndim == 2 and weights.shape == evidence_points.shape and weights.shape[0]:
                route_idx = np.argmax(weights, axis=-1)
                evidence_idx = np.argmax(evidence_points, axis=-1)
                evidence_alignment_rate = float(np.mean(route_idx == evidence_idx))
                weight_entropy = -np.sum(weights * np.log(np.clip(weights, 1e-12, None)), axis=-1)
                weight_entropy_norm = float(np.mean(weight_entropy / np.log(float(len(evidence_names)))))
            else:
                route_idx = np.zeros((0,), dtype=np.int64)
                evidence_alignment_rate = float("nan")
                weight_entropy_norm = float("nan")

            if prior_logits.ndim == 2 and prior_logits.shape == weights.shape and prior_logits.shape[0]:
                prior_idx = np.argmax(prior_logits, axis=-1)
                prior_override_rate = float(np.mean(route_idx != prior_idx))
                prior_range = np.max(prior_logits, axis=-1) - np.min(prior_logits, axis=-1)
                prior_range_mean = float(np.mean(prior_range))
                prior_range_max = float(np.max(prior_range))
            else:
                prior_override_rate = float("nan")
                prior_range_mean = float("nan")
                prior_range_max = float("nan")

            if route_idx.size == n:
                ame_argmax_usage_normal = {
                    name: float(np.mean(route_idx[labels == 0] == i)) if np.any(labels == 0) else float("nan")
                    for i, name in enumerate(evidence_names)
                }
                ame_argmax_usage_anomaly = {
                    name: float(np.mean(route_idx[labels == 1] == i)) if np.any(labels == 1) else float("nan")
                    for i, name in enumerate(evidence_names)
                }
            else:
                ame_argmax_usage_normal = {name: float("nan") for name in evidence_names}
                ame_argmax_usage_anomaly = {name: float("nan") for name in evidence_names}
            weight_evidence_spearman = {
                name: _safe_spearman(evidence_points[:, i], weights[:, i])
                for i, name in enumerate(evidence_names)
                if evidence_points.ndim == 2 and weights.ndim == 2
                and i < evidence_points.shape[1] and i < weights.shape[1]
            }
            evidence_corr_matrix, evidence_effective_rank = (
                _evidence_spearman_matrix_and_effective_rank(evidence_points)
            )
            reliability = np.asarray(outputs.get("evidence_reliability", []), dtype=np.float64)
            reliability_mean = {
                name: float(reliability[:, i].mean())
                for i, name in enumerate(evidence_names)
                if reliability.ndim == 2 and i < reliability.shape[1]
            }
            specialist_beta = np.asarray(outputs.get("specialist_beta", []), dtype=np.float64).reshape(-1)
            alod_structural = np.asarray(outputs.get("structural_score", []), dtype=np.float64).reshape(-1)
            alod_known = np.asarray(outputs.get("known_score", []), dtype=np.float64).reshape(-1)
            alod_conf = np.asarray(outputs.get("operator_confidence", []), dtype=np.float64).reshape(-1)
            alod_id_conf = np.asarray(outputs.get("operator_id_confidence", []), dtype=np.float64).reshape(-1)
            posterior = np.asarray(outputs.get("operator_posterior", []), dtype=np.float64)
            operator_posterior_mean = (
                posterior.mean(axis=0).tolist() if posterior.ndim == 2 and posterior.size else []
            )
            unknown = np.asarray(outputs.get("unknown_prob", []), dtype=np.float64).reshape(-1)
            unknown_diag = {
                "normal_mean": float(unknown[labels == 0].mean()) if unknown.size == n and np.any(labels == 0) else np.nan,
                "anomaly_mean": float(unknown[labels == 1].mean()) if unknown.size == n and np.any(labels == 1) else np.nan,
            }
            best_evidence_roc = max(
                [float(v.get("roc_auc", np.nan)) for v in cal_diag.values() if np.isfinite(v.get("roc_auc", np.nan))]
                or [np.nan]
            )
            fusion_gap = (
                float(metrics.get("roc_auc", np.nan) - best_evidence_roc)
                if np.isfinite(best_evidence_roc) else np.nan
            )
            best_evidence_vus_pr = max(
                [float(v.get("vus_pr", np.nan)) for v in cal_diag.values() if np.isfinite(v.get("vus_pr", np.nan))]
                or [np.nan]
            )
            fusion_vus_pr_gap = (
                float(metrics.get("vus_pr", np.nan) - best_evidence_vus_pr)
                if np.isfinite(best_evidence_vus_pr) else np.nan
            )

            row = {
                "dataset": spec.dataset,
                "entity": spec.entity,
                **metrics,
                "frozen_prediction": frozen_path,
                "threshold_source": self.thresholds[spec.key].get("source"),
                "conformal_alpha": self.thresholds[spec.key].get("alpha"),
                "evidence": cal_diag,
                "raw_evidence": raw_diag,
                "signed_direction": dir_diag,
                "upper_tail_evidence": upper_tail_diag,
                "lower_tail_evidence": lower_tail_diag,
                "fusion_audit": fusion_audit,
                "reducer_audit": reducer_audit,
                "selection_evidence_utility": self.selection_evidence_utility.get(spec.key, {}),
                "ame_weight_mean": weight_mean,
                "ame_reliability_mean": reliability_mean,
                "weight_evidence_spearman": weight_evidence_spearman,
                "evidence_spearman_matrix": evidence_corr_matrix.tolist(),
                "evidence_effective_rank": evidence_effective_rank,
                "ame_specialist_beta_mean": float(specialist_beta.mean()) if specialist_beta.size else np.nan,
                "alod_structural_mean": float(alod_structural.mean()) if alod_structural.size else np.nan,
                "alod_known_mean": float(alod_known.mean()) if alod_known.size else np.nan,
                "alod_operator_confidence_mean": float(alod_conf.mean()) if alod_conf.size else np.nan,
                "alod_operator_id_confidence_mean": float(alod_id_conf.mean()) if alod_id_conf.size else np.nan,
                "operator_posterior_mean": operator_posterior_mean,
                "ame_argmax_usage": ame_argmax_usage,
                "ame_argmax_usage_normal": ame_argmax_usage_normal,
                "ame_argmax_usage_anomaly": ame_argmax_usage_anomaly,
                "evidence_argmax_usage": evidence_argmax_usage,
                "prior_argmax_usage": prior_argmax_usage,
                "prior_override_rate": prior_override_rate,
                "evidence_alignment_rate": evidence_alignment_rate,
                "prior_range_mean": prior_range_mean,
                "prior_range_max": prior_range_max,
                "weight_entropy_normalized": weight_entropy_norm,
                "unknown": unknown_diag,
                "best_evidence_roc": best_evidence_roc,
                "fusion_roc_gap": fusion_gap,
                "best_evidence_vus_pr": best_evidence_vus_pr,
                "fusion_vus_pr_gap": fusion_vus_pr_gap,
            }
            rows.append(row)
            print(
                f"[Eval] {spec.key} F1={metrics.get('f1', float('nan')):.4f} "
                f"P={metrics.get('precision', float('nan')):.4f} R={metrics.get('recall', float('nan')):.4f} "
                f"ROC={metrics.get('roc_auc', float('nan')):.4f} PR={metrics.get('pr_auc', float('nan')):.4f} "
                f"VUS_PR={metrics.get('vus_pr', float('nan')):.4f} "
                f"bestE_ROC={best_evidence_roc:.4f} fusion_gap={fusion_gap:.4f} "
                f"bestE_VUSPR={best_evidence_vus_pr:.4f} fusionVUS_gap={fusion_vus_pr_gap:.4f}"
            )
            if cal_diag:
                print(
                    "[EvidenceVUSPR] " + spec.key + " " + " ".join(
                        f"{name}={float(cal_diag.get(name, {}).get('vus_pr', float('nan'))):.4f}"
                        for name in evidence_names
                    )
                )
            if fusion_audit:
                print("[FusionAudit] " + spec.key + " " + " ".join(f"{k}={float(v.get('vus_pr', float('nan'))):.4f}" for k, v in fusion_audit.items()))
            if reducer_audit:
                print("[ReducerAudit] " + spec.key + " " + " ".join(f"{k}={float(v.get('vus_pr', float('nan'))):.4f}" for k, v in reducer_audit.items()))
            if upper_tail_diag and lower_tail_diag:
                print("[TailAudit] " + spec.key + " " + " ".join(
                    f"{name}:up={float(upper_tail_diag.get(name, {}).get('vus_pr', float('nan'))):.4f},lo={float(lower_tail_diag.get(name, {}).get('vus_pr', float('nan'))):.4f}"
                    for name in evidence_names
                ))
            if weight_mean:
                print("[AMEWeight] " + spec.key + " " + " ".join(f"{k}={v:.3f}" for k, v in weight_mean.items()))
            if weight_evidence_spearman:
                print(
                    "[WeightEvidenceCorr] " + spec.key + " "
                    + " ".join(f"{k}={v:.3f}" for k, v in weight_evidence_spearman.items())
                    + f" effective_rank={evidence_effective_rank:.3f}"
                )
            if ame_argmax_usage:
                print(
                    "[AMERouteAudit] " + spec.key + " "
                    + " ".join(f"{k}={float(ame_argmax_usage.get(k, float('nan'))):.3f}" for k in evidence_names)
                    + f" prior_range_mean={prior_range_mean:.3f} prior_range_max={prior_range_max:.3f}"
                    + f" prior_override={prior_override_rate:.3f} evidence_align={evidence_alignment_rate:.3f}"
                    + f" weight_entropy={weight_entropy_norm:.3f}"
                )
            if reliability_mean:
                print("[AMEReliability] " + spec.key + " " + " ".join(f"{k}={v:.3f}" for k, v in reliability_mean.items()))
            if alod_structural.size:
                print(
                    f"[ALOD] {spec.key} structural={alod_structural.mean():.3f} "
                    f"known={alod_known.mean():.3f} op_conf={alod_conf.mean():.3f} "
                    f"specialist_beta={(specialist_beta.mean() if specialist_beta.size else float('nan')):.3f}"
                )

        if rows:
            numeric = ["precision", "recall", "f1", "roc_auc", "pr_auc", "vus_roc", "vus_pr", "best_f1"]
            avg = {}
            for k in numeric:
                vals = np.asarray([r.get(k, np.nan) for r in rows], dtype=np.float64)
                finite = vals[np.isfinite(vals)]
                avg[k] = float(finite.mean()) if finite.size else float("nan")

            fusion_names = sorted({name for r in rows for name in r.get("fusion_audit", {})})
            reducer_names = sorted({name for r in rows for name in r.get("reducer_audit", {})})
            fusion_macro = {}
            for name in fusion_names:
                vals = np.asarray([r.get("fusion_audit", {}).get(name, {}).get("vus_pr", np.nan) for r in rows], dtype=np.float64)
                finite = vals[np.isfinite(vals)]
                fusion_macro[name] = float(finite.mean()) if finite.size else float("nan")
            reducer_macro = {}
            for name in reducer_names:
                vals = np.asarray([r.get("reducer_audit", {}).get(name, {}).get("vus_pr", np.nan) for r in rows], dtype=np.float64)
                finite = vals[np.isfinite(vals)]
                reducer_macro[name] = float(finite.mean()) if finite.size else float("nan")

            # Evaluation-only correlation: does label-free SELECTION synthetic
            # utility predict which evidence is useful on real anomalies?
            util_vals, real_vals = [], []
            for r in rows:
                util = r.get("selection_evidence_utility", {})
                ev = r.get("evidence", {})
                for name in evidence_names:
                    u = util.get(name, np.nan)
                    v = ev.get(name, {}).get("vus_pr", np.nan)
                    if np.isfinite(u) and np.isfinite(v):
                        util_vals.append(float(u)); real_vals.append(float(v))
            utility_spearman = _safe_spearman(util_vals, real_vals)

            # Cross-entity routing diagnostics. These use labels only after the
            # frozen prediction stage and never feed back into model selection.
            weight_vs_real, reliability_vs_real, self_corr_macro = {}, {}, {}
            for name in evidence_names:
                wv, rv, evv, sc = [], [], [], []
                for r in rows:
                    vus = r.get("evidence", {}).get(name, {}).get("vus_pr", np.nan)
                    w = r.get("ame_weight_mean", {}).get(name, np.nan)
                    rel = r.get("ame_reliability_mean", {}).get(name, np.nan)
                    corr = r.get("weight_evidence_spearman", {}).get(name, np.nan)
                    if np.isfinite(w) and np.isfinite(vus):
                        wv.append(float(w)); evv.append(float(vus))
                    if np.isfinite(rel) and np.isfinite(vus):
                        rv.append(float(rel))
                    if np.isfinite(corr):
                        sc.append(float(corr))
                weight_vs_real[name] = _safe_spearman(wv, evv)
                # evv and rv may differ in count only if fields are missing;
                # rebuild the aligned reliability vectors explicitly.
                rel_x, rel_y = [], []
                for r in rows:
                    vus = r.get("evidence", {}).get(name, {}).get("vus_pr", np.nan)
                    rel = r.get("ame_reliability_mean", {}).get(name, np.nan)
                    if np.isfinite(rel) and np.isfinite(vus):
                        rel_x.append(float(rel)); rel_y.append(float(vus))
                reliability_vs_real[name] = _safe_spearman(rel_x, rel_y)
                self_corr_macro[name] = float(np.mean(sc)) if sc else float("nan")

            op_conf = [r.get("alod_operator_confidence_mean", np.nan) for r in rows]
            op_vus = [r.get("evidence", {}).get("operator", {}).get("vus_pr", np.nan) for r in rows]
            operator_conf_vs_real = _safe_spearman(op_conf, op_vus)
            eranks = np.asarray([r.get("evidence_effective_rank", np.nan) for r in rows], dtype=np.float64)
            eranks = eranks[np.isfinite(eranks)]
            evidence_effective_rank_mean = float(eranks.mean()) if eranks.size else float("nan")

            best_e = np.asarray([r.get("best_evidence_vus_pr", np.nan) for r in rows], dtype=np.float64)
            best_e = best_e[np.isfinite(best_e)]
            best_evidence_macro = float(best_e.mean()) if best_e.size else float("nan")
            fusion_retention = (
                float(avg.get("vus_pr", np.nan) / best_evidence_macro)
                if np.isfinite(best_evidence_macro) and best_evidence_macro > 1e-12 else float("nan")
            )

            upper_best, directional_best = [], []
            for r in rows:
                ups = [r.get("upper_tail_evidence", {}).get(n, {}).get("vus_pr", np.nan) for n in evidence_names]
                los = [r.get("lower_tail_evidence", {}).get(n, {}).get("vus_pr", np.nan) for n in evidence_names]
                uf = [float(v) for v in ups if np.isfinite(v)]
                df = [float(v) for v in ups + los if np.isfinite(v)]
                if uf:
                    upper_best.append(max(uf))
                if df:
                    directional_best.append(max(df))
            upper_best_macro = float(np.mean(upper_best)) if upper_best else float("nan")
            directional_best_macro = float(np.mean(directional_best)) if directional_best else float("nan")

            # Macro route-collapse diagnostics. Entity-macro averaging prevents
            # long telemetry channels from hiding collapse on short entities.
            ame_argmax_usage_macro = {}
            prior_argmax_usage_macro = {}
            evidence_argmax_usage_macro = {}
            for name in evidence_names:
                vals = np.asarray([r.get("ame_argmax_usage", {}).get(name, np.nan) for r in rows], dtype=np.float64)
                vals = vals[np.isfinite(vals)]
                ame_argmax_usage_macro[name] = float(vals.mean()) if vals.size else float("nan")
                vals = np.asarray([r.get("prior_argmax_usage", {}).get(name, np.nan) for r in rows], dtype=np.float64)
                vals = vals[np.isfinite(vals)]
                prior_argmax_usage_macro[name] = float(vals.mean()) if vals.size else float("nan")
                vals = np.asarray([r.get("evidence_argmax_usage", {}).get(name, np.nan) for r in rows], dtype=np.float64)
                vals = vals[np.isfinite(vals)]
                evidence_argmax_usage_macro[name] = float(vals.mean()) if vals.size else float("nan")

            def _macro_scalar(field):
                vals = np.asarray([r.get(field, np.nan) for r in rows], dtype=np.float64)
                vals = vals[np.isfinite(vals)]
                return float(vals.mean()) if vals.size else float("nan")

            prior_override_macro = _macro_scalar("prior_override_rate")
            evidence_alignment_macro = _macro_scalar("evidence_alignment_rate")
            prior_range_mean_macro = _macro_scalar("prior_range_mean")
            prior_range_max_global = max(
                [float(r.get("prior_range_max")) for r in rows if np.isfinite(r.get("prior_range_max", np.nan))]
                or [float("nan")]
            )
            weight_entropy_macro = _macro_scalar("weight_entropy_normalized")
            _shadow_macro = {}

            print("[AuditMacroFusion] " + " ".join(f"{k}={v:.4f}" for k, v in fusion_macro.items()))
            print("[AuditMacroReducer] " + " ".join(f"{k}={v:.4f}" for k, v in reducer_macro.items()))
            print(f"[AuditSelectionUtility] spearman_real_vuspr={utility_spearman:.4f} n={len(util_vals)}")
            print(
                "[AuditSelfWeightCorr] "
                + " ".join(f"{k}={v:.4f}" for k, v in self_corr_macro.items())
                + f" effective_rank={evidence_effective_rank_mean:.4f}"
            )
            print(
                "[AuditAMERouteUsage] "
                + " ".join(f"{k}={v:.4f}" for k, v in ame_argmax_usage_macro.items())
                + f" prior_range_mean={prior_range_mean_macro:.4f} prior_range_max={prior_range_max_global:.4f}"
                + f" prior_override={prior_override_macro:.4f} evidence_align={evidence_alignment_macro:.4f}"
                + f" weight_entropy={weight_entropy_macro:.4f}"
            )
            print("[AuditWeightVsReal] " + " ".join(f"{k}={v:.4f}" for k, v in weight_vs_real.items()))
            print("[AuditReliabilityVsReal] " + " ".join(f"{k}={v:.4f}" for k, v in reliability_vs_real.items()))
            print(
                f"[AuditSingleEvidenceOracle] bestE={best_evidence_macro:.4f} retention={fusion_retention:.4f} "
                f"upperBest={upper_best_macro:.4f} directionalOracle={directional_best_macro:.4f} "
                f"opConfVsOperator={operator_conf_vs_real:.4f}"
            )
        else:
            avg = {}; fusion_macro = {}; reducer_macro = {}; utility_spearman = float("nan")
            weight_vs_real = {}; reliability_vs_real = {}; self_corr_macro = {}
            operator_conf_vs_real = float("nan"); evidence_effective_rank_mean = float("nan")
            best_evidence_macro = float("nan"); fusion_retention = float("nan")
            upper_best_macro = float("nan"); directional_best_macro = float("nan")
            ame_argmax_usage_macro = {}; prior_argmax_usage_macro = {}; evidence_argmax_usage_macro = {}
            prior_override_macro = float("nan"); evidence_alignment_macro = float("nan")
            prior_range_mean_macro = float("nan"); prior_range_max_global = float("nan")
            weight_entropy_macro = float("nan"); _shadow_macro = {}
        result = {
            "protocol": STRICT_PROTOCOL_VERSION,
            "quality_policy": {
                "policy": self.quality_failure_policy,
                "abort_on_quality_failure": False,
                "events": list(self.quality_events),
            },
            "build_tag": RUNTIME_BUILD_TAG,
            "evidence_bank": [
                *list(self.model.active_evidence_names()),
            ],
            "ame_production_enabled": bool(self.cfg.get("ame_production_enabled", False)),
            "router_mode": str(self.model.ame.router_mode),
            "entities": rows,
            "skipped": skipped,
            "average": avg,
            "audit": {
                "fusion_macro_vus_pr": fusion_macro,
                "reducer_macro_vus_pr": reducer_macro,
                "selection_utility_vs_real_vuspr_spearman": utility_spearman,
                "weight_vs_real_vuspr_spearman": weight_vs_real,
                "reliability_vs_real_vuspr_spearman": reliability_vs_real,
                "self_weight_evidence_spearman_mean": self_corr_macro,
                "operator_confidence_vs_operator_vuspr_spearman": operator_conf_vs_real,
                "evidence_effective_rank_mean": evidence_effective_rank_mean,
                "single_evidence_oracle_macro_vus_pr": best_evidence_macro,
                                "fusion_retention": fusion_retention,
                "upper_best_macro_vus_pr": upper_best_macro,
                "directional_oracle_macro_vus_pr": directional_best_macro,
                "ame_argmax_usage_macro": ame_argmax_usage_macro,
                "prior_argmax_usage_macro": prior_argmax_usage_macro,
                "evidence_argmax_usage_macro": evidence_argmax_usage_macro,
                "prior_override_rate_macro": prior_override_macro,
                "evidence_alignment_rate_macro": evidence_alignment_macro,
                "prior_range_mean_macro": prior_range_mean_macro,
                "prior_range_max_global": prior_range_max_global,
                "weight_entropy_normalized_macro": weight_entropy_macro,
            },
        }
        eval_path = os.path.join(self.output_dir, "evaluation_v22_balanced.json")
        with open(eval_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        qpath = self._write_quality_report()
        print(f"[QualityReport] path={qpath} events={len(self.quality_events)}")
        return result
