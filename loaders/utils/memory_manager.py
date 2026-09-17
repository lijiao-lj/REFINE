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

class RuntimeMemoryManagerMixin:
    @torch.no_grad()
    def fit_entity_memory(
        self,
        spec: EntitySpec,
        max_embeddings: int = 8192,
        max_feature_points: int = 250000,
        max_token_points: int = 100000,
        fit_token_manifold: bool = True,
    ):
        """Fit all entity normal memories from strict TRAIN only.

        Memory fitting is deliberately deterministic: the train window loader is
        temporarily made non-shuffling, topology memories use exact streaming
        means, and feature robust statistics are fitted from unique raw TRAIN
        points rather than duplicated overlapping windows.
        """
        loader = self.pool.get(spec, "train")
        self.model.eval()
        old_shuffle = bool(getattr(loader, "shuffle", False))
        if hasattr(loader, "shuffle"):
            loader.shuffle = False
        try:
            emb = []
            ne = 0
            n_features = None

            # Pass 1: global operating-regime prototypes.
            for batch in loader:
                x = _model_input(batch, self.device)
                n_features = x.size(-1)
                self.model.ensure_entity(spec.key, n_features, spec.dataset_id)
                base = self.model.backbone(x)
                g = base["global"].detach().cpu()
                if ne < max_embeddings:
                    take = g[: max_embeddings - ne]
                    emb.append(take)
                    ne += take.size(0)
                if ne >= max_embeddings:
                    break

            if not emb or n_features is None:
                raise RuntimeError(f"cannot fit entity memory: {spec.key}")
            state = self.model.ensure_entity(spec.key, n_features, spec.dataset_id)
            state.prototype.fit_auto(torch.cat(emb, dim=0), seed=42 + spec.dataset_id)

            # Robust channel scale must reflect unique TRAIN time points, not
            # repeated overlap windows.  The strict loader already transformed
            # only with TRAIN-prefix statistics, so this remains leakage-free.
            raw_points = None
            dataset_obj = getattr(loader, "dataset", None)
            entities = getattr(dataset_obj, "entities", None)
            if entities and len(entities) == 1:
                y = np.asarray(entities[0].Y, dtype=np.float32)  # [C,T]
                if y.ndim == 2 and y.shape[0] == int(n_features):
                    raw_points = torch.as_tensor(y.T[:max_feature_points], dtype=torch.float32)
            if raw_points is None or raw_points.numel() == 0:
                # Fallback for noncanonical Dataset implementations.
                points = []
                npt = 0
                for batch in loader:
                    x = _model_input(batch, self.device).detach().cpu()
                    flat = x.reshape(-1, x.size(-1))
                    take = flat[: max_feature_points - npt]
                    points.append(take)
                    npt += take.size(0)
                    if npt >= max_feature_points:
                        break
                raw_points = torch.cat(points, dim=0) if points else None
            if raw_points is not None and raw_points.numel():
                state.fit_feature_stats(raw_points)

            state.temporal_topology.reset()
            state.channel_topology.reset()
            state.token_manifold.reset()

            # Pass 2: exact-mean topology memories + token manifold conditioned
            # on the already-fitted global normal regime.
            token_chunks, regime_chunks = [], []
            association_chunks = []
            pairwise_chunks = []; pairwise_n = 0
            pairwise_cap = max(16, int(self.cfg.get("scrd_fit_max_windows", 256)))
            ntok = 0
            for batch in loader:
                x = _model_input(batch, self.device)
                base = self.model.backbone(x)
                _, idx = state.prototype.query(base["global"])
                state.temporal_topology.update(base["temporal_signature"], idx)
                state.channel_topology.update(base["channel_signature"], idx)
                pair_features = base.get("channel_pair_features")
                pair_summary = state.association_memory.summarize(pair_features)
                if pair_summary is not None:
                    association_chunks.append(pair_summary.detach().cpu())
                if pair_features is not None and pairwise_n < pairwise_cap:
                    take = pair_features.detach().cpu()[: max(0, pairwise_cap-pairwise_n)]
                    if take.numel(): pairwise_chunks.append(take); pairwise_n += take.size(0)
                if fit_token_manifold and ntok < max_token_points:
                    tok = base["latent_tokens"].detach().cpu().reshape(-1, base["latent_tokens"].size(-1))
                    ridx = idx.detach().cpu().unsqueeze(1).expand(-1, base["latent_tokens"].size(1)).reshape(-1)
                    take_n = min(max_token_points - ntok, tok.size(0))
                    token_chunks.append(tok[:take_n])
                    regime_chunks.append(ridx[:take_n])
                    ntok += take_n

            if fit_token_manifold and token_chunks:
                state.token_manifold.fit(
                    torch.cat(token_chunks, dim=0),
                    torch.cat(regime_chunks, dim=0),
                    active_k=int(state.prototype.active_k.item()),
                )
            if association_chunks:
                state.association_memory.fit(torch.cat(association_chunks, dim=0))
            if pairwise_chunks and bool(self.cfg.get("scrd_enabled", False)):
                state.association_memory.fit_pairwise(torch.cat(pairwise_chunks, dim=0))

            token_r = (
                float(state.token_manifold.radius[: int(state.prototype.active_k.item())].mean().item())
                if bool(state.token_manifold.fitted.item()) else float("nan")
            )
            k_active = int(state.prototype.active_k.item())
            density_mean = float(state.prototype.density_reliability[:k_active].mean().item())
            density_min = float(state.prototype.density_reliability[:k_active].min().item())
            topo_n = int(state.temporal_topology.counts[:k_active].sum().item())
            print(
                f"[EntityMemory] {spec.key}: C={n_features} "
                f"K={k_active} token_radius_mean={token_r:.4f} "
                f"density_mean={density_mean:.3f} density_min={density_min:.3f} "
                f"topology_windows={topo_n} assoc_fitted={int(state.association_memory.fitted.item())}"
            )
        finally:
            if hasattr(loader, "shuffle"):
                loader.shuffle = old_shuffle
            self.pool.release(spec, "train")

    @torch.no_grad()
    def _apply_dataset_memory_shrinkage(self):
        """Stabilize small entities with leave-one-entity-out TRAIN-only priors.

        The shared dataset prior excludes the entity being shrunk.  This avoids
        self-reinforcement and makes the hierarchy meaningful for the small MSL
        entities while leaving single-entity datasets unchanged.
        """
        tau = float(self.cfg.get("memory_shrinkage_tau", 64.0))
        max_w = float(self.cfg.get("memory_shrinkage_max_weight", 0.45))
        if tau <= 0.0 or max_w <= 0.0:
            return
        groups: Dict[int, List[EntitySpec]] = {}
        for spec in self.specs:
            groups.setdefault(int(spec.dataset_id), []).append(spec)

        for _dataset_id, specs in groups.items():
            if len(specs) <= 1:
                continue
            proto_sum = token_sum = temporal_sum = None
            proto_weight = token_weight = temporal_weight = 0.0
            proto_radius_sum = token_radius_sum = density_sum = density_weight = 0.0
            channel_sums: Dict[int, torch.Tensor] = {}
            channel_weights: Dict[int, float] = {}
            contrib: Dict[str, Dict[str, object]] = {}

            for spec in specs:
                state = self.model.memory.get(spec.key)
                k = max(1, int(state.prototype.active_k.item()))
                pc = state.prototype.counts[:k].float().clamp_min(1.0)
                p = state.prototype.prototypes[:k]
                p_sum = (p * pc.unsqueeze(-1)).sum(dim=0)
                p_w = float(pc.sum().item())
                p_r = float((state.prototype.radius[:k] * pc.to(state.prototype.radius)).sum().item())
                p_d = float((state.prototype.density_reliability[:k] * pc.to(state.prototype.density_reliability)).sum().item())
                if proto_sum is None:
                    proto_sum = torch.zeros_like(p_sum)
                    token_sum = torch.zeros_like(p_sum)
                    temporal_sum = torch.zeros_like(state.temporal_topology.memory[0])
                proto_sum.add_(p_sum)
                proto_weight += p_w
                proto_radius_sum += p_r
                density_sum += p_d
                density_weight += p_w

                t_sum = torch.zeros_like(p_sum)
                t_w = 0.0
                t_r = 0.0
                if bool(state.token_manifold.fitted.item()):
                    ids = torch.nonzero(state.token_manifold.initialized[:k], as_tuple=False).reshape(-1)
                    if ids.numel():
                        tc = state.token_manifold.counts[ids].float().clamp_min(1.0)
                        t_sum = (state.token_manifold.centers[ids] * tc.unsqueeze(-1)).sum(dim=0)
                        t_w = float(tc.sum().item())
                        t_r = float((state.token_manifold.radius[ids] * tc.to(state.token_manifold.radius)).sum().item())
                        token_sum.add_(t_sum)
                        token_weight += t_w
                        token_radius_sum += t_r

                temp_sum = torch.zeros_like(state.temporal_topology.memory[0])
                temp_w = 0.0
                tids = torch.nonzero(state.temporal_topology.initialized[:k], as_tuple=False).reshape(-1)
                if tids.numel():
                    tw = state.temporal_topology.counts[tids].float().clamp_min(1.0).to(state.temporal_topology.memory.dtype)
                    temp_sum = (state.temporal_topology.memory[tids] * tw.view(-1, 1, 1)).sum(dim=0)
                    temp_w = float(tw.sum().item())
                    temporal_sum.add_(temp_sum)
                    temporal_weight += temp_w

                c = int(state.n_features)
                ch_sum = torch.zeros_like(state.channel_topology.memory[0])
                ch_w = 0.0
                cids = torch.nonzero(state.channel_topology.initialized[:k], as_tuple=False).reshape(-1)
                if cids.numel():
                    cw = state.channel_topology.counts[cids].float().clamp_min(1.0).to(state.channel_topology.memory.dtype)
                    ch_sum = (state.channel_topology.memory[cids] * cw.view(-1, 1, 1)).sum(dim=0)
                    ch_w = float(cw.sum().item())
                    if c not in channel_sums:
                        channel_sums[c] = torch.zeros_like(ch_sum)
                        channel_weights[c] = 0.0
                    channel_sums[c].add_(ch_sum)
                    channel_weights[c] += ch_w

                contrib[spec.key] = {
                    "proto_sum": p_sum, "proto_weight": p_w, "proto_radius": p_r, "density": p_d,
                    "token_sum": t_sum, "token_weight": t_w, "token_radius": t_r,
                    "temp_sum": temp_sum, "temp_weight": temp_w,
                    "channels": c, "ch_sum": ch_sum, "ch_weight": ch_w,
                }

            if proto_sum is None:
                continue
            for spec in specs:
                own = contrib[spec.key]
                pden = proto_weight - float(own["proto_weight"])
                if pden <= 0.0:
                    continue
                shared_gp = (proto_sum - own["proto_sum"]) / pden
                shared_gr = shared_gp.new_tensor(
                    (proto_radius_sum - float(own["proto_radius"])) / max(pden, 1.0)
                )
                dden = density_weight - float(own["proto_weight"])
                shared_density = shared_gp.new_tensor(
                    (density_sum - float(own["density"])) / max(dden, 1.0)
                ).clamp(0.10, 1.0)

                tden = token_weight - float(own["token_weight"])
                if tden > 0.0:
                    shared_tp = (token_sum - own["token_sum"]) / tden
                    shared_tr = shared_tp.new_tensor(
                        (token_radius_sum - float(own["token_radius"])) / tden
                    )
                else:
                    shared_tp = shared_gp.clone()
                    shared_tr = shared_gr.clone()

                temp_den = temporal_weight - float(own["temp_weight"])
                shared_temp = (
                    (temporal_sum - own["temp_sum"]) / temp_den if temp_den > 0.0 else None
                )

                c = int(own["channels"])
                ch_den = channel_weights.get(c, 0.0) - float(own["ch_weight"])
                shared_ch = None
                if c in channel_sums and ch_den > 0.0:
                    shared_ch = (channel_sums[c] - own["ch_sum"]) / ch_den

                state = self.model.memory.get(spec.key)
                k = max(1, int(state.prototype.active_k.item()))
                n_entity = float(state.prototype.counts[:k].sum().item())
                uncertainty = 0.0
                if bool(self.cfg.get("memory_uncertainty_shrinkage", True)):
                    density = state.prototype.density_reliability[:k].float().clamp(0.0, 1.0)
                    density_unc = float((1.0 - density.mean()).clamp(0.0, 1.0).item())
                    radii = state.prototype.radius[:k].float().clamp_min(1e-6)
                    radius_unc = float((radii.std(unbiased=False) / radii.mean()).clamp(0.0, 1.0).item())
                    topo_counts = state.temporal_topology.counts[:k].float().clamp_min(0.0)
                    if float(topo_counts.sum().item()) > 0.0:
                        ptop = topo_counts / topo_counts.sum().clamp_min(1.0)
                        ent = float((-(ptop * torch.log(ptop.clamp_min(1e-8))).sum() / np.log(float(max(2, k)))).item()) if k > 1 else 1.0
                        topo_unc = float(np.clip(1.0 - ent, 0.0, 1.0))
                    else:
                        topo_unc = 1.0
                    wd = float(self.cfg.get("memory_uncertainty_density_weight", 0.40))
                    wr = float(self.cfg.get("memory_uncertainty_radius_weight", 0.30))
                    wt = float(self.cfg.get("memory_uncertainty_topology_weight", 0.30))
                    den_u = max(wd + wr + wt, 1e-8)
                    uncertainty = (wd * density_unc + wr * radius_unc + wt * topo_unc) / den_u
                tau_eff = tau * (1.0 + float(self.cfg.get("memory_uncertainty_scale", 1.50)) * uncertainty)
                w = min(max_w, tau_eff / max(n_entity + tau_eff, 1e-8))
                state.apply_shared_prior(
                    shared_gp, shared_gr, shared_tp, shared_tr, shared_density,
                    shared_temp, shared_ch, weight=w,
                )
                print(
                    f"[MemoryShrinkage] {spec.key}: train_windows={int(round(n_entity))} "
                    f"uncertainty={uncertainty:.3f} tau_eff={tau_eff:.1f} "
                    f"shared_weight={w:.3f} prior=leave_one_entity_out"
                )

    @torch.no_grad()
    def fit_all_memories(self, fit_token_manifold: bool = True):
        for spec in self.specs:
            self.fit_entity_memory(spec, fit_token_manifold=fit_token_manifold)
        self._apply_dataset_memory_shrinkage()
        self.memory_ready = True
        # Evidence ECDFs are functions of the fitted memory geometry.  Any
        # memory refit invalidates them, even when the neural weights did not
        # change.  This is especially important after Stage-D joint tuning.
        self.calibration_ready = False
        self.calibration_source = None

    @torch.no_grad()
    def fit_entity_evidence_calibration(
        self,
        spec: EntitySpec,
        group: str,
        max_points: int = 250000,
    ):
        """Fit six evidence ECDFs from one explicit normal split."""
        if group not in {"train", "score_fit"}:
            raise ValueError("evidence ECDF source must be train or score_fit")
        loader = self.pool.get(spec, group)
        self.model.eval()
        state = self.model.memory.get(spec.key)
        state.reset_frequency_scale_stats()
        chunks, n = [], 0
        fit_point = bool(self.cfg.get("point_first_calibration_enabled", False))
        raw_windows, frequency_windows, starts, valids = [], [], [], []
        for batch in loader:
            x = _model_input(batch, self.device)
            out = self.model(x, spec.dataset_id, spec.key, use_calibration=False)
            raw3 = out["raw_evidence"].detach().cpu()
            freq3 = out.get("frequency_scale_stack")
            if freq3 is not None:
                frequency_windows.append(freq3.detach().cpu())
            raw_windows.append(raw3)
            if fit_point:
                starts.append(torch.as_tensor(batch["window_start"]).cpu().numpy())
                valids.append(torch.as_tensor(batch["valid_length"]).cpu().numpy())
            raw = raw3.reshape(-1, 6)
            if n < max_points:
                take = raw[: max_points - n]
                chunks.append(take)
                n += take.size(0)
            # V20.5 compute-neutral invariant: the point calibrator must reuse
            # exactly the same capped calibration forwards as the historical
            # window ECDF.  Do not scan extra batches just to fit point ECDFs.
            if n >= max_points:
                break
        if not chunks:
            raise RuntimeError(f"cannot fit evidence ECDF: {spec.key} group={group}")

        # Fit per-FFT TRAIN-normal robust statistics from the SAME capped
        # calibration forwards, then recompute only the cheap frequency mixture
        # from cached scale scores.  No extra STFT or backbone call is made.
        if frequency_windows and bool(self.cfg.get("frequency_scale_normalization", False)):
            fcat = torch.cat([x.reshape(-1, x.size(-1)) for x in frequency_windows], dim=0)[:max_points]
            state.fit_frequency_scale_stats(fcat)
            recomputed = []
            for raw3, freq3 in zip(raw_windows, frequency_windows):
                fs = freq3.to(self.device)
                freq, raw_freq = self.model._recombine_frequency_bank(fs, state)
                rr = raw3.clone()
                names = self.model.active_evidence_names()
                if "freq_residual" in names:
                    rr[..., names.index("freq_residual")] = freq.detach().cpu()
                if "raw_frequency" in names:
                    rr[..., names.index("raw_frequency")] = raw_freq.detach().cpu()
                recomputed.append(rr)
            raw_windows = recomputed

        raw_all = torch.cat([x.reshape(-1, 6) for x in raw_windows], dim=0)[:max_points]
        state.evidence_calibrator.fit(raw_all)
        if fit_point and raw_windows:
            raw_win = torch.cat(raw_windows, dim=0).numpy()
            st = np.concatenate(starts, axis=0)
            vl = np.concatenate(valids, axis=0)
            q = float(self.cfg.get("point_aggregation_quantile", 0.75))
            reducer = str(self.cfg.get("point_aggregation_reducer", "quantile")).lower()
            mix = float(self.cfg.get("point_aggregation_mix", 0.50))
            raw_point = _aggregate_windows_blend(
                raw_win, st, vl, reducer=reducer, quantile=q, mix=mix
            )
            point_tensor = torch.from_numpy(np.asarray(raw_point, dtype=np.float32))
            if point_tensor.size(0) > max_points:
                point_tensor = point_tensor[:max_points]
            state.point_evidence_calibrator.fit(point_tensor)
        self.calibration_point_counts[spec.key] = int(n)
        self.pool.release(spec, group)
        print(f"[EvidenceECDF] {spec.key}: source={group} points={n}")

    @torch.no_grad()
    def fit_all_calibrators(self, group: str):
        for spec in self.specs:
            self.fit_entity_evidence_calibration(spec, group=group)
        if bool(self.cfg.get("hierarchical_calibration_enabled", True)) and len(self.specs) > 1:
            kappa = max(1.0, float(self.cfg.get("hierarchical_calibration_kappa", 512.0)))
            max_shrink = min(max(float(self.cfg.get("hierarchical_calibration_max_shrink", 0.25)), 0.0), 0.75)
            by_dataset = {}
            for spec in self.specs:
                by_dataset.setdefault(int(spec.dataset_id), []).append(spec)
            for _, group_specs in by_dataset.items():
                if len(group_specs) <= 1:
                    continue
                weights = torch.tensor([max(1, self.calibration_point_counts.get(sp.key, 1)) for sp in group_specs], dtype=torch.float64)
                weights = weights / weights.sum().clamp_min(1.0)
                cal_names = ["evidence_calibrator"]
                if bool(self.cfg.get("point_first_calibration_enabled", False)):
                    cal_names.append("point_evidence_calibrator")
                for cal_name in cal_names:
                    calibrators = [getattr(self.model.memory.get(sp.key), cal_name) for sp in group_specs]
                    q_ds = sum(float(w) * c.quantiles.detach().cpu().double() for w, c in zip(weights, calibrators))
                    med_ds = sum(float(w) * c.median.detach().cpu().double() for w, c in zip(weights, calibrators))
                    mad_ds = sum(float(w) * c.mad.detach().cpu().double() for w, c in zip(weights, calibrators))
                    for sp, cal in zip(group_specs, calibrators):
                        n = float(max(1, self.calibration_point_counts.get(sp.key, 1)))
                        entity_lambda = max(1.0 - max_shrink, n / (n + kappa))
                        qv = entity_lambda * cal.quantiles.detach().cpu().double() + (1.0 - entity_lambda) * q_ds
                        med = entity_lambda * cal.median.detach().cpu().double() + (1.0 - entity_lambda) * med_ds
                        mad = entity_lambda * cal.mad.detach().cpu().double() + (1.0 - entity_lambda) * mad_ds
                        cal.quantiles.copy_(qv.to(cal.quantiles)); cal.median.copy_(med.to(cal.median)); cal.mad.copy_(mad.clamp_min(1e-4).to(cal.mad))
                        print(f"[HierCal:{cal_name}] {sp.key}: entity_weight={entity_lambda:.3f} points={int(n)}")
        self.calibration_ready = True
        self.calibration_source = group

    @classmethod
    def _tree_to_cpu(cls, obj):
        if torch.is_tensor(obj):
            return obj.detach().cpu()
        if isinstance(obj, dict):
            return {k: cls._tree_to_cpu(v) for k, v in obj.items()}
        if isinstance(obj, tuple):
            return tuple(cls._tree_to_cpu(v) for v in obj)
        if isinstance(obj, list):
            return [cls._tree_to_cpu(v) for v in obj]
        return obj

    @classmethod
    def _tree_is_finite(cls, obj) -> bool:
        if torch.is_tensor(obj):
            if obj.is_floating_point() or obj.is_complex():
                return bool(torch.isfinite(obj).all())
            return True
        if isinstance(obj, dict):
            return all(cls._tree_is_finite(v) for v in obj.values())
        if isinstance(obj, (list, tuple)):
            return all(cls._tree_is_finite(v) for v in obj)
        return True

    def _tree_to_device(self, obj):
        if torch.is_tensor(obj):
            return obj.to(self.device, non_blocking=True)
        if isinstance(obj, dict):
            return {k: self._tree_to_device(v) for k, v in obj.items()}
        return obj

    @classmethod
    def _tree_to_cpu_storage(cls, obj):
        if torch.is_tensor(obj):
            x = obj.detach().cpu()
            return x.to(torch.float16) if x.is_floating_point() else x
        if isinstance(obj, dict):
            return {k: cls._tree_to_cpu_storage(v) for k, v in obj.items()}
        if isinstance(obj, tuple):
            return tuple(cls._tree_to_cpu_storage(v) for v in obj)
        if isinstance(obj, list):
            return [cls._tree_to_cpu_storage(v) for v in obj]
        return obj

    def _stage_b_cache_to_device(self, obj):
        if torch.is_tensor(obj):
            x = obj.to(self.device, non_blocking=True)
            return x.float() if x.is_floating_point() else x
        if isinstance(obj, dict):
            return {k: self._stage_b_cache_to_device(v) for k, v in obj.items()}
        if isinstance(obj, tuple):
            return tuple(self._stage_b_cache_to_device(v) for v in obj)
        if isinstance(obj, list):
            return [self._stage_b_cache_to_device(v) for v in obj]
        return obj

    @torch.no_grad()
    def _adaptive_stage_b_realization_interval(self) -> int:
        if not bool(self.cfg.get("stage_b_adaptive_realization", True)):
            return max(1, int(self.cfg.get("stage_b_realization_interval", 4)))
        q = self.stage_b_recent_quality
        qgood = float(q.get("qgood", 0.0)); proto = float(q.get("proto", 0.0))
        coll = float(q.get("collision", 1.0)); effect = float(q.get("effect_conf", 0.0))
        if qgood < 0.10:
            return 1
        if qgood < 0.25:
            return 2
        if qgood >= 0.50 and proto >= 0.90 and coll <= 0.25 and effect >= 0.35:
            return 8
        if qgood >= 0.35 and proto >= 0.80 and coll <= 0.40 and effect >= 0.20:
            return 4
        return 2

    def build_stage_b_clean_cache(self):
        """Cache frozen clean backbone views after Stage A.

        The cache is entity-balanced and CPU/fp16.  Stage-B ALOD/context heads
        are recomputed on every use, so trainable knowledge is never stale.
        """
        if not bool(self.cfg.get("stage_b_clean_cache_enabled", True)):
            self.stage_b_clean_cache = []
            return
        default_per = max(1, int(self.cfg.get("stage_b_clean_cache_per_entity", 4)))
        single_per = max(default_per, int(self.cfg.get("stage_b_clean_cache_single_entity", 16)))
        per_entity = single_per if len(self.specs) == 1 else default_per
        records = []
        was_training = self.model.backbone.training
        self.model.backbone.eval()
        for spec in self.specs:
            loader = self.pool.get(spec, "train")
            for i, batch in enumerate(loader):
                if i >= per_entity:
                    break
                x = _model_input(batch, self.device)
                self.model.ensure_entity(spec.key, x.size(-1), spec.dataset_id)
                base = self.model.backbone(x)
                records.append({
                    "dataset": spec.dataset, "entity": spec.entity,
                    "dataset_id": int(spec.dataset_id), "entity_key": spec.key,
                    "x": self._tree_to_cpu_storage(x),
                    "base": self._tree_to_cpu_storage(base),
                })
            self.pool.release(spec, "train")
        if was_training:
            self.model.backbone.train()
        self.stage_b_clean_cache = records
        print(
            f"[StageBCleanCache] records={len(records)} per_entity={per_entity} "
            "storage=cpu/fp16; trainable heads remain fresh"
        )

    def _sample_stage_b_clean_cache(self):
        if not self.stage_b_clean_cache:
            self._quality_notice(
                "stage_b.clean_cache",
                "WARN",
                "Stage-B clean cache is empty",
                ["FALLBACK_TO_LIVE_TRAIN_BATCH", "CONTINUE_STAGE_B"],
            )
            return None
        rec = self.rng.choice(self.stage_b_clean_cache)
        return self._stage_b_cache_to_device(rec)
