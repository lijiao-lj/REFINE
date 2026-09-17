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

class RuntimeFusionSelectorMixin:
    @torch.no_grad()
    def build_ame_cache(self):
        """Build hard-screened TRAIN-only Stage-C train/validation caches.

        V20 never fills the cache with the "least bad" pseudo anomaly.  A
        candidate must pass physical realization/prototype/effect gates first.
        Held-out candidates are never optimized and are used to decide whether
        the AME residual may be enabled at inference.
        """
        if not bool(self.cfg.get("ame_cache_enabled", True)):
            return
        train_per = max(0, int(self.cfg.get("ame_cache_train_per_entity", self.cfg.get("ame_cache_batches_per_entity", 0))))
        val_per = max(0, int(self.cfg.get("ame_cache_val_per_entity", 1 if train_per > 0 else 0)))
        candidates_per = max(train_per + val_per, int(self.cfg.get("ame_cache_candidates_per_entity", 0)))
        q_threshold = min(max(float(self.cfg.get("ame_cache_qgood_threshold", 0.50)), 0.0), 1.0)
        min_qgood = float(self.cfg.get("ame_cache_min_qgood", 0.05))
        min_proto = float(self.cfg.get("ame_cache_min_proto_good", 0.65))
        min_boundary = float(self.cfg.get("ame_cache_min_boundary_quality", 0.25))
        min_real = float(self.cfg.get("ame_cache_min_realization_cos", 0.50))
        min_effect = float(self.cfg.get("ame_cache_min_effect_confidence", 0.05))
        min_effect_match = float(self.cfg.get("ame_cache_min_effect_match", 0.10))
        max_collision = float(self.cfg.get("ame_cache_max_collision", 0.75))
        min_train = max(1, int(self.cfg.get("ame_cache_min_train_per_entity", 1)))
        self.ame_cache = []; self.ame_val_cache = []
        report = {
            "build_tag": RUNTIME_BUILD_TAG, "protocol": STRICT_PROTOCOL_VERSION,
            "policy": "hard_reject_then_train_val_split", "train_per_entity": train_per,
            "val_per_entity": val_per, "candidates_per_entity": candidates_per,
            "gates": {"qgood": min_qgood, "proto": min_proto, "boundary": min_boundary,
                      "realization_cos": min_real, "effect_confidence": min_effect,
                      "effect_match": min_effect_match, "max_collision": max_collision},
            "entities": {},
        }
        was_training = bool(self.model.training); self.model.eval()

        def make_candidate(spec, batch, idx):
            x = _model_input(batch, self.device)
            clean = self.model(x, spec.dataset_id, spec.key, use_calibration=True)
            syn_spec = self._generate_synthetic_corrected(clean, spec.dataset_id, spec.key)
            syn = self.model(syn_spec["x"], spec.dataset_id, spec.key, use_calibration=True)
            ratio, bq, proto_same, semq = self.model.synthetic_fidelity_sample(clean, syn, syn_spec)
            record = self.model.prepare_ame_cache_record(clean, syn, syn_spec)
            record["entity_key"] = spec.key
            mask = syn_spec["time_mask"].to(clean["latent_tokens"]).clamp(0.0, 1.0)
            den = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
            intent = ((syn_spec["tokens"] - clean["latent_tokens"].detach()) * mask.unsqueeze(-1)).sum(dim=1) / den
            realized = ((syn["latent_tokens"] - clean["latent_tokens"].detach()) * mask.unsqueeze(-1)).sum(dim=1) / den
            real_cos = float(((torch.nn.functional.cosine_similarity(intent, realized, dim=-1) + 1.0) * 0.5).mean())
            if bool(self.cfg.get("pre_alod_enabled", False)):
                effect_prob = self.model.alod.realized_effect_reference(
                    syn_spec["operator_index"].long(), state=self.model.memory.get(spec.key)
                ).detach().to(clean["rank_evidence"])
            else:
                effect_prob = torch.softmax(
                    self.model.alod.operator_effect_code[syn_spec["operator_index"].long()].detach(), dim=-1
                )
            if bool(self.cfg.get("pre_alod_enabled", False)):
                # Centered effect prototypes are signed unit vectors; entropy of
                # positive probabilities is no longer a valid confidence metric.
                # Use concentration of the absolute response pattern instead.
                abs_ref=effect_prob.abs()
                top2=abs_ref.topk(k=min(2,abs_ref.size(-1)),dim=-1).values
                concentration=top2[...,0]-(top2[...,1] if top2.size(-1)>1 else 0.0)
                effect_conf=float((0.35+0.65*concentration.clamp(0.0,1.0)).mean())
            else:
                effect_prob_conf=effect_prob
                effect_dim=int(effect_prob.size(-1))
                effect_ent=-(effect_prob_conf*torch.log(effect_prob_conf.clamp_min(1e-8))).sum(dim=-1)/math.log(float(max(2,effect_dim)))
                effect_conf=float((1.0-effect_ent).mean())
            # Realized effect matching uses the clean/synthetic evidence already
            # computed for this candidate.  No additional forward is introduced.
            m3 = mask.unsqueeze(-1)
            if bool(self.cfg.get("pre_alod_enabled", False)):
                # Compare heterogeneous evidence on the common TRAIN-normal rank
                # coordinate.  This prevents a naturally high-amplitude family
                # from winning realized-mechanism identification by scale alone.
                realized_effect = (
                    torch.relu(syn["rank_evidence"] - clean["rank_evidence"].detach()) * m3
                ).sum(dim=1) / m3.sum(dim=1).clamp_min(1.0)
            else:
                realized_effect = (
                    torch.relu(syn["evidence"] - clean["evidence"].detach()) * m3
                ).sum(dim=1) / m3.sum(dim=1).clamp_min(1.0)
            # Compare in the exact centered external-effect coordinate used by
            # the entity-conditioned EMA memory.
            if bool(self.cfg.get("pre_alod_enabled", False)):
                realized_centered=self.model.alod._external_effect_descriptor(realized_effect)
                expected_centered=effect_prob.to(realized_centered)
            else:
                realized_centered=realized_effect-realized_effect.mean(dim=-1,keepdim=True)
                expected_centered=effect_prob.to(realized_effect)-effect_prob.to(realized_effect).mean(dim=-1,keepdim=True)
            match_cos=torch.nn.functional.cosine_similarity(realized_centered,expected_centered,dim=-1,eps=1e-6)
            effect_match = float((0.5 * (match_cos + 1.0)).clamp(0.0, 1.0).mean())
            _div, _max_cos, collision_t = self.model.alod.local_separation_loss(
                syn_spec["adapted_operators"]
            )
            collision = float(collision_t.detach())
            effect_collision = float(self.model.alod.realized_effect_memory_collision(state=self.model.memory.get(spec.key)).detach()) \
                if bool(self.cfg.get("pre_alod_enabled", False)) else collision
            point_q = record["quality"].detach().float(); hard = record["mask"].detach() > 0.5
            qv = point_q[hard] if bool(hard.any()) else point_q.reshape(-1)
            qgood = float((qv >= q_threshold).float().mean()); qmean = float(qv.mean())
            proto_good = float(proto_same.float().mean()); boundary = float(bq.float().mean())
            finite = bool(self._tree_is_finite(record) and all(math.isfinite(v) for v in [qgood,qmean,proto_good,boundary,real_cos,effect_conf,effect_match,collision,effect_collision]))
            valid = bool(
                finite and qgood >= min_qgood and proto_good >= min_proto
                and boundary >= min_boundary and real_cos >= min_real
                and effect_conf >= min_effect and effect_match >= min_effect_match
                and collision <= max_collision
            )
            score = (
                0.25*qmean + 0.20*proto_good + 0.15*boundary + 0.15*real_cos
                + 0.10*effect_conf + 0.10*effect_match
                + 0.025*(1.0-collision) + 0.025*(1.0-effect_collision)
            )
            mech = record.get("mechanism")
            op_idx = record.get("operator_index")
            mech_family = int(torch.mode(mech.reshape(-1).long()).values.item()) if torch.is_tensor(mech) and mech.numel() else 0
            op_family = int(torch.mode(op_idx.reshape(-1).long()).values.item()) if torch.is_tensor(op_idx) and op_idx.numel() else 0
            # V22 fixed MCR mechanisms have structural identities.  A sample
            # is marked UNKNOWN only when its realized external effect is too
            # weak/ambiguous; detector response no longer redefines the class.
            family_margin_min = float(self.cfg.get("pre_alod_realized_family_margin", 0.08))
            family_conf = torch.as_tensor(min(effect_conf, effect_match), device=record["quality"].device, dtype=record["quality"].dtype)
            realized_family = mech_family if float(family_conf.item()) >= family_margin_min else -1
            if bool(self.cfg.get("pre_alod_unknown_invalidates_candidate", False)) and realized_family < 0:
                valid = False
            record["realized_family"] = torch.full_like(record["mechanism"], realized_family)
            record["realized_family_confidence"] = torch.full_like(
                record["mechanism"], float(family_conf.item()), dtype=record["quality"].dtype
            )
            record["validation_source"] = "alod_train_synthetic"
            return {"index": int(idx), "finite": finite, "valid": valid, "score": float(score),
                    "qgood": qgood, "quality_mean": qmean, "proto_good": proto_good,
                    "boundary": boundary, "realization_cos": real_cos, "effect_confidence": effect_conf,
                    "effect_match": effect_match, "collision": collision,
                    "effect_collision": effect_collision,
                    "mechanism_family": mech_family, "operator_family": op_family,
                    "realized_family": realized_family, "realized_family_confidence": float(family_conf.item()),
                    "source": "alod_train_synthetic",
                    "record": self._tree_to_cpu(record)}

        def make_independent_candidate(spec, batch, idx, bank):
            """Validation-only physical corruption using an existing candidate slot."""
            x = _model_input(batch, self.device)
            clean = self.model(x, spec.dataset_id, spec.key, use_calibration=True)
            state = self.model.memory.get(spec.key)
            b, t, c = x.shape
            key_seed = sum(ord(ch) for ch in str(spec.key)) + 31 * int(idx)
            seg = max(4, min(t // 5, 16))
            start = max(0, (key_seed % max(1, t - seg + 1)))
            end = min(t, start + seg)
            feat_n = max(1, min(c, int(math.ceil(0.15 * c))))
            feat_start = key_seed % max(1, c)
            feat_idx = [(feat_start + j) % c for j in range(feat_n)]
            x_syn = x.clone()
            mask = x.new_zeros((b, t)); mask[:, start:end] = 1.0
            scale = state.feature_mad.to(x).clamp_min(1e-3)
            bank = str(bank).upper()
            if bank == "A":
                kinds = ("level_shift", "variance_burst", "cut_paste")
            else:
                kinds = ("channel_swap", "phase_shift", "frequency_injection")
            kind = kinds[int(idx) % len(kinds)]
            if kind == "level_shift":
                x_syn[:, start:end, feat_idx] += 2.5 * scale[feat_idx].view(1, 1, -1)
            elif kind == "variance_burst":
                segx = x_syn[:, start:end, feat_idx]
                center = segx.mean(dim=1, keepdim=True)
                x_syn[:, start:end, feat_idx] = center + 1.8 * (segx - center)
            elif kind == "cut_paste":
                src_start = max(0, start - seg)
                src = x[:, src_start:src_start + (end-start), feat_idx]
                if src.size(1) == (end-start):
                    x_syn[:, start:end, feat_idx] = src
                else:
                    x_syn[:, start:end, feat_idx] = torch.flip(x[:, start:end, feat_idx], dims=[1])
            elif kind == "channel_swap" and c >= 2:
                a = feat_idx[0]; bb = (a + max(1, c // 3)) % c
                tmp = x_syn[:, start:end, a].clone()
                x_syn[:, start:end, a] = x_syn[:, start:end, bb]
                x_syn[:, start:end, bb] = tmp
            elif kind == "phase_shift":
                shift = max(1, (end-start) // 3)
                x_syn[:, start:end, feat_idx] = torch.roll(x[:, start:end, feat_idx], shifts=shift, dims=1)
            else:  # frequency_injection and channel_swap fallback for C=1
                tt = torch.arange(end-start, device=x.device, dtype=x.dtype)
                wave = torch.sin(2.0 * math.pi * tt / max(4.0, float(end-start) / 2.0)).view(1, -1, 1)
                x_syn[:, start:end, feat_idx] += 2.0 * scale[feat_idx].view(1, 1, -1) * wave

            syn = self.model(x_syn, spec.dataset_id, spec.key, use_calibration=True)
            target = mask.clone()
            if bool(self.cfg.get("vus_soft_range_enabled", True)):
                radius = max(0, int(self.cfg.get("vus_soft_range_radius", 3)))
                strength = float(self.cfg.get("vus_soft_range_strength", 0.35))
                if radius > 0 and strength > 0:
                    offsets = torch.arange(-radius, radius+1, device=x.device, dtype=x.dtype)
                    kernel = (1.0 - offsets.abs() / float(radius+1)).clamp_min(0.0)
                    halo = torch.nn.functional.conv1d(target.unsqueeze(1), kernel.view(1,1,-1), padding=radius).squeeze(1).clamp(0,1)
                    target = torch.maximum(target, strength * halo)
            effect = (syn["raw_evidence"] - clean["raw_evidence"].detach()).abs()
            effect_strength = float(((effect * mask.unsqueeze(-1)).sum() / mask.sum().clamp_min(1.0) / 6.0).detach())
            finite = bool(self._tree_is_finite(clean) and self._tree_is_finite(syn) and math.isfinite(effect_strength))
            valid = bool(finite and effect_strength > float(self.cfg.get("ame_independent_validation_min_effect", 1e-4)))
            family = 0 if bank == "A" else 1
            record = {
                "clean": self._tree_to_cpu(self.model._ame_cache_view(clean)),
                "syn": self._tree_to_cpu(self.model._ame_cache_view(syn)),
                "mask": mask.detach().cpu(),
                "quality": torch.ones_like(mask).detach().cpu(),
                "target_syn": target.detach().cpu(),
                "mechanism": torch.full((b,), family, device=x.device, dtype=torch.long).cpu(),
                "operator_index": torch.zeros((b,), device=x.device, dtype=torch.long).cpu(),
                "realized_family": torch.full((b,), family, dtype=torch.long),
                "validation_source": f"independent_{bank}",
                "corruption_type": kind,
                "entity_key": spec.key,
            }
            return {
                "index": int(idx), "finite": finite, "valid": valid,
                "score": effect_strength, "effect_strength": effect_strength,
                "realized_family": family, "source": f"independent_{bank}",
                "corruption_type": kind, "record": record,
            }

        try:
            if train_per > 0:
                for spec in self.specs:
                    loader = self.pool.get(spec, "train"); it = iter(loader); cand=[]
                    independent = bool(self.cfg.get("ame_independent_validation_enabled", True)) and val_per > 0
                    n_independent = min(val_per, candidates_per) if independent else 0
                    n_alod = max(0, candidates_per - n_independent)
                    try:
                        for ci in range(n_alod):
                            try: batch=next(it)
                            except StopIteration: it=iter(loader); batch=next(it)
                            cand.append(make_candidate(spec,batch,ci))
                        for vi in range(n_independent):
                            try: batch=next(it)
                            except StopIteration: it=iter(loader); batch=next(it)
                            bank = "A" if (vi % 2 == 0) else "B"
                            cand.append(make_independent_candidate(spec,batch,n_alod+vi,bank))
                    finally:
                        self.pool.release(spec,"train")

                    # V23 diagnosis: expose which physical gate rejects Stage-C teachers.
                    gate_reject = {k: 0 for k in ["nonfinite", "qgood", "proto", "boundary", "realization_cos", "effect_confidence", "effect_match", "collision"]}
                    for cc in [z for z in cand if z.get("source") == "alod_train_synthetic"]:
                        if not cc.get("finite", False): gate_reject["nonfinite"] += 1
                        if float(cc.get("qgood", -1.0)) < min_qgood: gate_reject["qgood"] += 1
                        if float(cc.get("proto_good", -1.0)) < min_proto: gate_reject["proto"] += 1
                        if float(cc.get("boundary", -1.0)) < min_boundary: gate_reject["boundary"] += 1
                        if float(cc.get("realization_cos", -1.0)) < min_real: gate_reject["realization_cos"] += 1
                        if float(cc.get("effect_confidence", -1.0)) < min_effect: gate_reject["effect_confidence"] += 1
                        if float(cc.get("effect_match", -1.0)) < min_effect_match: gate_reject["effect_match"] += 1
                        if float(cc.get("collision", 1e9)) > max_collision: gate_reject["collision"] += 1
                    print(f"[AMECacheRejectStats] {spec.key} {gate_reject}")
                    train_valid=[c for c in cand if c["valid"] and c.get("source")=="alod_train_synthetic"]
                    # UNKNOWN realized mechanisms are still valid generic anomaly
                    # teachers for Stage-B ranking, but Stage-C mechanism routing
                    # must never count UNKNOWN as a fourth family or use it as a
                    # mechanism label.
                    train_mech_valid=[c for c in train_valid if int(c.get("realized_family",-1)) >= 0]
                    val_valid=[c for c in cand if c["valid"] and str(c.get("source","")).startswith("independent_")]
                    train_valid.sort(key=lambda c:(-c["score"],c["index"]))
                    train_mech_valid.sort(key=lambda c:(-c["score"],c["index"]))
                    val_valid.sort(key=lambda c:(str(c.get("source")), -c["score"], c["index"]))
                    split_mode = "independent_corruption" if independent else "score"

                    # Realized-family balance is selection-time only and never
                    # asks for rescue/retry forwards.  If the fixed candidate
                    # budget cannot expose >=N families, Stage C for this entity
                    # is ineligible rather than being fed low-quality teachers.
                    train_sel=[]
                    if bool(self.cfg.get("ame_realized_family_balance_enabled", True)):
                        by_fam={}
                        for c in train_mech_valid:
                            by_fam.setdefault(int(c.get("realized_family",0)),[]).append(c)
                        min_fam=max(1,int(self.cfg.get("ame_min_realized_train_families",2)))
                        if len(by_fam) >= min_fam:
                            depth=0
                            fams=sorted(by_fam)
                            while len(train_sel)<train_per:
                                added=False
                                for f in fams:
                                    if depth < len(by_fam[f]):
                                        train_sel.append(by_fam[f][depth]); added=True
                                        if len(train_sel)>=train_per: break
                                if not added: break
                                depth+=1
                            split_mode += f"+realized_balanced_{len(by_fam)}fam"
                    else:
                        train_sel=train_mech_valid[:train_per]
                    val_sel=val_valid[:val_per] if independent else train_mech_valid[train_per:train_per+val_per]

                    # Legacy leave-mechanism split is retained only when the
                    # independent validation bank is explicitly disabled.
                    if (not independent) and bool(self.cfg.get("ame_cache_cross_mechanism_split", True)) and val_per > 0:
                        valid=train_mech_valid
                        fams = sorted({int(c.get("mechanism_family", 0)) for c in valid})
                        if len(fams) >= 3:
                            selector = sum(ord(ch) for ch in str(spec.key)) % len(fams)
                            val_family = fams[selector]
                            val_pool = [c for c in valid if int(c.get("mechanism_family", 0)) == val_family]
                            train_pool = [c for c in valid if int(c.get("mechanism_family", 0)) != val_family]
                            if len(train_pool) >= min_train and len(val_pool) >= 1:
                                train_sel=train_pool[:train_per]; val_sel=val_pool[:val_per]
                                split_mode=f"leave_mechanism_{val_family}_out"

                    if len(train_sel) < min_train:
                        report["entities"][spec.key]={"skipped":True,"reason":"insufficient_realized_family_train","gate_reject":gate_reject,"valid":len(train_valid),"mechanism_valid":len(train_mech_valid),"unknown_valid":len(train_valid)-len(train_mech_valid),"candidates":[{k:v for k,v in c.items() if k!="record"} for c in cand]}
                        print(f"[AMECacheSkip] {spec.key} valid_train={len(train_valid)}/{n_alod} mechanism_valid={len(train_mech_valid)} unknown={len(train_valid)-len(train_mech_valid)} realized_families={sorted({int(c.get('realized_family',0)) for c in train_mech_valid})}")
                        continue
                    self.ame_cache.extend(c["record"] for c in train_sel)
                    self.ame_val_cache.extend(c["record"] for c in val_sel)
                    report["entities"][spec.key]={"skipped":False,"gate_reject":gate_reject,"valid":len(train_valid),"mechanism_valid":len(train_mech_valid),"unknown_valid":len(train_valid)-len(train_mech_valid),"validation_valid":len(val_valid),"split_mode":split_mode,
                        "train_indices":[c["index"] for c in train_sel],"val_indices":[c["index"] for c in val_sel],
                        "realized_train_families":sorted({int(c.get("realized_family",0)) for c in train_sel}),
                        "validation_sources":[str(c.get("source","")) for c in val_sel],
                        "candidates":[{k:v for k,v in c.items() if k!="record"} for c in cand]}
                    print(f"[AMECacheSelect] {spec.key} train_valid={len(train_valid)}/{n_alod} val_valid={len(val_valid)}/{n_independent} split={split_mode} train={[c['index'] for c in train_sel]} val={[c['index'] for c in val_sel]}")
            else:
                n_batches=max(1,int(self.cfg.get("ame_cache_batches",96)))
                for ci in range(n_batches):
                    spec,batch=self.pool.next_train_batch(self.rng); c=make_candidate(spec,batch,ci)
                    if c["valid"]: self.ame_cache.append(c["record"])
        finally:
            if was_training: self.model.train()
        if bool(self.cfg.get("pre_alod_enabled",False)) and self.ame_cache:
            _bank_coll=[]; _unmeasured=0
            for _spec in self.specs:
                try:
                    _state=self.model.memory.get(_spec.key)
                    _warm=int((_state.pre_alod_effect_count>0).sum().item())
                    if _warm < 2:
                        _unmeasured += 1
                        continue
                    _bank_coll.append(float(self.model.alod.realized_effect_memory_collision(state=_state).detach()))
                except Exception:
                    _unmeasured += 1
            _limit=float(self.cfg.get("pre_alod_effect_cache_max_collision",0.55))
            _bank_collision=float(np.mean(_bank_coll)) if _bank_coll else float("nan")
            _healthy_ratio=float(np.mean([v<=_limit for v in _bank_coll])) if _bank_coll else float("nan")
            _required=float(self.cfg.get("ame_cache_min_valid_entity_ratio",0.35))
            report["bank_effect_collision_mean"]=_bank_collision if _bank_coll else None
            report["bank_effect_healthy_entity_ratio"]=_healthy_ratio if _bank_coll else None
            report["bank_effect_measured_entities"]=len(_bank_coll)
            report["bank_effect_unmeasured_entities"]=_unmeasured
            _bad = bool(_bank_coll) and _healthy_ratio < _required
            if _bad:
                if bool(self.cfg.get("ame_bank_collision_hard_clear", False)):
                    print(f"[AMEBankGate] status=BANK_COLLAPSED mean_collision={_bank_collision:.3f} healthy_ratio={_healthy_ratio:.3f}<{_required:.3f}; hard-clear explicitly enabled")
                    self.ame_cache=[]; self.ame_val_cache=[]
                else:
                    print(f"[AMEBankGate] status=WARN_KEEP_CACHE mean_collision={_bank_collision:.3f} healthy_ratio={_healthy_ratio:.3f}<{_required:.3f}; independent validation will decide Stage-C trust")
            elif not _bank_coll:
                print(f"[AMEBankGate] status=UNMEASURED_KEEP_CACHE warm families insufficient on {_unmeasured} entities; independent validation will decide Stage-C trust")
            else:
                print(f"[AMEBankGate] status=PASS mean_collision={_bank_collision:.3f} healthy_ratio={_healthy_ratio:.3f}")
        if self.ame_cache and bool(self.cfg.get("ame_cross_mechanism_competence", True)):
            self._attach_cross_mechanism_competence()
        valid_entity_ratio = sum(1 for v in report["entities"].values() if not v.get("skipped",False)) / max(1,len(self.specs)) if report["entities"] else 1.0
        report["valid_entity_ratio"] = valid_entity_ratio
        min_ratio=float(self.cfg.get("ame_cache_min_valid_entity_ratio",0.35))
        if not self.ame_cache or valid_entity_ratio < min_ratio:
            print(f"[AMECacheDisabled] train_records={len(self.ame_cache)} valid_entity_ratio={valid_entity_ratio:.3f}<{min_ratio:.3f}; Stage C will be skipped")
            self.stop_after_stage_b = True
            self.model.ame.set_validation_trust(0.0)
            self._quality_notice(
                "stage_c.ame_cache",
                "DEGRADED",
                "AME cache is not sufficiently grounded for safe Stage-C optimization",
                ["DISABLE_AME_RESIDUAL", "USE_SAFE_BASELINE", "CONTINUE_TO_FINAL_EVALUATION"],
                train_records=len(self.ame_cache),
                valid_entity_ratio=valid_entity_ratio,
                required_entity_ratio=min_ratio,
            )
        path=os.path.join(self.output_dir,"ame_cache_quality_v22_balanced.json")
        with open(path+".tmp","w",encoding="utf-8") as f: json.dump(report,f,ensure_ascii=False,indent=2)
        os.replace(path+".tmp",path)
        print(f"[AMECache] train={len(self.ame_cache)} val={len(self.ame_val_cache)} report={path}")

    @torch.no_grad()
    def _attach_cross_mechanism_competence(self):
        """Attach TRAIN-cache competence targets from other mechanism families.

        The computation operates entirely on frozen cached evidence. Validation
        records are never used to construct training targets.
        """
        if not self.ame_cache:
            return

        def summary(rec):
            clean_view = rec["clean"]
            syn_view = rec["syn"]
            hard = self.model._ame_hard_tail_competence(
                clean_view["upper"].float(), clean_view["lower"].float(),
                syn_view["upper"].float(), syn_view["lower"].float(),
            )
            mask = rec["mask"].float().unsqueeze(-1)
            quality = rec["quality"].float().unsqueeze(-1)
            w = (mask * quality).clamp_min(0.0)
            den = w.sum(dim=(0, 1)).clamp_min(1e-6)
            return (hard * w).sum(dim=(0, 1)) / den

        meta = []
        for i, rec in enumerate(self.ame_cache):
            realized = rec.get("realized_family")
            mech = realized if torch.is_tensor(realized) else rec.get("mechanism")
            fam = int(torch.mode(mech.reshape(-1).long()).values.item()) if torch.is_tensor(mech) and mech.numel() else 0
            meta.append((i, str(rec.get("entity_key", "")), fam, summary(rec)))

        attached = 0
        for i, entity, fam, own in meta:
            peers = [v for j, e, f, v in meta if j != i and e == entity and f != fam]
            if not peers:
                peers = [v for j, _e, f, v in meta if j != i and f != fam]
            if peers:
                target = torch.stack(peers, dim=0).median(dim=0).values
                # Center only across evidence families; scale is preserved so
                # ambiguous cross-family competence remains low-confidence.
                target = target - target.median()
                self.ame_cache[i]["competence_target"] = target.cpu()
                attached += 1
        print(
            f"[AMECompetence] cross_mechanism_targets={attached}/{len(self.ame_cache)} "
            "source=TRAIN_CACHE_ONLY"
        )

    @torch.no_grad()
    def _validate_stage_c_and_set_trust(self, *, commit: bool = True):
        if not self.ame_val_cache:
            if commit:
                self.model.ame.set_validation_trust(0.0)
            return False, {"reason":"no_validation_cache"}

        def _score_label_numpy(score: torch.Tensor, label: torch.Tensor):
            s = score.detach().reshape(-1).float().cpu().numpy().astype(np.float64, copy=False)
            y = (label.detach().reshape(-1).float().cpu().numpy() > 0.5).astype(np.int64)
            finite = np.isfinite(s)
            return s[finite], y[finite]

        def exact_ap(score: torch.Tensor, label: torch.Tensor) -> float:
            s, y = _score_label_numpy(score, label)
            npos = int(y.sum())
            if npos <= 0:
                return 0.0
            order = np.argsort(-s, kind="mergesort")
            yy = y[order]
            tp = np.cumsum(yy)
            precision = tp / np.arange(1, yy.size + 1, dtype=np.float64)
            return float(precision[yy == 1].mean())

        def exact_auc(score: torch.Tensor, label: torch.Tensor) -> float:
            s, y = _score_label_numpy(score, label)
            npos = int(y.sum()); nneg = int(y.size - npos)
            if npos <= 0 or nneg <= 0:
                return 0.5
            order = np.argsort(s, kind="mergesort")
            sorted_s = s[order]
            ranks = np.empty_like(s, dtype=np.float64)
            i = 0
            while i < sorted_s.size:
                j = i + 1
                while j < sorted_s.size and sorted_s[j] == sorted_s[i]:
                    j += 1
                ranks[order[i:j]] = 0.5 * ((i + 1) + j)
                i = j
            pos_rank_sum = float(ranks[y == 1].sum())
            return float((pos_rank_sum - npos * (npos + 1) / 2.0) / (npos * nneg))

        def simple_score(view, mode):
            use_rank = mode.startswith("rank_")
            if use_rank and "rank_bounded_evidence" in view:
                base_ev = view["rank_bounded_evidence"]
                base_up = view.get("rank_bounded_upper", base_ev)
                base_lo = view.get("rank_bounded_lower", base_ev)
                mode = mode[len("rank_"):]
            else:
                base_ev, base_up, base_lo = view["evidence"], view["upper"], view["lower"]
            ev = self.model._production_directional_evidence(base_ev, base_up, base_lo)
            if mode == "mean":
                return ev.mean(dim=-1)
            if mode == "median":
                return ev.median(dim=-1).values
            if mode == "regularized_mean":
                rel = view["reliability_prior"].clamp_min(1e-5).pow(float(self.model.ame.reliability_gamma))
                rel = rel / rel.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                rho = min(max(float(self.model.ame.regularized_mean_rho), 0.0), 1.0)
                w = (1.0-rho)/float(max(1, ev.size(-1))) + rho*rel
                return (0.50*ev.mean(dim=-1) + 0.50*(ev*w).sum(dim=-1)).clamp(0.0,1.0)
            if mode == "top2mean":
                return ev.topk(k=2, dim=-1).values.mean(dim=-1)
            if mode == "reliability_top2":
                rel = view["reliability_prior"].clamp_min(1e-5)
                idx = (ev * rel).topk(k=2, dim=-1).indices
                top_ev = ev.gather(-1, idx)
                top_rel = rel.gather(-1, idx)
                top_rel = top_rel / top_rel.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                return (top_ev * top_rel).sum(dim=-1)
            if mode.startswith("single_"):
                idx = int(mode.split("_", 1)[1])
                return ev[..., idx]
            raise ValueError(mode)

        original_trust = float(self.model.ame.validation_trust)

        def production_static_score(view):
            if str(self.cfg.get("production_calibration_mode", "probability")).lower() == "rank_bounded" and "rank_bounded_evidence" in view:
                base_ev = view["rank_bounded_evidence"]
                base_up = view.get("rank_bounded_upper", base_ev)
                base_lo = view.get("rank_bounded_lower", base_ev)
            else:
                base_ev, base_up, base_lo = view["evidence"], view["upper"], view["lower"]
            ev = self.model._production_directional_evidence(base_ev, base_up, base_lo)
            return self.model._production_static_fusion(ev, view["reliability_prior"])

        def evaluate(mode, records=None):
            per_auc, per_ap, per_rauc, per_rap, conf = [], [], [], [], []
            source_records = self.ame_val_cache if records is None else records
            for rec_cpu in source_records:
                rec = self._stage_b_cache_to_device(rec_cpu)
                if mode == "static":
                    clean_score = production_static_score(rec["clean"])
                    syn_score = production_static_score(rec["syn"])
                elif mode == "learned":
                    self.model.ame.set_validation_trust(1.0)
                    clean = self.model._ame_forward_cached(rec["clean"])
                    syn = self.model._ame_forward_cached(rec["syn"])
                    clean_score, syn_score = clean["anomaly_score"], syn["anomaly_score"]
                    conf.append(float(syn.get("ame_route_confidence", syn_score.new_tensor(0.0)).mean()))
                else:
                    clean_score = simple_score(rec["clean"], mode)
                    syn_score = simple_score(rec["syn"], mode)
                target = (rec["target_syn"] > 0.5).float()
                scores = torch.cat([clean_score, syn_score], dim=0)
                labels = torch.cat([torch.zeros_like(target), target], dim=0)
                per_auc.append(exact_auc(scores, labels))
                per_ap.append(exact_ap(scores, labels))
                rauc_vals, rap_vals = [], []
                hard = rec["mask"] > 0.5
                for radius in self.model.range_ap_radii:
                    if int(radius) <= 0:
                        ranged = hard.float()
                    else:
                        r = int(radius)
                        ranged = torch.nn.functional.max_pool1d(
                            hard.float().unsqueeze(1), kernel_size=2*r+1, stride=1, padding=r
                        ).squeeze(1)
                    labels_r = torch.cat([torch.zeros_like(ranged), ranged], dim=0)
                    rauc_vals.append(exact_auc(scores, labels_r))
                    rap_vals.append(exact_ap(scores, labels_r))
                per_rauc.append(float(np.mean(rauc_vals)) if rauc_vals else per_auc[-1])
                per_rap.append(float(np.mean(rap_vals)) if rap_vals else per_ap[-1])

            w_auc=float(self.cfg.get("stage_c_validation_auc_weight",0.20))
            w_ap=float(self.cfg.get("stage_c_validation_ap_weight",0.30))
            w_rauc=float(self.cfg.get("stage_c_validation_range_auc_weight",0.20))
            w_rap=float(self.cfg.get("stage_c_validation_range_ap_weight",0.30))
            wsum=max(w_auc+w_ap+w_rauc+w_rap,1e-8)
            w_auc,w_ap,w_rauc,w_rap=[v/wsum for v in (w_auc,w_ap,w_rauc,w_rap)]
            per_comb=[float(w_auc*a+w_ap*p+w_rauc*ra+w_rap*rp) for a,p,ra,rp in zip(per_auc,per_ap,per_rauc,per_rap)]
            return {
                "auc": float(np.mean(per_auc)),
                "ap": float(np.mean(per_ap)),
                "range_auc": float(np.mean(per_rauc)),
                "range_ap": float(np.mean(per_rap)),
                "combined": float(np.mean(per_comb)),
                "route_conf": float(np.mean(conf)) if conf else float("nan"),
                "per_record_combined": per_comb,
            }

        baseline_modes = ["static"]
        if bool(self.cfg.get("stage_c_compare_simple_baselines", True)):
            baseline_modes += [
                "mean", "median", "regularized_mean", "top2mean", "reliability_top2",
                "rank_mean", "rank_median", "rank_regularized_mean",
            ]
        if bool(self.cfg.get("stage_c_compare_single_evidence", True)):
            baseline_modes += [f"single_{i}" for i in range(6)]
        baselines = {mode: evaluate(mode) for mode in baseline_modes}
        candidate = evaluate("learned")
        best_name = max(baselines, key=lambda k: baselines[k]["combined"])
        best = baselines[best_name]
        min_gain = float(self.cfg.get("stage_c_validation_min_gain", 0.0))
        min_win = float(self.cfg.get("stage_c_validation_min_win_rate", 0.60))
        tol = max(0.0, float(self.cfg.get("stage_c_validation_metric_tolerance", 0.003)))
        cand_rec = np.asarray(candidate["per_record_combined"], dtype=np.float64)
        base_rec = np.asarray(best["per_record_combined"], dtype=np.float64)
        win_rate = float(np.mean(cand_rec > base_rec)) if cand_rec.size and cand_rec.size == base_rec.size else 0.0
        passed = bool(
            candidate["auc"] >= best["auc"] - tol
            and candidate["ap"] >= best["ap"] - tol
            and candidate["range_auc"] >= best["range_auc"] - tol
            and candidate["range_ap"] >= best["range_ap"] - tol
            and candidate["combined"] >= best["combined"] + min_gain
            and win_rate >= min_win
        )
        source_reports = {}
        if bool(self.cfg.get("ame_independent_validation_enabled", True)):
            groups = {}
            for rec in self.ame_val_cache:
                groups.setdefault(str(rec.get("validation_source", "unknown")), []).append(rec)
            for source, records in sorted(groups.items()):
                if not source.startswith("independent_"):
                    continue
                sb = {mode: evaluate(mode, records=records) for mode in baseline_modes}
                sc = evaluate("learned", records=records)
                sbest_name = max(sb, key=lambda k: sb[k]["combined"])
                sbest = sb[sbest_name]
                ca = np.asarray(sc["per_record_combined"], dtype=np.float64)
                ba = np.asarray(sbest["per_record_combined"], dtype=np.float64)
                sw = float(np.mean(ca > ba)) if ca.size and ca.size == ba.size else 0.0
                spass = bool(
                    sc["auc"] >= sbest["auc"] - tol
                    and sc["ap"] >= sbest["ap"] - tol
                    and sc["range_auc"] >= sbest["range_auc"] - tol
                    and sc["range_ap"] >= sbest["range_ap"] - tol
                    and sc["combined"] >= sbest["combined"] + min_gain
                    and sw >= min_win
                )
                source_reports[source] = {
                    "pass": spass, "best_baseline": sbest_name, "baselines": sb,
                    "candidate": sc, "win_rate": sw,
                }
            if source_reports:
                passed = bool(passed and all(v["pass"] for v in source_reports.values()))
        report = {
            "pass": passed, "best_baseline": best_name, "baselines": baselines,
            "candidate": candidate, "win_rate": win_rate,
            "independent_sources": source_reports,
            "min_gain": min_gain, "min_win_rate": min_win,
            "production_enabled": bool(self.cfg.get("ame_production_enabled", False)),
        }

        if commit:
            fixed_mode = {"static": self.model.production_fusion_mode, "rank_mean": "mean", "rank_median": "median", "rank_regularized_mean": "rank_regularized_mean"}.get(best_name, best_name)
            if fixed_mode in {"mean", "median", "regularized_mean", "rank_regularized_mean", "top2mean", "reliability_top2", "canonical", "huber", "canonical_specialist"} or fixed_mode.startswith("single_"):
                self.model.production_fusion_mode = fixed_mode
                self.cfg["production_fusion_mode"] = fixed_mode
                report["selected_production_fusion"] = fixed_mode
            if passed:
                trust = float(self.cfg.get("stage_c_validation_trust_on_pass", 1.0))
                if not bool(self.cfg.get("ame_production_enabled", False)):
                    trust = 0.0
                    report["audit_pass_but_production_disabled"] = True
                self.model.ame.set_validation_trust(trust)
            elif self.stage_c_best_state is not None and self.stage_c_best_report is not None:
                self.model.ame.load_state_dict(
                    {k: v.to(self.device) for k, v in self.stage_c_best_state.items()}, strict=True
                )
                trust = float(self.cfg.get("stage_c_validation_trust_on_pass", 1.0))
                if not bool(self.cfg.get("ame_production_enabled", False)):
                    trust = 0.0
                self.model.ame.set_validation_trust(trust)
                report["restored_best_validated_state"] = True
                report["pass"] = True
                passed = True
            else:
                if self.stage_c_pre_state is not None:
                    self.model.ame.load_state_dict(
                        {k:v.to(self.device) for k,v in self.stage_c_pre_state.items()}, strict=True
                    )
                self.model.ame.set_validation_trust(0.0)
            report["trust"] = float(self.model.ame.validation_trust)
            self.stage_c_validation_report = report
            path=os.path.join(self.output_dir,"stage_c_validation_v22_balanced.json")
            with open(path+".tmp","w",encoding="utf-8") as f: json.dump(report,f,indent=2)
            os.replace(path+".tmp",path)
        else:
            self.model.ame.set_validation_trust(original_trust)

        action = "PASS" if passed else ("ROLLBACK" if commit else "PROBE_FAIL")
        print(
            f"[StageCValidation] best={best_name} base={best['auc']:.4f}/{best['ap']:.4f}/{best['range_auc']:.4f}/{best['range_ap']:.4f} "
            f"candidate={candidate['auc']:.4f}/{candidate['ap']:.4f}/{candidate['range_auc']:.4f}/{candidate['range_ap']:.4f} "
            f"win={win_rate:.3f}/{min_win:.3f} status={action} "
            f"trust={float(self.model.ame.validation_trust):.2f}"
        )
        if commit and not passed:
            self._quality_notice(
                "stage_c.validation", "DEGRADED",
                "learned AME did not beat the strongest held-out synthetic baseline",
                ["ROLLBACK_AME", "SET_VALIDATION_TRUST_0", "USE_TRUE_STATIC_BASELINE", "CONTINUE_FINAL_EVALUATION"],
                best_baseline=best_name, baseline_ap=best["ap"], candidate_ap=candidate["ap"],
                baseline_range_ap=best["range_ap"], candidate_range_ap=candidate["range_ap"],
                win_rate=win_rate,
            )
        return passed, report
