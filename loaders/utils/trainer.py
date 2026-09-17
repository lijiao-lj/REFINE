"""M3T-HG V25.7 trainer: gradient-routed causal HG prediction + contextual bandit.

Stages:
  A) L_normal only (strict one-step causal normal forecasting)
  B) L_normal + L_boundary + L_rank using bandit-scheduled distribution-preserving relation operators

No synthetic teacher, no prototype memory, no local Riemannian geometry, and no
periodic geometry refit. The contextual bandit is an algebraic operator scheduler only:
no policy/value loss and no extra forward. The Stage-B score coordinate is fixed.
"""
from __future__ import annotations

import json
import math
import os
import random
from typing import Dict, List, Optional

import numpy as np
import torch

from .dataflow import EntitySpec, EntityLoaderPool, resolve_entity_specs, _model_input
from .model_config import DATASET_RUNTIME
from .metrics_scoring import fit_conformal_threshold, evaluate_scores, evidence_diagnostics
from models.anomaly_model import V25ThreeLossModel, EVIDENCE_NAMES, MODEL_BUILD_TAG

RUNTIME_BUILD_TAG = "M3T_HG_V25_7_GRADIENT_ROUTED_HG_3LOSS_RUNTIME_20260826"
STRICT_PROTOCOL_VERSION = "train-normal-v25.7-gradient-routed-hg-three-loss"


class ContextualOperatorBandit:
    """Algebraic contextual bandit for anomaly-operator scheduling.

    There is no policy/value neural network and no additional optimisation loss.
    One ridge-regression system is maintained per anomaly operator, and actions are
    selected with linear-UCB plus light stochastic exploration.
    """

    def __init__(self, num_actions: int, cfg: Dict):
        self.num_actions = int(num_actions)
        self.context_dim = 6  # bias + 3 evidences + temporal/channel HG concentration
        ridge = max(float(cfg.get("bandit_ridge", 1.0)), 1e-6)
        eye = np.eye(self.context_dim, dtype=np.float64) * ridge
        self.A = np.repeat(eye[None, :, :], self.num_actions, axis=0)
        self.b = np.zeros((self.num_actions, self.context_dim), dtype=np.float64)
        self.counts = np.zeros(self.num_actions, dtype=np.int64)
        self.reward_ema = np.zeros(self.num_actions, dtype=np.float64)
        self.total_samples = 0
        self.ucb_alpha = max(float(cfg.get("bandit_ucb_alpha", 0.55)), 0.0)
        self.temperature = max(float(cfg.get("bandit_temperature", 0.35)), 1e-3)
        self.epsilon = min(max(float(cfg.get("bandit_epsilon", 0.08)), 0.0), 1.0)
        self.warmup_samples = max(int(cfg.get("bandit_warmup_samples", 384)), 0)

    @staticmethod
    def _categorical(probs: np.ndarray, rng: random.Random) -> int:
        u = rng.random(); acc = 0.0
        for i, p in enumerate(probs.tolist()):
            acc += float(p)
            if u <= acc:
                return int(i)
        return int(len(probs) - 1)

    def select(self, context: np.ndarray, prior_ids: List[int], rng: random.Random) -> np.ndarray:
        x = np.asarray(context, dtype=np.float64).reshape(-1, self.context_dim)
        prior = [int(v) for v in prior_ids if 0 <= int(v) < self.num_actions] or list(range(self.num_actions))
        actions = np.empty(x.shape[0], dtype=np.int64)
        if self.total_samples < self.warmup_samples:
            for i in range(x.shape[0]):
                actions[i] = int(rng.choice(prior))
            return actions

        invA = np.empty_like(self.A); theta = np.empty_like(self.b)
        for a in range(self.num_actions):
            invA[a] = np.linalg.inv(self.A[a])
            theta[a] = invA[a] @ self.b[a]
        mean = x @ theta.T
        bonus = np.empty_like(mean)
        for a in range(self.num_actions):
            xa = x @ invA[a]
            bonus[:, a] = self.ucb_alpha * np.sqrt(np.maximum((xa * x).sum(axis=1), 0.0))
        logits = mean + bonus
        # The configured operator pool is also an allow-list. This is essential
        # for valid leave-one-operator-out ablations: UCB exploitation must never
        # resurrect an operator that was removed from operator_sampling_ids.
        allowed = sorted(set(prior))

        for i in range(x.shape[0]):
            if rng.random() < self.epsilon:
                actions[i] = int(rng.choice(prior)); continue
            z = logits[i, allowed] / self.temperature
            z = z - np.max(z)
            probs = np.exp(np.clip(z, -40.0, 40.0))
            probs = probs / max(float(probs.sum()), 1e-12)
            local = self._categorical(probs, rng)
            actions[i] = int(allowed[local])
        return actions

    def update(self, context: np.ndarray, actions: np.ndarray, rewards: np.ndarray):
        x = np.asarray(context, dtype=np.float64).reshape(-1, self.context_dim)
        a = np.asarray(actions, dtype=np.int64).reshape(-1)
        r = np.clip(np.asarray(rewards, dtype=np.float64).reshape(-1), 0.0, 1.0)
        if not (x.shape[0] == a.size == r.size):
            raise ValueError("bandit context/action/reward batch mismatch")
        for xi, ai, ri in zip(x, a, r):
            if ai < 0 or ai >= self.num_actions:
                continue
            self.A[ai] += np.outer(xi, xi)
            self.b[ai] += float(ri) * xi
            self.counts[ai] += 1
            n = int(self.counts[ai]); rate = min(0.10, 1.0 / max(1, n))
            self.reward_ema[ai] = (1.0 - rate) * self.reward_ema[ai] + rate * float(ri)
            self.total_samples += 1

    def state_dict(self):
        return {
            "A": self.A.copy(), "b": self.b.copy(), "counts": self.counts.copy(),
            "reward_ema": self.reward_ema.copy(), "total_samples": int(self.total_samples),
        }

    def load_state_dict(self, state):
        if not state:
            return
        A = np.asarray(state.get("A", self.A), dtype=np.float64)
        b = np.asarray(state.get("b", self.b), dtype=np.float64)
        counts = np.asarray(state.get("counts", self.counts), dtype=np.int64)
        reward_ema = np.asarray(state.get("reward_ema", self.reward_ema), dtype=np.float64)
        if A.shape == self.A.shape and b.shape == self.b.shape:
            self.A = A.copy(); self.b = b.copy()
        if counts.shape == self.counts.shape:
            self.counts = counts.copy()
        if reward_ema.shape == self.reward_ema.shape:
            self.reward_ema = reward_ema.copy()
        self.total_samples = int(state.get("total_samples", int(self.counts.sum())))


class V25Trainer:
    """Compatibility trainer name retained for the existing main entry point."""

    def __init__(
        self,
        model: V25ThreeLossModel,
        cfg: Dict,
        specs: List[EntitySpec],
        device="cpu",
        output_dir="./training_v25_7",
        seed: int = 0,
        dataset_root: str = "./dataset",
    ):
        self.cfg = dict(cfg)
        self.specs = list(specs)
        self.device = torch.device(device)
        self.output_dir = os.path.abspath(os.path.expanduser(str(output_dir)))
        os.makedirs(self.output_dir, exist_ok=True)
        self.dataset_root = str(dataset_root)
        self.seed = int(seed)
        self.rng = random.Random(seed)

        for spec in self.specs:
            model.ensure_entity(spec.key, dataset_id=spec.dataset_id)
        self.model = model.to(self.device)
        self.pool = EntityLoaderPool(
            self.specs,
            cache_size=int(cfg.get("loader_cache_size", min(max(8, len(specs)), 24))),
            dataset_root=self.dataset_root,
            window_size=int(cfg["window_size"]),
        )
        self.thresholds: Dict[str, Dict] = {}
        self.resume_epoch = 0
        self.operator_bandits: Dict[str, ContextualOperatorBandit] = {}
        self.bandit_enabled = bool(cfg.get("bandit_enabled", True))
        self.gradient_routing_enabled = bool(cfg.get("gradient_routing_enabled", True))
        self.use_frozen_topology = bool(cfg.get("use_frozen_topology", True))
        self.use_temporal_relation_evidence = bool(cfg.get("use_temporal_relation_evidence", True))
        self.use_channel_relation_evidence = bool(cfg.get("use_channel_relation_evidence", True))
        self.relation_geometry_enabled = self.use_temporal_relation_evidence or self.use_channel_relation_evidence
        normal_params = list(self.model.normal_parameters())
        hg_params = list(self.model.entity_adapter_parameters())
        self._normal_params = normal_params
        self._hg_params = hg_params
        normal_ids = {id(p) for p in normal_params}
        hg_ids = {id(p) for p in hg_params}
        other = [p for p in self.model.parameters() if id(p) not in normal_ids and id(p) not in hg_ids]
        if other:
            # Defensive: all trainable tensors must have an explicit gradient route.
            hg_params.extend(other)
        self._hg_params = hg_params
        self.optimizer = torch.optim.AdamW([
            {"params": normal_params, "lr": float(cfg["lr"]),
             "weight_decay": float(cfg.get("weight_decay", 1e-4)), "route": "normal"},
            {"params": hg_params, "lr": float(cfg["lr"]),
             "weight_decay": 0.0, "route": "hg_adapter"},
        ])

    # ------------------------------------------------------------------
    # Stage and optimisation
    # ------------------------------------------------------------------
    def _stage_a_epochs(self):
        epochs = int(self.cfg["epochs"])
        return max(1, min(epochs - 1 if epochs > 1 else 1,
                          int(round(epochs * float(self.cfg.get("stage_a_fraction", 0.50))))))

    def _stage(self, epoch: int):
        return "A" if int(epoch) < self._stage_a_epochs() else "B"

    def _steps(self, stage: str):
        key = "stage_a_steps_per_epoch" if stage == "A" else "stage_b_steps_per_epoch"
        return int(self.cfg.get(key, 0) or self.cfg.get("steps_per_epoch", 180))

    @staticmethod
    def _metric_window_size(spec: EntitySpec) -> int:
        # VUS is an evaluation definition, not a model hyperparameter.  Keep it
        # fixed at the dataset reference window so a model window_size sweep does
        # not silently change the metric itself.
        return int(DATASET_RUNTIME[spec.dataset]["window_size"])

    @staticmethod
    def _grad_l2(parameters) -> float:
        total = 0.0
        for p in parameters:
            if p.grad is None:
                continue
            g = p.grad.detach().float()
            total += float(torch.sum(g * g).item())
        return float(math.sqrt(max(total, 0.0)))

    def _set_stage_lr(self, stage: str):
        base = float(self.cfg["lr"])
        if stage == "A":
            normal_ratio = 1.0
            hg_ratio = 0.0
        else:
            normal_ratio = float(self.cfg.get("stage_b_backbone_lr_ratio", 0.05))
            hg_ratio = float(self.cfg.get("stage_b_hg_adapter_lr_ratio", 1.0))
        for group in self.optimizer.param_groups:
            route = str(group.get("route", "normal"))
            group["lr"] = base * (hg_ratio if route == "hg_adapter" else normal_ratio)

    def _get_bandit(self, spec: EntitySpec) -> ContextualOperatorBandit:
        # Share one scheduler across entities from the same dataset; the context
        # itself contains entity-specific HG concentration/evidence information.
        key = str(spec.dataset)
        if key not in self.operator_bandits:
            self.operator_bandits[key] = ContextualOperatorBandit(len(self.model.OPERATOR_NAMES), self.cfg)
        return self.operator_bandits[key]

    @torch.no_grad()
    def _bandit_context(self, clean_out: Dict[str, torch.Tensor]) -> np.ndarray:
        ev = clean_out["evidence"].detach()  # [B,T,3], already normal-calibrated in Stage B
        tm = clean_out["causal_target_mask"].any(dim=-1).to(ev.dtype)
        den = tm.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean_ev = (ev * tm.unsqueeze(-1)).sum(dim=1) / den
        # No z ceiling in V25.7. A bounded monotone transform is used only for
        # the bandit context, never for the anomaly score.
        mean_ev = mean_ev.clamp_min(0.0) / (1.0 + mean_ev.clamp_min(0.0))

        pt = clean_out["temporal_causal_P"].detach()
        pc = clean_out["channel_neighbour_P"].detach()
        temporal_conc = pt.max(dim=-1).values.mean(dim=-1, keepdim=True).clamp(0.0, 1.0)
        channel_conc = pc.max(dim=-1).values.mean(dim=-1, keepdim=True).clamp(0.0, 1.0)
        one = torch.ones((ev.size(0), 1), device=ev.device, dtype=ev.dtype)
        ctx = torch.cat([one, mean_ev, temporal_conc, channel_conc], dim=-1)
        return ctx.float().cpu().numpy().astype(np.float64, copy=False)

    @torch.no_grad()
    def _bandit_reward(self, clean_out: Dict[str, torch.Tensor], syn_out: Dict[str, torch.Tensor],
                       syn_spec: Dict[str, torch.Tensor]) -> np.ndarray:
        """Reward hard-but-visible relation violations, not simply large anomalies."""
        tm = syn_spec["time_mask"].to(clean_out["evidence"].dtype)
        den = tm.sum(dim=1).clamp_min(1.0)

        # Reward only the HG branch that the chosen operator is supposed to violate.
        op_ids = syn_spec["operator_id"].long()
        rel_idx = torch.where(op_ids <= 2, torch.ones_like(op_ids), torch.full_like(op_ids, 2))
        gather_idx = rel_idx[:, None, None].expand(-1, clean_out["evidence"].size(1), 1)
        clean_rel = torch.gather(clean_out["evidence"], dim=-1, index=gather_idx).squeeze(-1)
        syn_rel = torch.gather(syn_out["evidence"], dim=-1, index=gather_idx).squeeze(-1)
        hg_gain = ((syn_rel - clean_rel) * tm).sum(dim=1) / den
        clean_level = (clean_rel * tm).sum(dim=1) / den

        # Highest reward = difficult but visible HG violation near the target gap,
        # while keeping the corresponding normal evidence small. This avoids
        # rewarding huge easy corruptions and directly penalises normal-score drift.
        target = float(self.cfg.get("bandit_target_gap", 0.65))
        target_scale = max(float(self.cfg.get("bandit_target_scale", 0.50)), 1e-4)
        normal_scale = max(float(self.cfg.get("bandit_normal_drift_scale", 2.0)), 1e-4)
        hard_visible = torch.exp(-(hg_gain - target).abs() / target_scale)
        normal_stability = torch.exp(-clean_level.clamp_min(0.0) / normal_scale)
        reward = hard_visible * normal_stability
        return reward.clamp(0.0, 1.0).cpu().numpy().astype(np.float64, copy=False)

    def _select_bandit_actions(self, spec: EntitySpec, context: np.ndarray) -> np.ndarray:
        bandit = self._get_bandit(spec)
        return bandit.select(context, list(self.model.operator_sampling_ids), self.rng)

    def _update_bandit(self, spec: EntitySpec, context: np.ndarray, actions: np.ndarray, rewards: np.ndarray):
        self._get_bandit(spec).update(context, actions, rewards)

    def _bandit_state_dict(self):
        return {k: b.state_dict() for k, b in self.operator_bandits.items()}

    def _load_bandit_state_dict(self, state):
        for key, rec in (state or {}).items():
            bandit = ContextualOperatorBandit(len(self.model.OPERATOR_NAMES), self.cfg)
            bandit.load_state_dict(rec)
            self.operator_bandits[str(key)] = bandit

    def _print_bandit_summary(self):
        for ds, bandit in sorted(self.operator_bandits.items()):
            counts = ",".join(str(int(v)) for v in bandit.counts.tolist())
            rewards = ",".join(f"{float(v):.3f}" for v in bandit.reward_ema.tolist())
            print(f"[Bandit] dataset={ds} samples={bandit.total_samples} counts=[{counts}] reward_ema=[{rewards}]")

    def train(self):
        epochs = int(self.cfg["epochs"])
        start = max(0, min(int(self.resume_epoch), epochs))
        stage_a_epochs = self._stage_a_epochs()
        active = "+".join(self.model.active_evidence_names())
        if not self.relation_geometry_enabled:
            topology_mode = "none"
        elif self.use_frozen_topology:
            topology_mode = "invariant_train_normal"
        else:
            topology_mode = "query_adaptive"
        active_losses = ["L_N"]
        if float(self.model.lambda_boundary) != 0.0:
            active_losses.append("L_B")
        if float(self.model.lambda_rank) != 0.0:
            active_losses.append("L_R")
        print(
            f"[V25.7Train] epochs={epochs} stageA={stage_a_epochs} stageB={epochs-stage_a_epochs} "
            f"losses={'+'.join(active_losses)} evidence={active} topology={topology_mode} "
            f"adapter={self.model.entity_relation_adapter_enabled} "
            f"gradient_stop={self.gradient_routing_enabled} bandit={self.bandit_enabled}"
        )

        if not self.model.anchors_ready:
            self.fit_revin_statistics()
        if start >= stage_a_epochs and (not self.model.topology_ready or not self.model.calibration_ready):
            self.fit_runtime_statistics()

        previous_stage = self._stage(start - 1) if start > 0 else None
        history = []
        for epoch in range(start, epochs):
            stage = self._stage(epoch)
            if stage == "B" and previous_stage != "B":
                print("[StageBoundary] fitting one TRAIN-normal temporal/channel hypergraph + simple robust calibration")
                self.fit_runtime_statistics()
                self.fit_thresholds()
                self.save(os.path.join(self.output_dir, "v25_7_stage_a.pt"), epoch)

            self._set_stage_lr(stage)
            self.model.train()
            sums: Dict[str, float] = {}
            valid = 0
            steps = self._steps(stage)
            for _ in range(steps):
                spec, batch = self.pool.next_train_batch(self.rng)
                x = _model_input(batch, self.device)
                self.optimizer.zero_grad(set_to_none=True)

                # Stage A = one causal HG forward. Stage B = clean + analytical synthetic.
                clean = self.model(
                    x, spec.dataset_id, spec.key,
                    use_calibration=(stage == "B"),
                    use_topology_anchors=(stage == "B" and self.use_frozen_topology and self.relation_geometry_enabled),
                    # In Stage B the anomaly objectives see detached HG residual
                    # features, while L_normal still has its normal backbone graph.
                    detach_hg_features=(stage == "B" and self.gradient_routing_enabled),
                    backbone_no_grad=False,
                )
                bandit_reward_mean = None
                anomaly_objectives_active = (self.model.lambda_boundary != 0.0 or self.model.lambda_rank != 0.0)
                if stage == "A" or not anomaly_objectives_active:
                    syn = None
                    syn_spec = None
                else:
                    with torch.no_grad():
                        if self.bandit_enabled:
                            bandit_context = self._bandit_context(clean)
                            bandit_actions = self._select_bandit_actions(spec, bandit_context)
                            action_tensor = torch.as_tensor(bandit_actions, device=x.device, dtype=torch.long)
                            syn_spec = self.model.generate_synthetic(
                                x, spec.dataset_id, spec.key, mode="train", operator_ids=action_tensor
                            )
                        else:
                            bandit_context = None
                            bandit_actions = None
                            syn_spec = self.model.generate_synthetic(x, spec.dataset_id, spec.key, mode="train")
                    syn = self.model(
                        syn_spec["x"], spec.dataset_id, spec.key,
                        use_calibration=True, use_topology_anchors=(self.use_frozen_topology and self.relation_geometry_enabled),
                        detach_hg_features=self.gradient_routing_enabled,
                        backbone_no_grad=self.gradient_routing_enabled,
                    )
                    if self.bandit_enabled:
                        with torch.no_grad():
                            rewards = self._bandit_reward(clean, syn, syn_spec)
                            self._update_bandit(spec, bandit_context, bandit_actions, rewards)
                            bandit_reward_mean = float(np.mean(rewards)) if rewards.size else 0.0

                loss, diag = self.model.training_losses(x, clean, syn, syn_spec, stage)
                if bandit_reward_mean is not None:
                    diag = dict(diag)
                    diag["bandit_reward"] = loss.new_tensor(bandit_reward_mean)
                if not torch.isfinite(loss):
                    print(f"[NumericsSkip] epoch={epoch+1} stage={stage} entity={spec.key} nonfinite loss")
                    continue
                loss.backward()
                normal_grad_norm = self._grad_l2(self._normal_params)
                hg_adapter_grad_norm = self._grad_l2(self._hg_params)
                max_grad_norm = float(self.cfg.get("max_grad_norm", 1.0))
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_grad_norm
                )
                if not torch.isfinite(torch.as_tensor(grad_norm, device=self.device)):
                    self.optimizer.zero_grad(set_to_none=True)
                    print(f"[NumericsSkip] epoch={epoch+1} stage={stage} entity={spec.key} nonfinite grad")
                    continue
                self.optimizer.step()

                gnorm = float(torch.as_tensor(grad_norm).detach().cpu())
                sums["normal_grad_norm"] = sums.get("normal_grad_norm", 0.0) + normal_grad_norm
                sums["hg_adapter_grad_norm"] = sums.get("hg_adapter_grad_norm", 0.0) + hg_adapter_grad_norm
                sums["global_grad_norm"] = sums.get("global_grad_norm", 0.0) + gnorm
                sums["grad_clip_fraction"] = sums.get("grad_clip_fraction", 0.0) + float(gnorm > max_grad_norm)

                for k, v in diag.items():
                    if torch.is_tensor(v) and v.numel() == 1:
                        sums[k] = sums.get(k, 0.0) + float(v.detach())
                valid += 1

            if valid == 0:
                raise RuntimeError(f"epoch {epoch+1}: no valid optimisation steps")
            row = {k: v / valid for k, v in sums.items()}
            row.update({"epoch": epoch + 1, "stage": stage})
            history.append(row)
            print(
                f"[Epoch {epoch+1:03d}/{epochs} {stage}] "
                f"loss={row.get('loss', 0):.5f} "
                f"Lnormal={row.get('loss_normal', 0):.5f} "
                f"Lboundary={row.get('loss_boundary', 0):.5f} "
                f"Lrank={row.get('loss_rank', 0):.5f} "
                f"causal={row.get('causal_target_fraction', 0):.3f}"
                + (f" banditR={row.get('bandit_reward', 0):.3f}" if stage == "B" and self.bandit_enabled else "")
            )
            if stage == "B" and self.bandit_enabled and ((epoch + 1) == stage_a_epochs + 1 or (epoch + 1) % 5 == 0):
                self._print_bandit_summary()
            previous_stage = stage
            self.resume_epoch = epoch + 1

            if (epoch + 1) % 10 == 0:
                self.save(os.path.join(self.output_dir, "v25_7_last.pt"), epoch + 1)

        # Keep the Stage-A normal topology fixed. Only score centring/scale is
        # refreshed after Stage B so the ranking coordinate never changes topology.
        if self.use_frozen_topology and self.relation_geometry_enabled:
            print("[FinalCalibration] keeping Stage-A normal hypergraphs fixed; refreshing median/IQR score calibration only")
        else:
            print("[FinalCalibration] refreshing median/IQR score calibration; relational topology is not used by this variant")
        self.fit_score_calibration_only()
        self.fit_thresholds()
        final_path = os.path.join(self.output_dir, "v25_7_final.pt")
        self.save(final_path, epochs)
        with open(os.path.join(self.output_dir, "train_history_v25_7.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
        self._write_training_diagnostics(history)
        print(f"[TrainingComplete] checkpoint={final_path}")
        return history

    def _write_training_diagnostics(self, history: List[Dict]):
        stage_b = [r for r in history if str(r.get("stage", "")).upper() == "B"]
        keys = (
            "loss_normal", "loss_boundary", "loss_rank", "loss",
            "boundary_gap_mean", "boundary_target_mae", "rank_satisfaction",
            "normal_grad_norm", "hg_adapter_grad_norm", "global_grad_norm",
            "grad_clip_fraction", "bandit_reward",
        )
        stage_b_mean = {}
        for key in keys:
            vals = [float(r[key]) for r in stage_b if key in r and math.isfinite(float(r[key]))]
            if vals:
                stage_b_mean[key] = float(np.mean(vals))

        bandit = {}
        for ds, b in self.operator_bandits.items():
            counts = np.asarray(b.counts, dtype=np.float64)
            if counts.sum() > 0:
                probs = counts / counts.sum()
            else:
                prior = np.bincount(np.asarray(self.model.operator_sampling_ids, dtype=np.int64),
                                    minlength=len(self.model.OPERATOR_NAMES)).astype(np.float64)
                probs = prior / max(float(prior.sum()), 1.0)
            nz = probs[probs > 0]
            entropy = float(-(nz * np.log(nz)).sum()) if nz.size else 0.0
            max_entropy = math.log(max(1, len(probs)))
            bandit[str(ds)] = {
                "counts": [int(v) for v in counts.tolist()],
                "probabilities": [float(v) for v in probs.tolist()],
                "entropy": entropy,
                "entropy_normalized": float(entropy / max_entropy) if max_entropy > 0 else 0.0,
                "reward_ema": [float(v) for v in b.reward_ema.tolist()],
                "total_samples": int(b.total_samples),
            }

        entity_modulation = {}
        for spec in self.specs:
            token = self.model._entity_token(spec.key)
            if token not in self.model.entity_hg_logits:
                continue
            raw = (self.model.entity_hg_modulation_scale *
                   torch.tanh(self.model.entity_hg_logits[token].detach())).float().cpu().numpy()
            entity_modulation[spec.key] = {
                "effective_l2": float(np.sqrt(np.mean(raw * raw))),
                "effective_abs_mean": float(np.mean(np.abs(raw))),
            }

        payload = {
            "stage_b_mean": stage_b_mean,
            "bandit": bandit,
            "entity_modulation": entity_modulation,
        }
        with open(os.path.join(self.output_dir, "training_diagnostics_v25_7.json"), "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------
    # TRAIN-normal anchors and simple score calibration
    # ------------------------------------------------------------------
    @torch.no_grad()
    def fit_revin_statistics(self):
        max_batches = int(self.cfg.get("anchor_max_batches", 8))
        for spec in self.specs:
            loader = self.pool.get(spec, "train")
            chunks = []
            for ib, batch in enumerate(loader):
                if max_batches > 0 and ib >= max_batches:
                    break
                x = _model_input(batch, self.device).detach()
                chunks.append(x.reshape(-1, x.size(-1)).float().cpu())
            self.pool.release(spec, "train")
            if not chunks:
                raise RuntimeError(f"{spec.key}: insufficient TRAIN points for normal anchor")
            flat = torch.cat(chunks, dim=0)
            mean = flat.mean(dim=0)
            std = flat.std(dim=0, unbiased=False).clamp_min(1e-5)
            q25 = torch.quantile(flat, 0.25, dim=0)
            q75 = torch.quantile(flat, 0.75, dim=0)
            robust_scale = ((q75 - q25) / 1.349).clamp_min(1e-5)
            robust_scale = torch.maximum(robust_scale, 0.10 * std)
            self.model.fit_entity_revin(spec.key, mean, std, robust_scale)
            print(f"[NormalAnchor] {spec.key} points={flat.size(0)} channels={flat.size(1)}")

    @torch.no_grad()
    def _fit_topology_reference(self, spec: EntitySpec):
        loader = self.pool.get(spec, "train")
        max_batches = int(self.cfg.get("topology_reference_max_batches", 4))
        max_windows = int(self.cfg.get("topology_reference_max_windows", 192))
        temporal, channel = [], []
        count = 0
        self.model.eval()
        for ib, batch in enumerate(loader):
            if max_batches > 0 and ib >= max_batches:
                break
            x = _model_input(batch, self.device)
            out = self.model(x, spec.dataset_id, spec.key, use_calibration=False, use_topology_anchors=False)
            tp = out["temporal_current_P"].detach().cpu()
            cp = out["channel_current_P"].detach().cpu()
            if max_windows > 0 and count + tp.size(0) > max_windows:
                keep = max(0, max_windows - count)
                tp, cp = tp[:keep], cp[:keep]
            if tp.numel():
                temporal.append(tp); channel.append(cp); count += int(tp.size(0))
            if max_windows > 0 and count >= max_windows:
                break
        self.pool.release(spec, "train")
        if not temporal:
            raise RuntimeError(f"{spec.key}: no TRAIN topology windows")
        self.model.fit_entity_topology(spec.key, torch.cat(temporal, 0), torch.cat(channel, 0))
        print(f"[NormalHypergraph] {spec.key} windows={count} temporal=1 channel=1")

    @torch.no_grad()
    def _collect_raw_evidence(self, spec: EntitySpec, group: str = "score_fit"):
        loader = self.pool.get(spec, group)
        chunks = []
        max_batches = int(self.cfg.get("calibration_max_batches", 6))
        self.model.eval()
        for ib, batch in enumerate(loader):
            if max_batches > 0 and ib >= max_batches:
                break
            x = _model_input(batch, self.device)
            out = self.model(
                x, spec.dataset_id, spec.key, use_calibration=False,
                use_topology_anchors=(self.use_frozen_topology and self.relation_geometry_enabled),
            )
            chunks.append(out["raw_evidence"].detach().cpu())
        self.pool.release(spec, group)
        if not chunks:
            raise RuntimeError(f"{spec.key}: no {group} evidence windows")
        return torch.cat(chunks, dim=0)

    @torch.no_grad()
    def fit_runtime_statistics(self):
        # A frozen TRAIN-normal topology is needed only when relational geometry
        # participates in the progressive variant. Prediction-only Baseline skips
        # topology construction entirely.
        self.model.clear_geometry_calibration(keep_revin=True)
        if not self.model.anchors_ready:
            self.fit_revin_statistics()
        if self.use_frozen_topology and self.relation_geometry_enabled:
            for spec in self.specs:
                self._fit_topology_reference(spec)
        else:
            print("[NormalHypergraph] skipped (no active relational geometry or invariant topology disabled)")
        self.fit_score_calibration_only()

    @torch.no_grad()
    def fit_score_calibration_only(self):
        # Preserve Stage-A topology when required; refresh per-evidence median/IQR.
        self.model.clear_score_calibration()
        if self.use_frozen_topology and self.relation_geometry_enabled and not self.model.topology_ready:
            raise RuntimeError("normal hypergraph missing before score calibration")
        for spec in self.specs:
            raw = self._collect_raw_evidence(spec, "score_fit")
            self.model.fit_entity_calibration(spec.key, raw)
            topo = "fixed" if (self.use_frozen_topology and self.relation_geometry_enabled) else "not-used"
            print(f"[SimpleCalibration] {spec.key} points={raw.shape[0] * raw.shape[1]} evidences=3 topology={topo}")

    # ------------------------------------------------------------------
    # Scoring and thresholding
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _score_loader(self, spec: EntitySpec, group: str):
        loader = self.pool.get(spec, group)
        self.model.eval()
        edge_floor = float(np.clip(self.cfg.get("point_aggregation_edge_floor", 0.05), 0.0, 0.5))
        score_sum = np.zeros((0,), dtype=np.float64)
        score_wsum = np.zeros((0,), dtype=np.float64)
        score_cnt = np.zeros((0,), dtype=np.int32)
        raw_sum = np.zeros((0, len(EVIDENCE_NAMES)), dtype=np.float64)
        ev_sum = np.zeros((0, len(EVIDENCE_NAMES)), dtype=np.float64)
        wt_sum = np.zeros((0, len(EVIDENCE_NAMES)), dtype=np.float64)

        def ensure(n):
            nonlocal score_sum, score_wsum, score_cnt, raw_sum, ev_sum, wt_sum
            old = score_sum.size
            if n <= old:
                return
            grow = n - old
            score_sum = np.pad(score_sum, (0, grow)); score_wsum = np.pad(score_wsum, (0, grow)); score_cnt = np.pad(score_cnt, (0, grow))
            raw_sum = np.pad(raw_sum, ((0, grow), (0, 0))); ev_sum = np.pad(ev_sum, ((0, grow), (0, 0))); wt_sum = np.pad(wt_sum, ((0, grow), (0, 0)))

        seen = 0
        for batch in loader:
            x = _model_input(batch, self.device)
            out = self.model(
                x, spec.dataset_id, spec.key, use_calibration=True,
                use_topology_anchors=(self.use_frozen_topology and self.relation_geometry_enabled),
            )
            sw = out["anomaly_score"].detach().cpu().numpy().astype(np.float32, copy=False)
            rw = out["raw_evidence"].detach().cpu().numpy().astype(np.float32, copy=False)
            ew = out["evidence"].detach().cpu().numpy().astype(np.float32, copy=False)
            ww = out["evidence_weight"].detach().cpu().numpy().astype(np.float32, copy=False)
            starts = torch.as_tensor(batch["window_start"]).cpu().numpy().astype(np.int64).reshape(-1)
            valids = torch.as_tensor(batch["valid_length"]).cpu().numpy().astype(np.int64).reshape(-1)
            if starts.size == 0:
                continue
            ensure(int(np.max(starts + valids)))
            for j in range(sw.shape[1]):
                keep = valids > j
                if not np.any(keep):
                    break
                pts = starts[keep] + j
                vlen = valids[keep].astype(np.float64)
                phase = np.pi * float(j + 1) / (vlen + 1.0)
                cw = edge_floor + (1.0 - edge_floor) * np.sin(phase) ** 2
                score_sum[pts] += cw * sw[keep, j]; score_wsum[pts] += cw; score_cnt[pts] += 1
                raw_sum[pts] += cw[:, None] * rw[keep, j]; ev_sum[pts] += cw[:, None] * ew[keep, j]; wt_sum[pts] += cw[:, None] * ww[keep, j]
            seen += sw.shape[0]
        self.pool.release(spec, group)
        if seen == 0:
            raise RuntimeError(f"{spec.key}: empty {group} loader")
        valid_point = score_cnt > 0
        covered = np.where(valid_point)[0]
        if covered.size == 0:
            raise RuntimeError(f"{spec.key}: no covered points in {group}")
        last = int(covered[-1]) + 1
        if not np.all(valid_point[:last]):
            raise RuntimeError(f"{spec.key}: internal point-coverage holes in {group}")
        score_sum, score_wsum = score_sum[:last], score_wsum[:last]
        raw_sum, ev_sum, wt_sum = raw_sum[:last], ev_sum[:last], wt_sum[:last]
        den = np.maximum(score_wsum, 1e-12)
        return {
            "scores": (score_sum / den).astype(np.float32).reshape(-1),
            "raw_evidence": (raw_sum / den[:, None]).astype(np.float32),
            "evidence": (ev_sum / den[:, None]).astype(np.float32),
            "evidence_weight": (wt_sum / den[:, None]).astype(np.float32),
        }

    @torch.no_grad()
    def fit_thresholds(self):
        alpha = float(self.cfg.get("conformal_alpha_default", 0.02))
        self.thresholds = {}
        for spec in self.specs:
            out = self._score_loader(spec, "conformal")
            cal = fit_conformal_threshold(out["scores"], alpha=alpha)
            self.thresholds[spec.key] = cal
            print(f"[Conformal] {spec.key} alpha={alpha:.4f} n={cal.get('n',0)} threshold={cal['threshold']:.6f}")

    def recalibrate_for_inference(self):
        # Checkpoint topology is intentionally retained.
        self.fit_score_calibration_only(); self.fit_thresholds()
        path = os.path.join(self.output_dir, "v25_7_recalibrated.pt")
        self.save(path, self.resume_epoch)
        return path

    # ------------------------------------------------------------------
    # Evaluation: labels remain inaccessible until scores are frozen.
    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate(self, only: Optional[List[str]] = None):
        from loaders.load import load_test_labels_after_inference
        if self.use_frozen_topology and self.relation_geometry_enabled and not self.model.topology_ready:
            raise RuntimeError("normal hypergraph missing; train or recalibrate first")
        if not self.model.calibration_ready:
            raise RuntimeError("score calibration missing; train or recalibrate first")
        if not self.thresholds:
            raise RuntimeError("conformal thresholds missing; train or recalibrate first")
        wanted = set(only or []); rows = []
        for spec in self.specs:
            if wanted and spec.key not in wanted and spec.entity not in wanted:
                continue
            outputs = self._score_loader(spec, "test_all")
            threshold = float(self.thresholds[spec.key]["threshold"])
            pred = (outputs["scores"] >= threshold).astype(np.int64)
            frozen_path = os.path.join(self.output_dir, f"frozen_{spec.dataset}_{spec.entity.replace('/', '_')}_v25_7.npz")
            np.savez_compressed(
                frozen_path,
                scores=outputs["scores"].astype(np.float32),
                predictions=pred.astype(np.int8),
                threshold=np.asarray([threshold], dtype=np.float32),
                evidence=outputs["evidence"].astype(np.float32),
                raw_evidence=outputs["raw_evidence"].astype(np.float32),
            )
            print(f"[PredictionFrozen] {spec.key} path={frozen_path}")

            label_map = load_test_labels_after_inference(dataset=spec.dataset, entities=[spec.entity], downsampling=1, root_dir=self.dataset_root)
            labels = np.asarray(label_map[spec.entity], dtype=np.int64).reshape(-1)
            if labels.size != outputs["scores"].size:
                raise RuntimeError(f"{spec.key}: score/label length mismatch scores={outputs['scores'].size} labels={labels.size}")
            metrics = evaluate_scores(outputs["scores"], labels, threshold, window_size=self._metric_window_size(spec), predictions=pred)
            # Attribution is evaluation-only diagnostics. Test labels never influence
            # training, topology, calibration, or the frozen prediction file.
            point_ev = np.asarray(outputs["evidence"], dtype=np.float64)
            extended = np.column_stack([
                point_ev,
                point_ev.mean(axis=1),
                point_ev.max(axis=1),
            ])
            diag_names = tuple(EVIDENCE_NAMES) + ("final_mean", "max_diagnostic")
            ev_diag = evidence_diagnostics(extended, labels, names=diag_names, window_size=self._metric_window_size(spec), compute_vus=True)
            row = {"dataset": spec.dataset, "entity": spec.entity, **metrics, "evidence": ev_diag}; rows.append(row)
            print(f"[Eval] {spec.key} ROC={metrics.get('roc_auc', float('nan')):.4f} PR={metrics.get('pr_auc', float('nan')):.4f} VUS-ROC={metrics.get('vus_roc', float('nan')):.4f} VUS-PR={metrics.get('vus_pr', float('nan')):.4f}")
            for name in diag_names:
                d = ev_diag.get(name, {})
                print(f"[EvidenceEval] {spec.key} {name} ROC={d.get('roc_auc', float('nan')):.4f} PR={d.get('pr_auc', float('nan')):.4f} VUS-ROC={d.get('vus_roc', float('nan')):.4f} VUS-PR={d.get('vus_pr', float('nan')):.4f}")

        def mean_metric(selected, name):
            vals = [float(r[name]) for r in selected if name in r and math.isfinite(float(r[name]))]
            return float(np.mean(vals)) if vals else float("nan")
        # Keep every performance metric produced by evaluate_scores in the dataset
        # summary. Thresholds/ratios remain in per-entity rows because averaging them
        # is a diagnostic, not a detection metric.
        summary_metric_names = (
            "roc_auc", "pr_auc", "vus_roc", "vus_pr",
            "precision", "recall", "f1", "accuracy",
            "pa_precision", "pa_recall", "pa_f1", "best_f1",
        )
        dataset_summary = {}
        for ds in sorted({r["dataset"] for r in rows}):
            rr = [r for r in rows if r["dataset"] == ds]
            dataset_summary[ds] = {
                "entities": len(rr),
                **{name: mean_metric(rr, name) for name in summary_metric_names},
            }
        average = {
            "entities": len(rows),
            **{name: mean_metric(rows, name) for name in summary_metric_names},
        }
        result = {"build_tag": RUNTIME_BUILD_TAG, "rows": rows, "datasets": dataset_summary, "average": average}
        with open(os.path.join(self.output_dir, "evaluation_v25_7.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=True)
        return result

    # ------------------------------------------------------------------
    # Full-checkpoint inference-level score ablations
    # ------------------------------------------------------------------
    @staticmethod
    def _score_variant_from_evidence(point_evidence: np.ndarray, variant: str) -> np.ndarray:
        e = np.asarray(point_evidence, dtype=np.float64)
        if e.ndim != 2 or e.shape[1] != len(EVIDENCE_NAMES):
            raise ValueError(f"expected point evidence [N,{len(EVIDENCE_NAMES)}], got {e.shape}")
        v = str(variant).strip().lower()
        if v == "prediction_only":
            s = e[:, 0]
        elif v == "temporal_only":
            s = e[:, 1]
        elif v == "channel_only":
            s = e[:, 2]
        elif v == "prediction_temporal":
            s = e[:, [0, 1]].mean(axis=1)
        elif v == "prediction_channel":
            s = e[:, [0, 2]].mean(axis=1)
        elif v == "temporal_channel":
            s = e[:, [1, 2]].mean(axis=1)
        elif v == "full_mean":
            s = e.mean(axis=1)
        elif v == "max":
            s = e.max(axis=1)
        elif v == "clip12_mean":
            s = np.minimum(e, 12.0).mean(axis=1)
        else:
            raise ValueError(f"unknown inference score variant: {variant}")
        return np.nan_to_num(s, nan=0.0, posinf=1e6, neginf=0.0).astype(np.float32)

    @torch.no_grad()
    def evaluate_inference_ablations(self, variants: Optional[List[str]] = None):
        """Evaluate score-level ablations from one trained Full checkpoint.

        Every variant obtains its own TRAIN-normal conformal threshold. Test labels
        are loaded only after all variant score vectors and predictions are frozen.
        No model parameter, topology, calibration statistic, or test label is used
        to tune a score variant.
        """
        from loaders.load import load_test_labels_after_inference

        if not self.model.calibration_ready:
            raise RuntimeError("score calibration missing; load a trained Full checkpoint first")
        if self.use_frozen_topology and not self.model.topology_ready:
            raise RuntimeError("normal hypergraph missing; load a trained Full checkpoint first")

        default_variants = [
            "prediction_only", "temporal_only", "channel_only",
            "prediction_temporal", "prediction_channel", "temporal_channel",
            "full_mean", "max", "clip12_mean",
        ]
        variants = [str(v).strip().lower() for v in (variants or default_variants) if str(v).strip()]
        if not variants:
            raise ValueError("no inference ablation variants requested")

        alpha = float(self.cfg.get("conformal_alpha_default", 0.02))
        rows = []
        for spec in self.specs:
            conformal_out = self._score_loader(spec, "conformal")
            test_out = self._score_loader(spec, "test_all")

            frozen = {
                "evidence": test_out["evidence"].astype(np.float32),
                "raw_evidence": test_out["raw_evidence"].astype(np.float32),
            }
            variant_state = {}
            for variant in variants:
                normal_scores = self._score_variant_from_evidence(conformal_out["evidence"], variant)
                test_scores = self._score_variant_from_evidence(test_out["evidence"], variant)
                cal = fit_conformal_threshold(normal_scores, alpha=alpha)
                threshold = float(cal["threshold"])
                pred = (test_scores >= threshold).astype(np.int8)
                variant_state[variant] = (test_scores, pred, threshold, cal)
                safe = variant.replace("-", "_")
                frozen[f"scores__{safe}"] = test_scores.astype(np.float32)
                frozen[f"predictions__{safe}"] = pred
                frozen[f"threshold__{safe}"] = np.asarray([threshold], dtype=np.float32)

            frozen_path = os.path.join(
                self.output_dir,
                f"frozen_inference_ablation_{spec.dataset}_{spec.entity.replace('/', '_')}_v25_7.npz",
            )
            np.savez_compressed(frozen_path, **frozen)
            print(f"[InferenceAblationFrozen] {spec.key} variants={len(variants)} path={frozen_path}")

            label_map = load_test_labels_after_inference(
                dataset=spec.dataset, entities=[spec.entity], downsampling=1, root_dir=self.dataset_root
            )
            labels = np.asarray(label_map[spec.entity], dtype=np.int64).reshape(-1)
            if labels.size != test_out["evidence"].shape[0]:
                raise RuntimeError(
                    f"{spec.key}: evidence/label length mismatch evidence={test_out['evidence'].shape[0]} labels={labels.size}"
                )
            for variant in variants:
                test_scores, pred, threshold, cal = variant_state[variant]
                metrics = evaluate_scores(
                    test_scores, labels, threshold,
                    window_size=self._metric_window_size(spec), predictions=pred,
                )
                rows.append({
                    "dataset": spec.dataset,
                    "entity": spec.entity,
                    "variant": variant,
                    "threshold_source": cal.get("source", "normal_conformal_pvalue"),
                    **metrics,
                })
                print(
                    f"[InferenceAblationEval] {spec.key} variant={variant} "
                    f"PR={metrics.get('pr_auc', float('nan')):.4f} "
                    f"VUS-PR={metrics.get('vus_pr', float('nan')):.4f} "
                    f"F1={metrics.get('f1', float('nan')):.4f}"
                )

        def mean_metric(selected, name):
            vals = [float(r[name]) for r in selected if name in r and math.isfinite(float(r[name]))]
            return float(np.mean(vals)) if vals else float("nan")

        by_variant = {}
        for variant in variants:
            rr_v = [r for r in rows if r["variant"] == variant]
            ds_summary = {}
            for ds in sorted({r["dataset"] for r in rr_v}):
                rr = [r for r in rr_v if r["dataset"] == ds]
                ds_summary[ds] = {
                    "entities": len(rr),
                    "roc_auc": mean_metric(rr, "roc_auc"),
                    "pr_auc": mean_metric(rr, "pr_auc"),
                    "vus_roc": mean_metric(rr, "vus_roc"),
                    "vus_pr": mean_metric(rr, "vus_pr"),
                    "f1": mean_metric(rr, "f1"),
                }
            by_variant[variant] = {
                "datasets": ds_summary,
                "average": {
                    "entities": len(rr_v),
                    "roc_auc": mean_metric(rr_v, "roc_auc"),
                    "pr_auc": mean_metric(rr_v, "pr_auc"),
                    "vus_roc": mean_metric(rr_v, "vus_roc"),
                    "vus_pr": mean_metric(rr_v, "vus_pr"),
                    "f1": mean_metric(rr_v, "f1"),
                },
            }
        result = {
            "build_tag": RUNTIME_BUILD_TAG,
            "protocol": STRICT_PROTOCOL_VERSION,
            "variants": variants,
            "rows": rows,
            "by_variant": by_variant,
        }
        path = os.path.join(self.output_dir, "evaluation_inference_ablation_v25_7.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=True)
        print(f"[InferenceAblationComplete] path={path}")
        return result

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------
    def save(self, path: str, epoch: int):
        path = os.path.abspath(os.path.expanduser(str(path))); os.makedirs(os.path.dirname(path), exist_ok=True)
        state = {
            "build_tag": RUNTIME_BUILD_TAG,
            "model_build_tag": MODEL_BUILD_TAG,
            "protocol": STRICT_PROTOCOL_VERSION,
            "epoch": int(epoch),
            "cfg": self.cfg,
            "model": self.model.state_dict(),
            "runtime_state": self.model.export_runtime_state(),
            "thresholds": self.thresholds,
            "optimizer": self.optimizer.state_dict(),
            "bandit_state": self._bandit_state_dict(),
            "python_rng_state": self.rng.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state().cpu(),
        }
        tmp = path + ".tmp"; torch.save(state, tmp); os.replace(tmp, path)
        print(f"[CheckpointSaved] epoch={epoch} path={path}")

    def load(self, path: str):
        try:
            state = torch.load(path, map_location=self.device, weights_only=False)
        except TypeError:
            state = torch.load(path, map_location=self.device)
        if state.get("build_tag") != RUNTIME_BUILD_TAG:
            raise RuntimeError(f"V25.7 accepts only {RUNTIME_BUILD_TAG} checkpoints; got {state.get('build_tag')!r}")
        self.model.load_state_dict(state["model"], strict=True)
        self.model.restore_runtime_state(state.get("runtime_state", {}))
        self.thresholds = state.get("thresholds", {})
        self.resume_epoch = int(state.get("epoch", 0))
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])
        self._load_bandit_state_dict(state.get("bandit_state", {}))
        if "python_rng_state" in state:
            self.rng.setstate(state["python_rng_state"])
        if "numpy_rng_state" in state:
            np.random.set_state(state["numpy_rng_state"])
        rng = state.get("torch_rng_state")
        if rng is not None:
            if torch.is_tensor(rng):
                rng = rng.detach().to(device="cpu", dtype=torch.uint8)
            else:
                rng = torch.as_tensor(rng, dtype=torch.uint8, device="cpu")
            torch.set_rng_state(rng.contiguous())
        print(f"[CheckpointLoaded] epoch={self.resume_epoch} path={path}")

    def load_stage_a_anchor(self, path: str):
        try:
            state = torch.load(path, map_location=self.device, weights_only=False)
        except TypeError:
            state = torch.load(path, map_location=self.device)
        source = state.get("model", state); own = self.model.state_dict()
        transferable = {k: v for k, v in source.items() if k in own and own[k].shape == v.shape and k.startswith("backbone.")}
        if not transferable:
            raise RuntimeError("stage-A anchor contains no compatible backbone.* tensors")
        own.update(transferable); self.model.load_state_dict(own, strict=True)
        self.resume_epoch = self._stage_a_epochs(); self.model.clear_runtime_state(); self.thresholds = {}; self.operator_bandits = {}
        print(f"[StageAAnchorLoaded] path={path} next_epoch={self.resume_epoch+1}")


__all__ = ["RUNTIME_BUILD_TAG", "STRICT_PROTOCOL_VERSION", "ContextualOperatorBandit", "EntitySpec", "EntityLoaderPool", "resolve_entity_specs", "V25Trainer"]
