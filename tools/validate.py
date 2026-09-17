from __future__ import annotations
import json
from pathlib import Path
import sys
import random
import os
import tempfile
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from loaders.utils.model_config import MODEL_DEFAULTS, model_parameters
from models.anomaly_model import V25ThreeLossModel, EVIDENCE_NAMES, MODEL_BUILD_TAG
from loaders.utils.trainer import ContextualOperatorBandit, V25Trainer


def fail(msg):
    raise SystemExit(f"V25.7 validation FAILED: {msg}")

lambda_keys = sorted(k for k in MODEL_DEFAULTS if k.startswith("lambda_"))
if lambda_keys != ["lambda_boundary", "lambda_normal", "lambda_rank"]:
    fail(f"lambda keys={lambda_keys}")
if tuple(EVIDENCE_NAMES) != ("causal_prediction", "temporal_hg_relation", "channel_hg_relation"):
    fail(f"evidence={EVIDENCE_NAMES}")
for forbidden in (
    "score_weights", "local_geometry_k", "evidence_cov_shrinkage", "prototype_k",
    "fractional_order_init", "topology_atlas_k", "stage_b_geometry_refit_interval",
    "test_time_adapt_fraction", "entity_adapter_rank", "evidence_z_clip",
    "stage_b_lr_ratio", "bandit_hg_gain_scale", "bandit_hg_reward_weight",
):
    if forbidden in MODEL_DEFAULTS:
        fail(f"forbidden mechanism/config still present: {forbidden}")

model_text = (ROOT / "models/anomaly_model.py").read_text()
trainer_text = (ROOT / "loaders/utils/trainer.py").read_text()
all_text = model_text + trainer_text
for forbidden_text in (
    "synthetic_teacher", "LocalRiemannian", "fusion_logits", "policy_loss",
    "value_loss", "lambda_bandit", "L_policy", "L_value",
):
    if forbidden_text in all_text:
        fail(f"forbidden mechanism/objective detected: {forbidden_text}")
if "weights_1d = mask / den" not in model_text or "score = (evidence * weights).sum(dim=-1)" not in model_text:
    fail("active-evidence arithmetic-mean score implementation missing")
if ".clamp(0.0, self.evidence_z_clip)" in model_text or "evidence_z_clip" in model_text:
    fail("upper evidence clipping still present")
if "self.gradient_routing_enabled" not in trainer_text or "backbone_no_grad=self.gradient_routing_enabled" not in trainer_text:
    fail("configurable Stage-B gradient-isolated synthetic path missing")
if "ContextualOperatorBandit" not in trainer_text or "bandit_state" not in trainer_text:
    fail("contextual bandit/checkpoint state missing")

cfg = model_parameters()
cfg.update(json.load(open(ROOT / "configs/v25_7_3loss_psm.json")))
torch.manual_seed(7)
m = V25ThreeLossModel(cfg)
key = "psm:psm"; C = 25; T = int(cfg["window_size"])
m.ensure_entity(key)
if sum(p.numel() for p in m.entity_adapter_parameters()) != 8:
    fail("entity HG modulation is not exactly 8 scalars/entity")
m.fit_entity_revin(key, torch.zeros(C), torch.ones(C), torch.ones(C))
x = torch.randn(16, T, C)

# Stage-A dynamic HG path and strict causal prediction shape.
out_a = m(x, 2, key, use_calibration=False, use_topology_anchors=False)
if out_a["prediction"].shape != x.shape:
    fail("causal prediction shape mismatch")
if bool(out_a["causal_target_mask"][:, 0].any()):
    fail("t=0 is incorrectly used as causal target")
if not bool(out_a["causal_target_mask"][:, 1:].all()):
    fail("future causal targets missing")

with torch.no_grad():
    m.fit_entity_topology(key, out_a["temporal_current_P"], out_a["channel_current_P"])
    raw = m(x, 2, key, use_calibration=False, use_topology_anchors=True)["raw_evidence"]
    m.fit_entity_calibration(key, raw)

a = m._anchors[key]
if a["temporal_P_ref"].dim() != 2 or a["channel_P_ref"].dim() != 2:
    fail("topology anchor is not one matrix per entity")
if float(torch.triu(a["temporal_P_ref"], diagonal=0).abs().max()) != 0.0:
    fail("temporal P is not strict-past causal")
if float((a["channel_P_ref"] - a["channel_P_ref"].T).abs().max()) > 1e-5:
    fail("channel P anchor is not symmetric")

out = m(x, 2, key, use_calibration=True, use_topology_anchors=True)
manual = out["evidence"].mean(dim=-1)
if not torch.allclose(manual, out["anomaly_score"], atol=1e-6, rtol=1e-6):
    fail("score != mean(3 evidences)")
# Explicitly verify there is no 12.0 ceiling.
m._calibration[key] = {"centre": torch.zeros(3), "scale": torch.ones(3)}
ev, _, sc = m._score(torch.tensor([[[30.0, 20.0, 10.0]]]), key, True)
if float(ev.max()) <= 12.0 or abs(float(sc.item()) - 20.0) > 1e-5:
    fail("score still clips upper-tail evidence")
# Refit real calibration for the remaining checks.
with torch.no_grad():
    m.fit_entity_calibration(key, raw)

# Relation operators must preserve exact locality in time.
spec0 = m.generate_synthetic(x, 2, key, operator_ids=torch.zeros(x.size(0), dtype=torch.long))
delta = spec0["x"] - x
outside = delta * (~spec0["time_mask"]).unsqueeze(-1)
if float(outside.abs().max()) != 0.0:
    fail("operator changed values outside selected time support")

# Stage-B route: anomaly losses must touch HG modulation only, not the backbone.
clean_b = m(x, 2, key, use_calibration=True, use_topology_anchors=True,
            detach_hg_features=True, backbone_no_grad=False)
syn_b = m(spec0["x"], 2, key, use_calibration=True, use_topology_anchors=True,
          detach_hg_features=True, backbone_no_grad=True)
loss, diag = m.training_losses(x, clean_b, syn_b, spec0, "B")
if not torch.isfinite(loss):
    fail("non-finite Stage-B loss")

m.zero_grad(set_to_none=True)
anomaly_loss = cfg["lambda_boundary"] * diag["loss_boundary"] + cfg["lambda_rank"] * diag["loss_rank"]
anomaly_loss.backward(retain_graph=True)
backbone_grad = sum(float(p.grad.abs().sum()) for p in m.normal_parameters() if p.grad is not None)
adapter_grad = sum(float(p.grad.abs().sum()) for p in m.entity_adapter_parameters() if p.grad is not None)
if backbone_grad != 0.0:
    fail(f"anomaly losses leaked into normal backbone grad={backbone_grad}")
if adapter_grad <= 0.0:
    fail("anomaly losses did not train HG entity modulation")

m.zero_grad(set_to_none=True)
diag["loss_normal"].backward()
backbone_grad_normal = sum(float(p.grad.abs().sum()) for p in m.normal_parameters() if p.grad is not None)
adapter_grad_normal = sum(float(p.grad.abs().sum()) for p in m.entity_adapter_parameters() if p.grad is not None)
if backbone_grad_normal <= 0.0:
    fail("L_normal does not train normal backbone")
if adapter_grad_normal != 0.0:
    fail("L_normal leaked into HG entity modulation")

# Shared-gradient ablation must genuinely create anomaly->backbone gradients.
cfg_shared = dict(cfg); cfg_shared["gradient_routing_enabled"] = False
m_shared = V25ThreeLossModel(cfg_shared); m_shared.ensure_entity(key)
m_shared.load_state_dict(m.state_dict(), strict=True); m_shared.restore_runtime_state(m.export_runtime_state())
clean_shared = m_shared(x, 2, key, use_calibration=True, use_topology_anchors=True,
                        detach_hg_features=False, backbone_no_grad=False)
syn_shared = m_shared(spec0["x"], 2, key, use_calibration=True, use_topology_anchors=True,
                      detach_hg_features=False, backbone_no_grad=False)
_, d_shared = m_shared.training_losses(x, clean_shared, syn_shared, spec0, "B")
m_shared.zero_grad(set_to_none=True)
(d_shared["loss_boundary"] + d_shared["loss_rank"]).backward()
shared_backbone_grad = sum(float(p.grad.abs().sum()) for p in m_shared.normal_parameters() if p.grad is not None)
if shared_backbone_grad <= 0.0:
    fail("w/o Gradient Routing does not create anomaly->backbone gradient")

# Operator-conditioned loss: a temporal operator must ignore channel evidence.
clean_ref = m(x, 2, key, use_calibration=True, use_topology_anchors=True,
              detach_hg_features=True, backbone_no_grad=False)
syn_ref = m(spec0["x"], 2, key, use_calibration=True, use_topology_anchors=True,
            detach_hg_features=True, backbone_no_grad=True)
_, d1 = m.training_losses(x, clean_ref, syn_ref, spec0, "B")
syn_changed = dict(syn_ref)
syn_changed["evidence"] = syn_ref["evidence"].clone()
syn_changed["evidence"][..., 2] = syn_changed["evidence"][..., 2] + 1000.0
_, d2 = m.training_losses(x, clean_ref, syn_changed, spec0, "B")
if not torch.allclose(d1["loss_boundary"], d2["loss_boundary"], atol=1e-6, rtol=1e-6):
    fail("temporal operator boundary loss depends on channel evidence")
if not torch.allclose(d1["loss_rank"], d2["loss_rank"], atol=1e-6, rtol=1e-6):
    fail("temporal operator rank loss depends on channel evidence")

# Contextual bandit stays algebraic and checkpointable.
bandit = ContextualOperatorBandit(len(m.OPERATOR_NAMES), cfg)
mean_ev = out["evidence"].mean(dim=1).detach().cpu().numpy()
mean_ev = np.maximum(mean_ev, 0.0) / (1.0 + np.maximum(mean_ev, 0.0))
ctx = np.column_stack([
    np.ones(x.size(0)), mean_ev,
    out["temporal_causal_P"].max(dim=-1).values.mean(dim=-1).detach().cpu().numpy(),
    out["channel_neighbour_P"].max(dim=-1).values.mean(dim=-1).detach().cpu().numpy(),
]).astype(np.float64)
actions = bandit.select(ctx, list(m.operator_sampling_ids), random.Random(7))
if actions.shape != (x.size(0),) or np.any(actions < 0) or np.any(actions >= len(m.OPERATOR_NAMES)):
    fail("bandit produced invalid operator ids")
# Leave-one-out safety: after warmup, UCB exploitation must still respect the
# configured allow-list rather than selecting from all six operators.
bandit.total_samples = max(bandit.warmup_samples, 1)
allowed_prior = [0, 0, 1, 1, 2]
actions_masked = bandit.select(ctx, allowed_prior, random.Random(17))
if np.any(~np.isin(actions_masked, np.asarray(sorted(set(allowed_prior))))):
    fail(f"bandit violated operator allow-list: {np.unique(actions_masked).tolist()}")
bandit.update(ctx, actions, np.linspace(0.1, 0.9, x.size(0)))
state = bandit.state_dict(); bandit2 = ContextualOperatorBandit(len(m.OPERATOR_NAMES), cfg); bandit2.load_state_dict(state)
if not np.array_equal(bandit.counts, bandit2.counts):
    fail("bandit state roundtrip failed")

# Model/runtime state roundtrip, including entity HG parameters.
state_model = {k: v.detach().clone() for k, v in m.state_dict().items()}
runtime = m.export_runtime_state()
m2 = V25ThreeLossModel(cfg); m2.ensure_entity(key); m2.load_state_dict(state_model, strict=True); m2.restore_runtime_state(runtime)
if not torch.allclose(next(iter(m.entity_hg_logits.values())), next(iter(m2.entity_hg_logits.values()))):
    fail("entity HG modulation state roundtrip failed")

# Exercise the real trainer save/load path, including the CPU uint8 RNG restore
# that previously failed on deployed test-only checkpoints. No dataset access needed.
normal = list(m2.normal_parameters()); adapters = list(m2.entity_adapter_parameters())
opt = torch.optim.AdamW([
    {"params": normal, "lr": cfg["lr"], "route": "normal"},
    {"params": adapters, "lr": cfg["lr"], "route": "hg_adapter", "weight_decay": 0.0},
])
tr = V25Trainer.__new__(V25Trainer)
tr.cfg = cfg; tr.model = m2; tr.thresholds = {key: {"threshold": 1.0}}; tr.optimizer = opt
tr.operator_bandits = {"psm": bandit2}; tr.rng = random.Random(9); tr.resume_epoch = 0; tr.device = torch.device("cpu")
with tempfile.TemporaryDirectory() as td:
    tr.output_dir = td; ckpt = os.path.join(td, "roundtrip.pt")
    tr.save(ckpt, 7)
    before = {k: v.detach().clone() for k, v in m2.state_dict().items()}
    with torch.no_grad():
        next(iter(m2.entity_hg_logits.values())).add_(1.0)
    tr.load(ckpt)
    if tr.resume_epoch != 7 or not all(torch.equal(before[k], m2.state_dict()[k]) for k in before):
        fail("trainer checkpoint roundtrip failed")

print("V25.7 validation: PASS")
print("build:", MODEL_BUILD_TAG)
print("lambda keys:", lambda_keys)
print("evidence:", EVIDENCE_NAMES)
print("score: arithmetic mean over enabled calibrated evidences; Full enables P/T/C; no upper clip")
print("temporal P shape:", tuple(a["temporal_P_ref"].shape))
print("channel P shape:", tuple(a["channel_P_ref"].shape))
print("entity HG params:", sum(p.numel() for p in m.entity_adapter_parameters()))
print("anomaly->backbone grad sum:", backbone_grad)
print("anomaly->HG adapter grad sum:", adapter_grad)
print("normal->backbone grad sum:", backbone_grad_normal)
print("normal->HG adapter grad sum:", adapter_grad_normal)
print("shared anomaly->backbone grad sum:", shared_backbone_grad)
print("checkpoint roundtrip: PASS")
print("unmasked synthetic max delta:", float(outside.abs().max()))
print("stage-B losses:", {k: float(v.detach()) for k, v in diag.items() if k.startswith("loss")})
