"""Configuration for M3T-HG V25.7: gradient-routed causal HG anomaly detection."""
from __future__ import annotations

MODEL_CONFIG_BUILD_TAG = "M3T_HG_V25_7_GRADIENT_ROUTED_HG_3LOSS_CONFIG_20260826"
DATASET_IDS = {"msl": 0, "smd": 1, "psm": 2, "smap": 3}
DATASET_RUNTIME = {
    "msl": {"batch_size": 48, "window_size": 100, "window_step": 3, "test_window_step": 1},
    "smap": {"batch_size": 48, "window_size": 64, "window_step": 3, "test_window_step": 1},
    "smd": {"batch_size": 48, "window_size": 100, "window_step": 5, "test_window_step": 1},
    "psm": {"batch_size": 64, "window_size": 100, "window_step": 4, "test_window_step": 1},
}

MODEL_DEFAULTS = {
    # Hypergraph-conditioned causal predictor.
    "latent_dim": 96,
    "channel_token_dim": 32,
    "window_size": 100,
    "backbone_dropout": 0.02,
    "revin_strength": 0.15,
    "causal_predictor_hidden": 64,
    "temporal_hg_scales": [3, 5, 9, 15],
    "temporal_hg_topk": 7,
    "temporal_kernel_temperature": 0.35,
    "channel_hg_topk_cap": 6,
    "channel_lag_max": 12,
    "channel_lag_integral_power": 1.25,
    "channel_lag_spectral_mix": 0.70,
    "hypergraph_diffusion_steps": 1,

    # One Stage-A TRAIN-normal topology per entity; frozen in Stage B/inference.
    "anchor_max_batches": 6,
    "topology_reference_max_batches": 5,
    "topology_reference_max_windows": 256,
    "calibration_max_batches": 6,

    # Distribution-preserving relation anomalies only.
    "operator_support_lengths": [4, 8, 16, 32],
    "operator_channel_fraction": 0.15,
    "operator_lag_max": 12,
    "operator_sampling_ids": [0, 0, 1, 1, 2, 3, 3, 4, 4, 4, 5, 5],
    "operator_boundary_delta_min": 0.55,
    "operator_boundary_delta_max": 1.10,

    # Entity-specific HG residual modulation: 8 scalars/entity, not a score fusion net.
    "entity_hg_modulation_scale": 2.0,

    # V25.7 ablation switches. Defaults reproduce the Full model exactly.
    # These switches deliberately alter mechanisms without changing tensor shapes,
    # so checkpoints remain structurally compatible across inference diagnostics.
    "gradient_routing_enabled": True,
    "operator_conditioned_routing": True,
    "use_frozen_topology": True,
    "use_temporal_prediction_context": True,
    "use_channel_prediction_context": True,

    # Progressive-ablation switches. These isolate the paper components without
    # changing tensor shapes, so Stage-A backbone anchors remain reusable.
    "use_prediction_evidence": True,
    "use_temporal_relation_evidence": True,
    "use_channel_relation_evidence": True,
    "entity_relation_adapter_enabled": True,

    # Algebraic contextual bandit: no policy/value network, no extra loss/forward.
    "bandit_enabled": True,
    "bandit_ridge": 1.0,
    "bandit_ucb_alpha": 0.55,
    "bandit_temperature": 0.35,
    "bandit_epsilon": 0.08,
    "bandit_warmup_samples": 384,
    "bandit_target_gap": 0.65,
    "bandit_target_scale": 0.50,
    "bandit_normal_drift_scale": 2.0,

    # EXACTLY THREE losses.
    "lambda_normal": 1.0,
    "lambda_boundary": 0.70,
    "lambda_rank": 1.0,
    "huber_delta": 1.0,
    "rank_margin": 0.20,
    "rank_temperature": 0.18,
    "hard_rank_fraction": 0.20,

    # Stage B keeps the normal backbone nearly fixed while HG adapters learn the
    # operator-conditioned relation boundary. Still clean+synthetic = two forwards.
    "epochs": 48,
    "stage_a_fraction": 0.625,
    "steps_per_epoch": 160,
    "stage_a_steps_per_epoch": 0,
    "stage_b_steps_per_epoch": 0,
    "lr": 2e-4,
    "stage_b_backbone_lr_ratio": 0.05,
    "stage_b_hg_adapter_lr_ratio": 1.0,
    "weight_decay": 1e-4,
    "max_grad_norm": 1.0,

    "conformal_alpha_default": 0.02,
    "point_aggregation_edge_floor": 0.05,
    "loader_cache_size": 24,
    "audit_deterministic_reseed": True,
}


def model_parameters(**overrides):
    cfg = dict(MODEL_DEFAULTS)
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg
