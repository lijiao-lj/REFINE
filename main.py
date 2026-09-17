"""M3T-HG V25.7 entry point: gradient-routed causal HG + contextual-bandit anomaly operators."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from loaders.utils.model_config import model_parameters, MODEL_CONFIG_BUILD_TAG, MODEL_DEFAULTS, DATASET_IDS
from loaders.utils.trainer import V25Trainer, resolve_entity_specs, STRICT_PROTOCOL_VERSION, RUNTIME_BUILD_TAG
from models.anomaly_model import V25ThreeLossModel, MODEL_BUILD_TAG


def parser():
    p = argparse.ArgumentParser(
        "M3T-HG V25.7: gradient-routed causal HG + contextual bandit, exactly 3 losses",
        allow_abbrev=False,
    )
    p.add_argument("--datasets", "--dataset", dest="datasets", default="msl,smd,psm")
    p.add_argument("--entities-json", default="")
    p.add_argument("--dataset-root", default="./dataset")
    p.add_argument("--output-dir", default="./training_v25_7")
    p.add_argument("--run-name", default="")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--steps-per-epoch", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--latent-dim", type=int, default=None)
    p.add_argument("--revin-strength", type=float, default=None)
    p.add_argument("--stage-a-fraction", type=float, default=None)
    p.add_argument("--lambda-normal", type=float, default=None)
    p.add_argument("--lambda-boundary", type=float, default=None)
    p.add_argument("--lambda-rank", type=float, default=None)
    p.add_argument("--config-overrides-json", default="", help="JSON object containing only declared V25.7 MODEL_DEFAULTS keys.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--checkpoint", default="")
    p.add_argument("--stage-a-anchor", default="")
    p.add_argument("--determinism-mode", choices=["off", "warn", "strict"], default="warn")
    p.add_argument("--test-only", action="store_true")
    p.add_argument("--recalibrate-only", action="store_true")
    p.add_argument("--eval-only", default="")
    p.add_argument("--skip-test-eval", action="store_true")
    p.add_argument("--inference-ablation", action="store_true",
                   help="Evaluate score-level ablations from --checkpoint; no retraining.")
    p.add_argument("--score-variants", default="",
                   help="Comma-separated inference variants; empty runs the standard Stage-3 set.")
    return p


def main():
    args = parser().parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"

    if args.test_only and args.recalibrate_only:
        raise ValueError("use either --test-only or --recalibrate-only")
    if (args.test_only or args.recalibrate_only or args.inference_ablation) and not args.checkpoint:
        raise ValueError("--test-only/--recalibrate-only/--inference-ablation requires --checkpoint")
    if args.checkpoint and args.stage_a_anchor:
        raise ValueError("use only one of --checkpoint or --stage-a-anchor")

    datasets = [x.strip().lower() for x in args.datasets.split(",") if x.strip()]
    overrides = json.loads(args.entities_json) if args.entities_json else {}
    specs = resolve_entity_specs(datasets, args.dataset_root, overrides)

    output_dir = args.output_dir
    if args.run_name:
        safe = str(args.run_name).strip().replace("/", "_").replace("\\", "_")
        if safe:
            output_dir = os.path.join(output_dir, safe)
    output_dir = os.path.abspath(os.path.expanduser(output_dir)); os.makedirs(output_dir, exist_ok=True)

    cfg = model_parameters(
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        lr=args.lr,
        latent_dim=args.latent_dim,
        revin_strength=args.revin_strength,
        stage_a_fraction=args.stage_a_fraction,
        lambda_normal=args.lambda_normal,
        lambda_boundary=args.lambda_boundary,
        lambda_rank=args.lambda_rank,
    )
    if args.config_overrides_json:
        extra = json.loads(args.config_overrides_json)
        if not isinstance(extra, dict):
            raise ValueError("--config-overrides-json must decode to an object")
        unknown = sorted(set(extra) - set(MODEL_DEFAULTS))
        if unknown:
            raise ValueError(f"unknown V25.7 config keys: {unknown}")
        cfg.update(extra)

    blob = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    print(f"[ModelBuild] {MODEL_BUILD_TAG}")
    print(f"[RuntimeBuild] {RUNTIME_BUILD_TAG}")
    print(f"[ConfigBuild] {MODEL_CONFIG_BUILD_TAG}")
    print(f"[Protocol] {STRICT_PROTOCOL_VERSION}")
    print(f"[ConfigFingerprint] {hashlib.sha256(blob).hexdigest()[:16]}")
    print(f"[Device] {device} datasets={datasets} entities={len(specs)} output={output_dir}")
    active_evidence = [
        name for name, enabled in (
            ("P", bool(cfg.get("use_prediction_evidence", True))),
            ("T", bool(cfg.get("use_temporal_relation_evidence", True))),
            ("C", bool(cfg.get("use_channel_relation_evidence", True))),
        ) if enabled
    ]
    relation_active = bool(cfg.get("use_temporal_relation_evidence", True) or cfg.get("use_channel_relation_evidence", True))
    if not relation_active:
        topology_mode = "none"
    elif cfg.get("use_frozen_topology", True):
        topology_mode = "invariant_train_normal"
    else:
        topology_mode = "query_adaptive"
    active_losses = ["L_N"] if float(cfg.get("lambda_normal", 0.0)) != 0.0 else []
    if float(cfg.get("lambda_boundary", 0.0)) != 0.0:
        active_losses.append("L_B")
    if float(cfg.get("lambda_rank", 0.0)) != 0.0:
        active_losses.append("L_R")
    print(
        f"[V25.7Method] losses={'+'.join(active_losses) or 'none'} normal=causal_forecast "
        f"evidence={'+'.join(active_evidence)} adapter={bool(cfg.get('entity_relation_adapter_enabled', True))} "
        f"gradient_stop={bool(cfg.get('gradient_routing_enabled', True))} topology={topology_mode} "
        f"operator_scheduler={'bandit' if cfg.get('bandit_enabled', True) else 'fixed_sampling'}"
    )

    model = V25ThreeLossModel(cfg, num_datasets=len(DATASET_IDS))
    trainer = V25Trainer(model, cfg, specs, device=device, output_dir=output_dir, seed=args.seed, dataset_root=args.dataset_root)

    if args.determinism_mode != "off":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        warn_only = args.determinism_mode == "warn"
        try:
            torch.use_deterministic_algorithms(True, warn_only=warn_only)
        except TypeError:
            torch.use_deterministic_algorithms(True)

    if args.stage_a_anchor:
        trainer.load_stage_a_anchor(args.stage_a_anchor)
    elif args.checkpoint:
        trainer.load(args.checkpoint)

    if args.inference_ablation:
        variants = [x.strip() for x in args.score_variants.split(",") if x.strip()]
        result = trainer.evaluate_inference_ablations(variants=variants or None)
        print(json.dumps(result.get("by_variant", {}), ensure_ascii=False, indent=2, allow_nan=True))
        return

    if args.recalibrate_only:
        trainer.recalibrate_for_inference()
    elif not args.test_only:
        trainer.train()

    if args.skip_test_eval:
        print("[SkipTestEval] completed without TEST label access")
        return
    only = [x.strip() for x in args.eval_only.split(",") if x.strip()]
    result = trainer.evaluate(only=only or None)
    print(json.dumps(result.get("average", {}), ensure_ascii=False, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
