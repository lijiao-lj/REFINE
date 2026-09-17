#!/usr/bin/env python3
"""Measure query-induced relational-reference drift for S2-04 Dynamic Topology.

Recommended placement:
    <project_root>/tools/measure_reference_drift.py
or:
    <project_root>/measure_reference_drift.py

The script DOES NOT train the model. It loads an existing checkpoint, takes
held-out normal windows X from the score_fit split, creates paired pseudo
anomalies X'=T_o(X), reconstructs query-conditioned temporal/channel operators
for X and X', and reports

    D_nu = ||L_nu(X') - L_nu(X)||_F / (||L_nu(X)||_F + eps).

For the paper-level summary:
  * D_T is averaged over temporal pseudo-anomaly operators 0,1,2.
  * D_C is averaged over cross-variable pseudo-anomaly operators 3,4,5.

Use v25_7_final.pt for the number corresponding to the trained S2-04 variant.
The Stage-A checkpoint can be run separately as a sanity/mechanism check.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch


def _find_project_root() -> Path:
    here = Path(__file__).resolve()
    candidates = [
        here.parent,
        here.parent.parent,
        Path.cwd(),
        Path.cwd().parent,
    ]
    for p in candidates:
        if (p / "models" / "anomaly_model.py").is_file() and (p / "loaders" / "utils" / "trainer.py").is_file():
            return p
    raise RuntimeError(
        "Cannot find project root. Put this script in the project root or tools/ directory, "
        "or run it with cwd=<project_root>."
    )


ROOT = _find_project_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.anomaly_model import V25ThreeLossModel  # noqa: E402
from loaders.utils.trainer import V25Trainer  # noqa: E402
from loaders.utils.dataflow import resolve_entity_specs, _model_input  # noqa: E402


TEMPORAL_OPS = {0, 1, 2}
CHANNEL_OPS = {3, 4, 5}
OP_NAMES = {
    0: "temporal_lag",
    1: "segment_swap",
    2: "local_reverse",
    3: "channel_decouple",
    4: "hyperedge_break",
    5: "neighbour_mismatch",
}


def load_checkpoint_state(path: str, device: torch.device) -> Dict:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def restore_model_from_checkpoint(
    checkpoint: str,
    dataset_root: str,
    device: torch.device,
    seed: int,
):
    state = load_checkpoint_state(checkpoint, device)
    if "cfg" not in state or "model" not in state:
        raise RuntimeError(f"Checkpoint does not contain cfg/model: {checkpoint}")

    cfg = dict(state["cfg"])
    specs = resolve_entity_specs(["smd"], dataset_root)

    model = V25ThreeLossModel(cfg, num_datasets=3)
    # V25Trainer creates all entity-specific adapter parameters before strict load.
    trainer = V25Trainer(
        model,
        cfg,
        specs,
        device=str(device),
        output_dir=str(ROOT / "_reference_drift_tmp"),
        seed=seed,
        dataset_root=dataset_root,
    )

    trainer.model.load_state_dict(state["model"], strict=True)
    trainer.model.restore_runtime_state(state.get("runtime_state", {}))
    trainer.model.eval()

    if not trainer.model.anchors_ready:
        raise RuntimeError("Checkpoint has no normal RevIN anchors.")
    if not trainer.model.topology_ready:
        raise RuntimeError(
            "Checkpoint has no Stage-A normal topology anchors. "
            "Use S2-04 v25_7_stage_a.pt or v25_7_final.pt."
        )

    return trainer, cfg, state


def laplacian_from_propagator(P: torch.Tensor) -> torch.Tensor:
    """L = I - P for batched P: [B,N,N]."""
    n = P.size(-1)
    eye = torch.eye(n, device=P.device, dtype=P.dtype).unsqueeze(0)
    return eye - P


def per_window_normalized_drift(
    L_clean: torch.Tensor,
    L_syn: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Return one normalized Frobenius drift value per window."""
    num = torch.linalg.vector_norm((L_syn - L_clean).flatten(1), ord=2, dim=1)
    den = torch.linalg.vector_norm(L_clean.flatten(1), ord=2, dim=1)
    return num / (den + eps)


def tensor_stats(values: torch.Tensor) -> Dict[str, float | int]:
    values = values.detach().float().cpu().reshape(-1)
    if values.numel() == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"), "median": float("nan"), "q25": float("nan"), "q75": float("nan")}
    return {
        "n": int(values.numel()),
        "mean": float(values.mean()),
        "std": float(values.std(unbiased=False)),
        "median": float(values.median()),
        "q25": float(torch.quantile(values, 0.25)),
        "q75": float(torch.quantile(values, 0.75)),
    }


@torch.no_grad()
def measure_reference_drift(
    trainer: V25Trainer,
    max_batches_per_entity: int = 6,
    split: str = "score_fit",
    eps: float = 1e-8,
) -> Dict:
    """Measure query-induced reference drift on paired normal/pseudo-anomaly windows."""
    model = trainer.model
    model.eval()

    temporal_selected: List[torch.Tensor] = []
    channel_selected: List[torch.Tensor] = []
    temporal_all: List[torch.Tensor] = []
    channel_all: List[torch.Tensor] = []

    # Per-operator diagnostics: useful for checking whether the effect is sensible.
    per_op_dt: Dict[int, List[torch.Tensor]] = defaultdict(list)
    per_op_dc: Dict[int, List[torch.Tensor]] = defaultdict(list)

    # Entity-balanced summaries are also collected as a robustness check.
    entity_dt_means: List[float] = []
    entity_dc_means: List[float] = []

    for ent_idx, spec in enumerate(trainer.specs, start=1):
        loader = trainer.pool.get(spec, split)
        ent_dt: List[torch.Tensor] = []
        ent_dc: List[torch.Tensor] = []

        for ib, batch in enumerate(loader):
            if max_batches_per_entity > 0 and ib >= max_batches_per_entity:
                break

            x = _model_input(batch, trainer.device)

            # Generate X' from exactly the model's existing pseudo-anomaly bank.
            syn_spec = model.generate_synthetic(
                x, spec.dataset_id, spec.key, mode="eval"
            )
            xp = syn_spec["x"]
            op_ids = syn_spec["operator_id"].long()

            # CRITICAL: use_topology_anchors=False makes both X and X' build
            # their own current-window topology. This is the S2-04 mechanism.
            out_x = model(
                x,
                spec.dataset_id,
                spec.key,
                use_calibration=False,
                use_topology_anchors=False,
                backbone_no_grad=True,
            )
            out_xp = model(
                xp,
                spec.dataset_id,
                spec.key,
                use_calibration=False,
                use_topology_anchors=False,
                backbone_no_grad=True,
            )

            # Use the EFFECTIVE operators that actually produce Eq.(3) residuals:
            # temporal = strict-past + row-normalized; channel = offdiag + normalized.
            pt_x = out_x["temporal_causal_P"]
            pt_xp = out_xp["temporal_causal_P"]
            pc_x = out_x["channel_neighbour_P"]
            pc_xp = out_xp["channel_neighbour_P"]

            lt_x = laplacian_from_propagator(pt_x)
            lt_xp = laplacian_from_propagator(pt_xp)
            lc_x = laplacian_from_propagator(pc_x)
            lc_xp = laplacian_from_propagator(pc_xp)

            dt = per_window_normalized_drift(lt_x, lt_xp, eps)
            dc = per_window_normalized_drift(lc_x, lc_xp, eps)

            temporal_all.append(dt.cpu())
            channel_all.append(dc.cpu())

            tmask = torch.zeros_like(op_ids, dtype=torch.bool)
            cmask = torch.zeros_like(op_ids, dtype=torch.bool)
            for op in TEMPORAL_OPS:
                tmask |= op_ids.eq(op)
            for op in CHANNEL_OPS:
                cmask |= op_ids.eq(op)

            if bool(tmask.any()):
                vals = dt[tmask].cpu()
                temporal_selected.append(vals)
                ent_dt.append(vals)
            if bool(cmask.any()):
                vals = dc[cmask].cpu()
                channel_selected.append(vals)
                ent_dc.append(vals)

            for op in range(6):
                mask = op_ids.eq(op)
                if bool(mask.any()):
                    per_op_dt[op].append(dt[mask].cpu())
                    per_op_dc[op].append(dc[mask].cpu())

        trainer.pool.release(spec, split)

        if ent_dt:
            entity_dt_means.append(float(torch.cat(ent_dt).mean()))
        if ent_dc:
            entity_dc_means.append(float(torch.cat(ent_dc).mean()))

        print(
            f"[Drift] entity {ent_idx:02d}/{len(trainer.specs)} {spec.key} "
            f"D_T={entity_dt_means[-1] if ent_dt else float('nan'):.4f} "
            f"D_C={entity_dc_means[-1] if ent_dc else float('nan'):.4f}"
        )

    if not temporal_selected or not channel_selected:
        raise RuntimeError("No temporal/channel pseudo-anomaly samples were collected.")

    dt_main = torch.cat(temporal_selected)
    dc_main = torch.cat(channel_selected)
    dt_all = torch.cat(temporal_all)
    dc_all = torch.cat(channel_all)

    result = {
        "definition": "D_nu = ||L_nu(X')-L_nu(X)||_F / (||L_nu(X)||_F + eps)",
        "split": split,
        "max_batches_per_entity": int(max_batches_per_entity),
        "eps": float(eps),
        "paper_summary": {
            "D_T_temporal_ops_0_2": tensor_stats(dt_main),
            "D_C_channel_ops_3_5": tensor_stats(dc_main),
        },
        "all_pseudo_anomalies": {
            "D_T": tensor_stats(dt_all),
            "D_C": tensor_stats(dc_all),
        },
        "entity_balanced": {
            "D_T_mean_of_entity_means": float(np.mean(entity_dt_means)) if entity_dt_means else float("nan"),
            "D_C_mean_of_entity_means": float(np.mean(entity_dc_means)) if entity_dc_means else float("nan"),
            "num_entities_T": len(entity_dt_means),
            "num_entities_C": len(entity_dc_means),
        },
        "per_operator": {},
    }

    for op in range(6):
        opd = {
            "name": OP_NAMES[op],
            "D_T": tensor_stats(torch.cat(per_op_dt[op])) if per_op_dt[op] else tensor_stats(torch.empty(0)),
            "D_C": tensor_stats(torch.cat(per_op_dc[op])) if per_op_dc[op] else tensor_stats(torch.empty(0)),
        }
        result["per_operator"][str(op)] = opd

    return result


def main():
    parser = argparse.ArgumentParser("Measure S2-04 query-induced reference drift")
    parser.add_argument(
        "--checkpoint",
        default="/home/lj-25/code/24/ablation1/seed_0/smd/S2-04_dynamic_topology/v25_7_final.pt",
        help="S2-04 checkpoint. Use final.pt for the paper number.",
    )
    parser.add_argument(
        "--dataset-root",
        default="/home/lj-25/code/24/dataset",
        help="Dataset root passed to the original training code.",
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument(
        "--max-batches-per-entity",
        type=int,
        default=6,
        help="0 means all score_fit batches. 6 matches the normal calibration budget.",
    )
    parser.add_argument("--split", default="score_fit", choices=["train", "selection", "score_fit", "conformal"])
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--output", default="reference_drift_s2_04.json")
    args = parser.parse_args()

    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(args.checkpoint)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"[Setup] project_root={ROOT}")
    print(f"[Setup] device={device}")
    print(f"[Setup] checkpoint={args.checkpoint}")
    print(f"[Setup] dataset_root={args.dataset_root}")

    trainer, cfg, state = restore_model_from_checkpoint(
        args.checkpoint, args.dataset_root, device, args.seed
    )

    print(
        f"[Checkpoint] epoch={state.get('epoch')} "
        f"use_frozen_topology={cfg.get('use_frozen_topology')}"
    )
    if bool(cfg.get("use_frozen_topology", True)):
        print(
            "[Warning] checkpoint cfg says use_frozen_topology=True. "
            "The diagnostic still forces use_topology_anchors=False, but for the paper "
            "you should use the S2-04 Dynamic Topology checkpoint."
        )

    # Reset RNG AFTER loading checkpoint so the diagnostic is reproducible and
    # does not depend on the training checkpoint's saved RNG state.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    result = measure_reference_drift(
        trainer,
        max_batches_per_entity=args.max_batches_per_entity,
        split=args.split,
        eps=args.eps,
    )
    result["checkpoint"] = os.path.abspath(args.checkpoint)
    result["checkpoint_epoch"] = int(state.get("epoch", -1))
    result["checkpoint_use_frozen_topology"] = bool(cfg.get("use_frozen_topology", True))
    result["seed"] = int(args.seed)

    out_path = Path(args.output).expanduser().resolve()
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=True)

    DT = result["paper_summary"]["D_T_temporal_ops_0_2"]["mean"]
    DC = result["paper_summary"]["D_C_channel_ops_3_5"]["mean"]
    DT_med = result["paper_summary"]["D_T_temporal_ops_0_2"]["median"]
    DC_med = result["paper_summary"]["D_C_channel_ops_3_5"]["median"]

    print("\n" + "=" * 72)
    print("PAPER SUMMARY (window-weighted mean over paired score_fit windows)")
    print(f"D_T = {DT:.6f}   [temporal operators 0--2; median={DT_med:.6f}]")
    print(f"D_C = {DC:.6f}   [channel operators 3--5; median={DC_med:.6f}]")
    print("Definition: D_nu = ||L_nu(X')-L_nu(X)||_F / (||L_nu(X)||_F + eps)")
    print(f"Saved detailed diagnostics to: {out_path}")
    print("=" * 72)

    print("\nPer-operator diagnostic:")
    for op in range(6):
        r = result["per_operator"][str(op)]
        print(
            f"  op{op} {r['name']:<20s} "
            f"D_T={r['D_T']['mean']:.6f} (n={r['D_T']['n']})  "
            f"D_C={r['D_C']['mean']:.6f} (n={r['D_C']['n']})"
        )


if __name__ == "__main__":
    main()
