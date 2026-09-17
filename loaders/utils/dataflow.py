"""Minimal entity and loader abstractions for M3T-HG V25."""
from __future__ import annotations

import os
import random
from collections import OrderedDict
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict, Iterable, List, Optional, Tuple

import torch

from .model_config import DATASET_IDS, DATASET_RUNTIME


@dataclass(frozen=True)
class EntitySpec:
    dataset: str
    entity: str

    @property
    def key(self) -> str:
        return f"{self.dataset}:{self.entity}"

    @property
    def dataset_id(self) -> int:
        return DATASET_IDS[self.dataset]


def _smd_entities() -> List[str]:
    ids = [
        "1-1", "1-2", "1-3", "1-4", "1-5", "1-6", "1-7", "1-8",
        "2-1", "2-2", "2-3", "2-4", "2-5", "2-6", "2-7", "2-8", "2-9",
        "3-1", "3-2", "3-3", "3-4", "3-5", "3-6", "3-7", "3-8", "3-9", "3-10", "3-11",
    ]
    return [f"machine-{x}" for x in ids]


def _smd_paired_entities(dataset_root: str) -> List[str]:
    root = os.path.normpath(str(dataset_root))
    if os.path.basename(root).lower() != "servermachinedataset":
        root = os.path.join(root, "ServerMachineDataset")

    def exists(group: str, name: str) -> bool:
        return any(os.path.isfile(os.path.join(root, group, f"{name}{ext}")) for ext in (".csv", ".txt"))

    return [m for m in _smd_entities() if exists("train", m) and exists("test", m)]


def _nasa_paired_entities(spacecraft: str, dataset_root: str) -> List[str]:
    from loaders.load import get_nasa_feature_channels

    return list(get_nasa_feature_channels(
        spacecraft=spacecraft,
        root_dir=dataset_root,
        include_optional=False,
    ))


def resolve_entity_specs(
    datasets: Iterable[str],
    dataset_root: str = "./dataset",
    entity_overrides: Optional[Dict[str, List[str]]] = None,
):
    """Resolve entities from feature availability only; no test labels are read."""
    entity_overrides = entity_overrides or {}
    specs: List[EntitySpec] = []
    for ds0 in datasets:
        ds = str(ds0).lower().strip()
        if ds not in DATASET_IDS:
            raise ValueError(f"unsupported dataset: {ds}")
        requested = [str(x) for x in entity_overrides.get(ds, []) if str(x)]
        if ds in {"msl", "smap"}:
            available = _nasa_paired_entities(ds.upper(), dataset_root)
            allowed = set(available)
            entities = [x for x in requested if x in allowed] if requested else available
        elif ds == "smd":
            available = _smd_paired_entities(dataset_root) or _smd_entities()
            allowed = set(available)
            entities = [x for x in requested if x in allowed] if requested else available
        else:  # psm
            if requested and any(x.lower() not in {"psm", "0"} for x in requested):
                raise ValueError("PSM supports only entity 'psm'")
            entities = ["psm"]
        if not entities:
            raise RuntimeError(f"no usable train/test feature entities found for dataset={ds}")
        specs.extend(EntitySpec(ds, e) for e in entities)
        print(f"[EntityFilter] {ds}: selected={len(entities)}")
    return specs


def _model_input(batch, device):
    y = torch.as_tensor(batch["Y"], dtype=torch.float32, device=device)
    if y.ndim != 3:
        raise ValueError(f"expected batch Y [B,C,T], got {tuple(y.shape)}")
    return y.transpose(1, 2).contiguous()


class EntityLoaderPool:
    """LRU cache over strict feature-only/normal-split loaders."""

    GROUPS = ("train", "selection", "score_fit", "conformal", "test", "test_all")

    def __init__(self, specs: List[EntitySpec], cache_size: Optional[int] = None, dataset_root: str = "./dataset", window_size: Optional[int] = None):
        self.specs = list(specs)
        self.cache_size = max(1, int(cache_size or min(max(8, len(self.specs)), 24)))
        self.dataset_root = str(dataset_root)
        self.window_size = int(window_size) if window_size is not None else None
        self.cache: OrderedDict[Tuple[str, str], object] = OrderedDict()
        self.iters: Dict[Tuple[str, str], object] = {}
        self.by_dataset: Dict[str, List[EntitySpec]] = {}
        for spec in self.specs:
            self.by_dataset.setdefault(spec.dataset, []).append(spec)

    def _args(self, spec: EntitySpec):
        d = DATASET_RUNTIME[spec.dataset]
        return SimpleNamespace(
            dataset=spec.dataset,
            entities=[spec.entity],
            downsampling=1,
            batch_size=int(d["batch_size"]),
            window_size=int(self.window_size if self.window_size is not None else d["window_size"]),
            window_step=int(d["window_step"]),
            test_window_step=int(d["test_window_step"]),
            dataset_root=self.dataset_root,
        )

    def get(self, spec: EntitySpec, group: str):
        group = str(group).lower()
        if group not in self.GROUPS:
            raise ValueError(group)
        key = (spec.key, group)
        if key in self.cache:
            obj = self.cache.pop(key)
            self.cache[key] = obj
            return obj
        from . import datautils
        obj = datautils.load_dataloader_aug(self._args(spec), group=group)
        if obj is None or len(obj) == 0:
            raise RuntimeError(f"empty loader: {spec.key} group={group}")
        self.cache[key] = obj
        while len(self.cache) > self.cache_size:
            old_key, _ = self.cache.popitem(last=False)
            self.iters.pop(old_key, None)
        return obj

    def next_train_batch(self, rng: random.Random):
        datasets = [d for d, entities in self.by_dataset.items() if entities]
        if not datasets:
            raise RuntimeError("no training entities configured")
        ds = rng.choice(datasets)
        spec = rng.choice(self.by_dataset[ds])
        key = (spec.key, "train")
        loader = self.get(spec, "train")
        it = self.iters.get(key) or iter(loader)
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        self.iters[key] = it
        return spec, batch

    def release(self, spec: EntitySpec, group: Optional[str] = None):
        groups = [group] if group else list(self.GROUPS)
        for g in groups:
            key = (spec.key, g)
            self.cache.pop(key, None)
            self.iters.pop(key, None)
