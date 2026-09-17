"""Strict, leakage-free data bridge for M3T-HG V25.

Normal data are consumed through four chronological, disjoint blocks supplied
by ``loaders.load.load_data(validation=True)``:

    train | selection | score_fit | conformal

Test feature loading never touches labels.  The runtime loads ground truth only
after anomaly scores and binary predictions have been frozen to disk.
"""
from __future__ import annotations

import inspect
from typing import Dict

from loaders.load import load_data
from loaders.loader_aug import Loader_aug, FeatureTestLoader

DATAUTILS_BUILD_TAG = "M3T_HG_V25_3LOSS_20260826"

NORMAL_SPLIT_INDEX: Dict[str, int] = {
    "train": 0,
    "selection": 1,
    "score_fit": 2,
    "conformal": 3,
}


def _filter_supported_kwargs(callable_obj, kwargs, *, constructor=False):
    target = callable_obj.__init__ if constructor else callable_obj
    try:
        params = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return dict(kwargs)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params}


def _call_load_data(**kwargs):
    return load_data(**_filter_supported_kwargs(load_data, kwargs, constructor=False))


def _build_loader(loader_cls, **kwargs):
    return loader_cls(**_filter_supported_kwargs(loader_cls, kwargs, constructor=True))


def _common_data_kwargs(dataparams):
    return dict(
        dataset=dataparams.dataset,
        entities=dataparams.entities,
        downsampling=int(getattr(dataparams, "downsampling", 1)),
        root_dir=str(getattr(dataparams, "dataset_root", "./dataset")),
        verbose=False,
        window_size=int(dataparams.window_size),
    )


def _strict_normal_datasets(dataparams):
    loaded = _call_load_data(
        **_common_data_kwargs(dataparams),
        group="train",
        # This scaler is fit only on the strict TRAIN prefix by the supplied
        # feature loader; score_fit/conformal/test therefore remain unseen.
        normalize=True,
        validation=True,
        load_labels=False,
    )
    if not isinstance(loaded, tuple) or len(loaded) < 4:
        raise RuntimeError(
            "V25 strict protocol requires load_data(..., validation=True) to return "
            "(train, selection, score_fit, conformal)."
        )
    return loaded[:4]


def _normal_loader(dataparams, split: str):
    if split not in NORMAL_SPLIT_INDEX:
        raise ValueError(f"unknown strict normal split: {split}")
    datasets = _strict_normal_datasets(dataparams)
    dataset = datasets[NORMAL_SPLIT_INDEX[split]]
    if dataset is None or (hasattr(dataset, "entities") and len(dataset.entities) == 0):
        return None
    dense = split != "train"
    return _build_loader(
        Loader_aug,
        dataset=dataset,
        batch_size=int(dataparams.batch_size),
        window_size=int(dataparams.window_size),
        window_step=(
            int(getattr(dataparams, "test_window_step", 1))
            if dense else int(dataparams.window_step)
        ),
        anomaly_types=["normal"],
        anomaly_types_for_dict=["normal"],
        min_range=1,
        min_features=1,
        max_features=1,
        fast_sampling=False,
        shuffle=(split == "train"),
        verbose=True,
        label_smoothing=False,
        alpha=0.0,
        beta=0.0,
        adaptive_label_smoothing=False,
        correlated_feature_sampling=False,
        use_process_shift_aug=False,
    )


def _feature_test_loader(dataparams, dense: bool):
    dataset = _call_load_data(
        **_common_data_kwargs(dataparams),
        group="test",
        normalize=True,
        validation=False,
        load_labels=False,
    )
    if isinstance(dataset, tuple):
        dataset = dataset[0] if dataset else None
    if dataset is None or (hasattr(dataset, "entities") and len(dataset.entities) == 0):
        return None
    return _build_loader(
        FeatureTestLoader,
        dataset=dataset,
        batch_size=min(int(dataparams.batch_size), 32),
        window_size=int(dataparams.window_size),
        window_step=(
            max(1, int(getattr(dataparams, "test_window_step", 1)))
            if dense else int(dataparams.window_size)
        ),
        shuffle=False,
        verbose=True,
    )


def load_dataloader_aug(
    dataparams,
    anomaly_types=None,
    anomaly_types_for_dict=None,
    group="train",
    build_validation_loader=None,
):
    """Return exactly one loader for the requested strict split.

    ``build_validation_loader`` and anomaly-class arguments are accepted only so
    legacy call sites fail gracefully; they do not alter V25 strict behavior.
    No synthetic anomaly is created here.
    """
    del anomaly_types, anomaly_types_for_dict, build_validation_loader
    group = str(group).lower()
    if group in NORMAL_SPLIT_INDEX:
        return _normal_loader(dataparams, group)
    if group == "test":
        return _feature_test_loader(dataparams, dense=False)
    if group == "test_all":
        return _feature_test_loader(dataparams, dense=True)
    raise ValueError(f"Unsupported dataloader group: {group}")


__all__ = [
    "NORMAL_SPLIT_INDEX",
    "load_dataloader_aug",
    "Loader_aug",
    "FeatureTestLoader",
]
