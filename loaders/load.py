"""Feature-only data access for the M3T-HG V25 anomaly benchmarks.

Training and test feature loaders never read ground truth.  Benchmark labels
have one explicit entry point, :func:`load_test_labels_after_inference`, which
the canonical main program calls only after scores and predictions are frozen.
"""

import ast
import glob
import os
from typing import List, Union

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from .dataset import Dataset, Entity


SUPPORTED_DATASETS = ('smd', 'msl', 'smap', 'psm')
NORMAL_SPLIT_POLICY = 'blocked-four-way-v1'

MACHINES = [
    *(f'machine-1-{index}' for index in range(1, 9)),
    *(f'machine-2-{index}' for index in range(1, 10)),
    *(f'machine-3-{index}' for index in range(1, 12)),
]

MSL_CHANNELS = [
    'C-1', 'C-2', 'D-14', 'D-15', 'D-16', 'F-4', 'F-5', 'F-7',
    'F-8', 'M-1', 'M-2', 'M-3', 'M-4', 'M-5', 'M-6', 'M-7',
    'P-10', 'P-11', 'P-14', 'P-15', 'S-2', 'T-12', 'T-13', 'T-4',
    'T-5', 'T-8', 'T-9',
]

# Telemanom has 55 SMAP metadata rows but P-2 occurs twice; these are the
# 54 unique metadata-backed channels.  P-2's two anomaly rows are unioned only
# inside load_test_labels_after_inference, preserving the strict label boundary.
SMAP_CHANNELS = [
    'P-1', 'S-1', 'E-1', 'E-2', 'E-3', 'E-4', 'E-5', 'E-6', 'E-7', 'E-8',
    'E-9', 'E-10', 'E-11', 'E-12', 'E-13', 'A-1', 'D-1', 'P-2',
    'P-3', 'D-2', 'D-3', 'D-4', 'A-2', 'A-3', 'A-4', 'G-1', 'G-2',
    'D-5', 'D-6', 'D-7', 'F-1', 'P-4', 'G-3', 'T-1', 'T-2', 'D-8',
    'D-9', 'F-2', 'G-4', 'T-3', 'D-11', 'D-12', 'B-1', 'G-6', 'G-7', 'P-7',
    'R-1', 'A-5', 'A-6', 'A-7', 'D-13', 'A-8', 'A-9', 'F-3',
]


def _downsampling_factor(value):
    if value is None:
        return 1
    factor = int(value)
    if float(value) != factor or factor < 1:
        raise ValueError('downsampling must be a positive integer')
    return factor


def _entity_list(entities):
    if isinstance(entities, str):
        return [entities]
    if entities is None:
        return []
    return [str(entity) for entity in entities]


def _resolve_subdirectory(root_dir, expected_name):
    root_dir = os.path.normpath(str(root_dir))
    if os.path.basename(root_dir).lower() == expected_name.lower():
        return root_dir
    return os.path.join(root_dir, expected_name)


class _NormalPrefixTransform:
    """Normal-prefix median imputation with optional feature MinMax scaling."""

    def __init__(self, normal_prefix, scale=True):
        matrix = np.asarray(normal_prefix, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
            raise ValueError(
                f'normal_prefix must have shape (time, features), got {matrix.shape}'
            )
        self.fill_values = np.zeros(matrix.shape[1], dtype=np.float32)
        clean = matrix.copy()
        for feature in range(clean.shape[1]):
            finite = np.isfinite(clean[:, feature])
            if finite.any():
                self.fill_values[feature] = float(
                    np.median(clean[finite, feature])
                )
            clean[~finite, feature] = self.fill_values[feature]
        self.scaler = MinMaxScaler() if scale else None
        if self.scaler is not None:
            self.scaler.fit(clean)

    def transform(self, values):
        matrix = np.asarray(values, dtype=np.float32).copy()
        if matrix.ndim != 2 or matrix.shape[1] != self.fill_values.size:
            raise ValueError(
                'Feature matrix is incompatible with the normal-prefix transform'
            )
        for feature, fill_value in enumerate(self.fill_values):
            finite = np.isfinite(matrix[:, feature])
            matrix[~finite, feature] = fill_value
        if self.scaler is not None:
            matrix = self.scaler.transform(matrix)
        return np.asarray(matrix, dtype=np.float32)


def _strict_normal_split_indices(n_time, window_size, holdout_fraction=0.10):
    """Return four disjoint chronological normal-data blocks.

    Each held-out block is longer than one model window, so even short NASA
    entities produce at least two endpoint windows without sharing raw points
    across model selection, score fitting, and threshold calibration.
    """
    n_time = int(n_time)
    window_size = int(window_size)
    if window_size < 2:
        raise ValueError('window_size must be at least two')
    minimum_total = 4 * window_size + 3
    if n_time < minimum_total:
        raise ValueError(
            f'{NORMAL_SPLIT_POLICY} requires at least {minimum_total} normal '
            f'time points for window_size={window_size}; got {n_time}'
        )
    preferred_holdout = max(
        2 * window_size,
        int(np.ceil(n_time * float(holdout_fraction))),
    )
    # Do not let three holdouts consume nearly the whole sequence for short
    # NASA channels.  Preserve up to four model windows for learning whenever
    # the sequence permits it, while every holdout still has > one window.
    largest_feasible_training_floor = n_time - 3 * (window_size + 1)
    training_floor = min(4 * window_size, largest_feasible_training_floor)
    training_floor = max(window_size, training_floor)
    max_holdout = (n_time - training_floor) // 3
    holdout = min(preferred_holdout, max_holdout)
    if holdout <= window_size:
        raise RuntimeError('Unable to allocate independent normal holdout blocks')
    train_end = n_time - 3 * holdout
    select_end = train_end + holdout
    score_fit_end = select_end + holdout
    return train_end, select_end, score_fit_end


def _fit_feature_time_transform(values, fit_end, normalize=True):
    """Fit preprocessing on an explicit strict prefix of an ``(F,T)`` array."""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(f'Expected an (F,T) feature array, got {values.shape}')
    split = int(fit_end)
    if split < 1 or split >= values.shape[1]:
        raise ValueError(
            f'fit_end must be in [1,{values.shape[1] - 1}], got {split}'
        )
    transform = _NormalPrefixTransform(
        values[:, :split].T, scale=bool(normalize)
    )
    return transform, split


def _downsample_features(values, downsampling):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError(f'Expected a non-empty (F,T) array, got {values.shape}')
    factor = _downsampling_factor(downsampling)
    if factor == 1:
        return values
    padding = (factor - values.shape[1] % factor) % factor
    if padding:
        values = np.pad(values, ((0, 0), (padding, 0)), mode='edge')
    return values.reshape(
        values.shape[0], -1, factor
    ).max(axis=2).astype(np.float32)


def _downsample_labels(labels, downsampling):
    labels = (np.asarray(labels).reshape(-1) > 0).astype(np.float32)
    if labels.size == 0:
        raise ValueError('Ground-truth labels must not be empty')
    factor = _downsampling_factor(downsampling)
    if factor == 1:
        return labels
    padding = (factor - labels.size % factor) % factor
    if padding:
        labels = np.pad(labels, (padding, 0), mode='constant')
    return labels.reshape(-1, factor).max(axis=1).astype(np.float32)


def _prepare_normal_series(
        values, window_size, downsampling, normalize, validation):
    """Split raw time first so no transform or pooling block crosses a boundary."""
    values = np.asarray(values, dtype=np.float32)
    raw_window_size = int(window_size) * _downsampling_factor(downsampling)
    train_end, select_end, score_fit_end = _strict_normal_split_indices(
        values.shape[1], raw_window_size
    )
    transform, _ = _fit_feature_time_transform(
        values, train_end, normalize=normalize
    )

    def prepare(part):
        clean = transform.transform(part.T).T
        return _downsample_features(clean, downsampling)

    if validation:
        return (
            prepare(values[:, :train_end]),
            prepare(values[:, train_end:select_end]),
            prepare(values[:, select_end:score_fit_end]),
            prepare(values[:, score_fit_end:]),
        )
    return prepare(values), None


def _prepare_test_series(
        normal_train, test_values, window_size, downsampling, normalize):
    raw_window_size = int(window_size) * _downsampling_factor(downsampling)
    train_end, _, _ = _strict_normal_split_indices(
        np.asarray(normal_train).shape[1], raw_window_size
    )
    transform, _ = _fit_feature_time_transform(
        normal_train, train_end, normalize=normalize
    )
    clean_test = transform.transform(
        np.asarray(test_values, dtype=np.float32).T
    ).T
    return _downsample_features(clean_test, downsampling)


def _read_psm_feature_csv(path, verbose=False):
    if not os.path.isfile(path):
        raise FileNotFoundError(f'PSM feature file not found: {path}')
    frame = pd.read_csv(path).dropna(axis=1, how='all')
    if frame.shape[1] < 1:
        raise ValueError(f'PSM feature file is empty: {path}')
    if frame.shape[1] >= 2:
        first_name = str(frame.columns[0]).strip().lower()
        first_column = frame.iloc[:, 0]
        is_time_column = (
            first_name in {'timestamp', 'time', 'date', 'datetime', 'ts'}
            or first_name.startswith('timestamp')
            or first_name.startswith('datetime')
        )
        if is_time_column or not pd.api.types.is_numeric_dtype(first_column):
            frame = frame.iloc[:, 1:]
    frame = frame.apply(pd.to_numeric, errors='coerce')
    frame = frame.replace([np.inf, -np.inf], np.nan)
    values = frame.to_numpy(dtype=np.float32).T
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError(f'PSM feature matrix is empty after parsing: {path}')
    if verbose:
        print(f'Loaded PSM features: {path}, shape={values.shape}')
    return values


def _read_psm_labels(path, expected_length):
    if not os.path.isfile(path):
        raise FileNotFoundError(f'PSM label file not found: {path}')
    frame = pd.read_csv(path).dropna(axis=1, how='all')
    if frame.shape[1] < 1:
        raise ValueError(f'PSM label file is empty: {path}')
    labels = pd.to_numeric(
        frame.iloc[:, -1], errors='coerce'
    ).replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy()
    labels = (labels.reshape(-1) > 0).astype(np.float32)
    if labels.size != int(expected_length):
        raise ValueError(
            f'PSM feature/label length mismatch: '
            f'{expected_length} != {labels.size}'
        )
    return labels


def _read_smd_features(dataset_root, group, machine, verbose=False):
    csv_path = os.path.join(dataset_root, group, f'{machine}.csv')
    txt_path = os.path.join(dataset_root, group, f'{machine}.txt')
    if os.path.isfile(csv_path):
        values = pd.read_csv(csv_path, header=None).to_numpy().T
        source = csv_path
    elif os.path.isfile(txt_path):
        values = np.loadtxt(txt_path, delimiter=',').T
        source = txt_path
    else:
        raise FileNotFoundError(
            f'SMD {group} feature file not found for {machine}'
        )
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError(f'Invalid SMD feature matrix for {machine}: {values.shape}')
    if verbose:
        print(f'Loaded SMD features: {source}, shape={values.shape}')
    return values


def _read_smd_labels(dataset_root, machine, expected_length):
    csv_path = os.path.join(dataset_root, 'test_label', f'{machine}.csv')
    txt_path = os.path.join(dataset_root, 'test_label', f'{machine}.txt')
    if os.path.isfile(csv_path):
        labels = pd.read_csv(csv_path, header=None).to_numpy().reshape(-1)
    elif os.path.isfile(txt_path):
        labels = np.loadtxt(txt_path, delimiter=',').reshape(-1)
    else:
        raise FileNotFoundError(f'SMD test labels not found for {machine}')
    if labels.size != int(expected_length):
        raise ValueError(
            f'SMD feature/label length mismatch for {machine}: '
            f'{expected_length} != {labels.size}'
        )
    return (labels > 0).astype(np.float32)


def _read_nasa_features(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f'NASA feature file not found: {path}')
    values = np.load(path)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError(f'Invalid NASA feature matrix: {path}, {values.shape}')
    return np.asarray(values, dtype=np.float32).T


def _nasa_candidates(spacecraft):
    spacecraft = str(spacecraft).upper()
    if spacecraft == 'MSL':
        return MSL_CHANNELS
    if spacecraft == 'SMAP':
        return SMAP_CHANNELS
    raise ValueError(
        f'this NASA loader supports MSL and SMAP telemetry, got: {spacecraft}'
    )


def _nasa_allowed_channels(spacecraft):
    return list(_nasa_candidates(spacecraft))


def get_nasa_feature_channels(
        spacecraft, root_dir='./data', include_optional=False):
    """Discover paired channels without opening labeled_anomalies.csv."""
    nasa_root = _resolve_subdirectory(root_dir, 'NASA')
    train = {
        os.path.splitext(os.path.basename(path))[0]
        for path in glob.glob(os.path.join(nasa_root, 'train', '*.npy'))
    }
    test = {
        os.path.splitext(os.path.basename(path))[0]
        for path in glob.glob(os.path.join(nasa_root, 'test', '*.npy'))
    }
    candidates = (
        _nasa_allowed_channels(spacecraft)
        if bool(include_optional) else _nasa_candidates(spacecraft)
    )
    channels = [
        channel for channel in candidates
        if channel in train and channel in test
    ]
    if not channels:
        raise RuntimeError(
            f'No paired {spacecraft} train/test feature channels found under '
            f'{nasa_root}'
        )
    return channels


def _resolve_channels(spacecraft, channels, nasa_root, group):
    requested = _entity_list(channels)
    if not requested:
        requested = get_nasa_feature_channels(spacecraft, nasa_root)
    allowed = set(_nasa_allowed_channels(spacecraft))
    invalid = [channel for channel in requested if channel not in allowed]
    if invalid:
        raise ValueError(f'Unknown {spacecraft} channels: {invalid}')
    missing = [
        channel for channel in requested
        if not os.path.isfile(os.path.join(nasa_root, group, f'{channel}.npy'))
    ]
    if missing:
        raise FileNotFoundError(
            f'{spacecraft} {group} feature files are missing for: {missing}'
        )
    return list(dict.fromkeys(requested))


def load_psm(
        group, entity_name='psm', downsampling=1, root_dir='./data',
        normalize=True, verbose=False, validation=False, window_size=100):
    psm_root = _resolve_subdirectory(root_dir, 'PSM')
    requested = _entity_list(entity_name)
    if not requested or requested in (['0'], ['psm']):
        name = 'psm'
    elif len(requested) == 1 and requested[0].lower() == 'psm':
        name = 'psm'
    else:
        raise ValueError('PSM supports only the psm entity')
    train_path = os.path.join(psm_root, 'train.csv')

    if group == 'train':
        train_values = _read_psm_feature_csv(train_path, verbose=verbose)
        prepared = _prepare_normal_series(
            train_values, window_size, downsampling, normalize, validation
        )
        if validation:
            (
                train_values, selection_values,
                score_fit_values, conformal_values,
            ) = prepared
        else:
            train_values, _ = prepared
        train_dataset = Dataset(
            entities=[Entity(Y=train_values, name=name, verbose=verbose)],
            name='psm-train',
            verbose=verbose,
        )
        if not validation:
            return train_dataset
        selection_dataset = Dataset(
            entities=[Entity(Y=selection_values, name=name, verbose=verbose)],
            name='psm-model-selection',
            verbose=verbose,
        )
        score_fit_dataset = Dataset(
            entities=[Entity(Y=score_fit_values, name=name, verbose=verbose)],
            name='psm-score-fit',
            verbose=verbose,
        )
        conformal_dataset = Dataset(
            entities=[Entity(Y=conformal_values, name=name, verbose=verbose)],
            name='psm-conformal',
            verbose=verbose,
        )
        return (
            train_dataset, selection_dataset,
            score_fit_dataset, conformal_dataset,
        )

    if group == 'test':
        if validation:
            raise ValueError('validation=True is only valid for normal training')
        normal_train = _read_psm_feature_csv(train_path, verbose=False)
        test_values = _read_psm_feature_csv(
            os.path.join(psm_root, 'test.csv'), verbose=verbose
        )
        test_values = _prepare_test_series(
            normal_train, test_values, window_size, downsampling, normalize
        )
        return Dataset(
            entities=[Entity(Y=test_values, name=name, verbose=verbose)],
            name='psm-test',
            verbose=verbose,
        )
    raise ValueError(f'Unknown PSM group: {group}')


def load_smd(
        group, machines=None, downsampling=1, root_dir='./data',
        normalize=True, verbose=False, validation=False, window_size=100):
    dataset_root = _resolve_subdirectory(root_dir, 'ServerMachineDataset')
    machines = MACHINES if not _entity_list(machines) else _entity_list(machines)
    invalid = [machine for machine in machines if machine not in MACHINES]
    if invalid:
        raise ValueError(f'Unknown SMD machines: {invalid}')
    entities = []
    selection_entities = []
    score_fit_entities = []
    conformal_entities = []

    for machine in machines:
        normal_train = _read_smd_features(
            dataset_root, 'train', machine, verbose=verbose and group == 'train'
        )
        if group == 'train':
            prepared = _prepare_normal_series(
                normal_train, window_size, downsampling, normalize, validation
            )
            if validation:
                (
                    values, selection_values,
                    score_fit_values, conformal_values,
                ) = prepared
            else:
                values, _ = prepared
            entities.append(Entity(Y=values, name=machine, verbose=verbose))
            if validation:
                selection_entities.append(Entity(
                    Y=selection_values, name=machine, verbose=verbose))
                score_fit_entities.append(Entity(
                    Y=score_fit_values, name=machine, verbose=verbose))
                conformal_entities.append(Entity(
                    Y=conformal_values, name=machine, verbose=verbose))
        elif group == 'test':
            if validation:
                raise ValueError(
                    'validation=True is only valid for normal training'
                )
            test_values = _read_smd_features(
                dataset_root, 'test', machine, verbose=verbose
            )
            test_values = _prepare_test_series(
                normal_train, test_values, window_size, downsampling, normalize
            )
            entities.append(Entity(
                Y=test_values, name=machine, verbose=verbose
            ))
        else:
            raise ValueError(f'Unknown SMD group: {group}')

    dataset = Dataset(
        entities=entities, name=f'smd-{group}', verbose=verbose
    )
    if not validation:
        return dataset
    return (
        dataset,
        Dataset(entities=selection_entities, name='smd-model-selection',
                verbose=verbose),
        Dataset(entities=score_fit_entities, name='smd-score-fit',
                verbose=verbose),
        Dataset(entities=conformal_entities, name='smd-conformal',
                verbose=verbose),
    )


def _load_nasa(
        group, spacecraft, channels=None, downsampling=1, root_dir='./data',
        normalize=True, verbose=False, validation=False, window_size=100):
    nasa_root = _resolve_subdirectory(root_dir, 'NASA')
    channels = _resolve_channels(spacecraft, channels, nasa_root, group)
    entities = []
    selection_entities = []
    score_fit_entities = []
    conformal_entities = []

    for channel in channels:
        normal_train = _read_nasa_features(
            os.path.join(nasa_root, 'train', f'{channel}.npy')
        )
        if group == 'train':
            prepared = _prepare_normal_series(
                normal_train, window_size, downsampling, normalize, validation
            )
            if validation:
                (
                    values, selection_values,
                    score_fit_values, conformal_values,
                ) = prepared
            else:
                values, _ = prepared
            entities.append(Entity(Y=values, name=channel, verbose=verbose))
            if validation:
                selection_entities.append(Entity(
                    Y=selection_values, name=channel, verbose=verbose))
                score_fit_entities.append(Entity(
                    Y=score_fit_values, name=channel, verbose=verbose))
                conformal_entities.append(Entity(
                    Y=conformal_values, name=channel, verbose=verbose))
        elif group == 'test':
            if validation:
                raise ValueError(
                    'validation=True is only valid for normal training'
                )
            test_values = _read_nasa_features(
                os.path.join(nasa_root, 'test', f'{channel}.npy')
            )
            test_values = _prepare_test_series(
                normal_train, test_values, window_size, downsampling, normalize
            )
            entities.append(Entity(
                Y=test_values, name=channel, verbose=verbose
            ))
        else:
            raise ValueError(f'Unknown NASA group: {group}')

    dataset = Dataset(
        entities=entities,
        name=f'{spacecraft.lower()}-{group}',
        verbose=verbose,
    )
    if not validation:
        return dataset
    return (
        dataset,
        Dataset(entities=selection_entities,
                name=f'{spacecraft.lower()}-model-selection', verbose=verbose),
        Dataset(entities=score_fit_entities,
                name=f'{spacecraft.lower()}-score-fit', verbose=verbose),
        Dataset(entities=conformal_entities,
                name=f'{spacecraft.lower()}-conformal', verbose=verbose),
    )


def load_msl(**kwargs):
    return _load_nasa(spacecraft='MSL', **kwargs)


def load_smap(**kwargs):
    return _load_nasa(spacecraft='SMAP', **kwargs)


def load_data(
        dataset: str,
        group: str,
        entities: Union[str, List[str]],
        downsampling: int = 1,
        root_dir: str = './data',
        normalize: bool = True,
        verbose: bool = False,
        validation: bool = False,
        load_labels: bool = False,
        window_size: int = 100):
    """Load features only; ground truth is forbidden through this interface."""
    if load_labels:
        raise RuntimeError(
            'Feature loaders cannot read labels; use '
            'load_test_labels_after_inference after predictions are frozen'
        )
    dataset = str(dataset).lower()
    group = str(group).lower()
    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(
            f'dataset must be one of {SUPPORTED_DATASETS}, got {dataset!r}'
        )
    if group == 'train' and not validation:
        raise RuntimeError(
            'Strict v5 training requires validation=True so model selection, '
            'score fitting and conformal calibration remain disjoint'
        )
    common = dict(
        group=group,
        downsampling=downsampling,
        root_dir=root_dir,
        normalize=normalize,
        verbose=verbose,
        validation=validation,
        window_size=window_size,
    )
    if dataset == 'psm':
        return load_psm(entity_name=entities, **common)
    if dataset == 'smd':
        return load_smd(machines=entities, **common)
    if dataset == 'msl':
        return load_msl(channels=entities, **common)
    if dataset == 'smap':
        return load_smap(channels=entities, **common)
    raise ValueError(f'unsupported dataset: {dataset}')


def load_test_labels_after_inference(
        dataset, entities, downsampling=1, root_dir='./data'):
    """Read ground truth through the sole post-inference label boundary."""
    dataset = str(dataset).lower()
    requested = _entity_list(entities)
    if not requested:
        raise ValueError('At least one entity is required for label loading')
    result = {}

    if dataset == 'psm':
        if requested not in (['psm'], ['0']):
            raise ValueError('PSM supports only the psm entity')
        psm_root = _resolve_subdirectory(root_dir, 'PSM')
        n_time = _read_psm_feature_csv(
            os.path.join(psm_root, 'test.csv'), verbose=False
        ).shape[1]
        labels = _read_psm_labels(
            os.path.join(psm_root, 'test_label.csv'), n_time
        )
        result['psm'] = _downsample_labels(labels, downsampling)

    elif dataset == 'smd':
        dataset_root = _resolve_subdirectory(
            root_dir, 'ServerMachineDataset'
        )
        for machine in requested:
            n_time = _read_smd_features(
                dataset_root, 'test', machine, verbose=False
            ).shape[1]
            labels = _read_smd_labels(dataset_root, machine, n_time)
            result[machine] = _downsample_labels(labels, downsampling)

    elif dataset in ('msl', 'smap'):
        spacecraft = dataset.upper()
        nasa_root = _resolve_subdirectory(root_dir, 'NASA')
        metadata_path = os.path.join(nasa_root, 'labeled_anomalies.csv')
        if not os.path.isfile(metadata_path):
            raise FileNotFoundError(
                f'NASA metadata file not found: {metadata_path}'
            )
        metadata = pd.read_csv(
            metadata_path,
            usecols=['spacecraft', 'chan_id', 'anomaly_sequences', 'num_values'],
        )
        metadata['spacecraft'] = (
            metadata['spacecraft'].astype(str).str.strip().str.upper()
        )
        metadata['chan_id'] = metadata['chan_id'].astype(str).str.strip()
        for channel in requested:
            n_time = _read_nasa_features(
                os.path.join(nasa_root, 'test', f'{channel}.npy')
            ).shape[1]
            row = metadata.loc[
                (metadata['spacecraft'] == spacecraft)
                & (metadata['chan_id'] == channel)
            ]
            if len(row) < 1:
                raise RuntimeError(
                    f'No metadata row found for {spacecraft}/{channel}'
                )
            declared_lengths = {
                int(value) for value in row['num_values'].tolist()
                if pd.notna(value)
            }
            if declared_lengths and declared_lengths != {n_time}:
                raise RuntimeError(
                    f'Metadata/test length mismatch for {spacecraft}/{channel}: '
                    f'{sorted(declared_lengths)} versus {n_time}'
                )
            labels = np.zeros(n_time, dtype=np.float32)
            # The canonical file contains two P-2 rows.  Unioning all rows is
            # deterministic, preserves every expert-labelled interval, and
            # also works with repaired one-row metadata distributions.
            for encoded_intervals in row['anomaly_sequences'].tolist():
                intervals = ast.literal_eval(str(encoded_intervals))
                for interval in intervals:
                    if (
                        not isinstance(interval, (list, tuple))
                        or len(interval) != 2
                    ):
                        raise ValueError(
                            f'Invalid anomaly interval for {channel}: {interval!r}'
                        )
                    start = int(interval[0])
                    inclusive_end = int(interval[1])
                    if (
                        start < 0
                        or inclusive_end < start
                        or inclusive_end >= n_time
                    ):
                        raise ValueError(
                            f'Out-of-range anomaly interval for {channel}: '
                            f'{interval!r}, length={n_time}'
                        )
                    labels[start:inclusive_end + 1] = 1.0
            result[channel] = _downsample_labels(labels, downsampling)
    else:
        raise ValueError(
            f'dataset must be one of {SUPPORTED_DATASETS}, got {dataset!r}'
        )

    expected_names = ['psm'] if dataset == 'psm' else requested
    missing = [name for name in expected_names if name not in result]
    if missing:
        raise RuntimeError(f'Ground truth was not loaded for: {missing}')
    return result
