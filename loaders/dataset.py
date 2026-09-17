"""Small feature-only dataset containers for the M3T-HG V25 protocol."""

import numpy as np


class Entity:
    def __init__(self, Y, name='entity', X=None, mask=None, verbose=False):
        values = np.asarray(Y, dtype=np.float32)
        if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 1:
            raise ValueError(
                f'Entity.Y must have shape (features,time), got {values.shape}'
            )
        self.Y = values
        self.name = str(name)
        self.verbose = bool(verbose)
        if X is None:
            self.X = None
        else:
            exogenous = np.asarray(X, dtype=np.float32)
            if exogenous.ndim != 2 or exogenous.shape[1] != values.shape[1]:
                raise ValueError('Entity.X must have shape (exogenous,time)')
            self.X = exogenous
        if mask is None:
            self.mask = np.ones_like(values, dtype=np.float32)
        else:
            entity_mask = np.asarray(mask, dtype=np.float32)
            if entity_mask.shape != values.shape:
                raise ValueError('Entity.mask must match Entity.Y')
            self.mask = entity_mask

    @property
    def n_features(self):
        return int(self.Y.shape[0])

    @property
    def n_time(self):
        return int(self.Y.shape[1])


class Dataset:
    def __init__(self, entities, name='dataset', verbose=False):
        self.entities = list(entities)
        if not self.entities or not all(
            isinstance(entity, Entity) for entity in self.entities
        ):
            raise ValueError('Dataset requires at least one Entity')
        feature_counts = {entity.n_features for entity in self.entities}
        if len(feature_counts) != 1:
            raise ValueError('All entities in one Dataset must share feature count')
        self.name = str(name)
        self.verbose = bool(verbose)
        self.n_features = next(iter(feature_counts))
        self.total_time = int(sum(entity.n_time for entity in self.entities))
        self.n_exogenous = int(max(
            (0 if entity.X is None else entity.X.shape[0])
            for entity in self.entities
        ))
