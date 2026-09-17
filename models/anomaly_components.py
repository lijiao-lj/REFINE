"""Reusable evidence, memory, operator and fusion components for V22-Balanced."""
from __future__ import annotations

import math
import re
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .decoder_heads import LatentOperatorRecognitionHead

def _safe_key(key: str) -> str:
    return re.sub(r'[^0-9A-Za-z_]', '_', str(key))

def soft_ap_loss(scores: torch.Tensor, labels: torch.Tensor, tau: float = 0.05, max_points: int = 384) -> torch.Tensor:
    """Differentiable AP surrogate with hard-negative subsampling.

    This is TRAIN-synthetic only.  It explicitly optimizes positive precision
    against the highest-scoring normal points, which is much closer to PR-AUC
    than BCE under strong class imbalance.
    """
    scores = scores.reshape(-1)
    labels = labels.reshape(-1).float()
    pos = torch.where(labels > 0.5)[0]
    neg = torch.where(labels <= 0.5)[0]
    if pos.numel() == 0 or neg.numel() == 0:
        return scores.new_tensor(0.0)
    half = max(8, int(max_points) // 2)
    if pos.numel() > half:
        pos = pos[torch.randperm(pos.numel(), device=scores.device)[:half]]
    if neg.numel() > half:
        hard = scores[neg].topk(k=half, largest=True).indices
        neg = neg[hard]
    idx = torch.cat([pos, neg], dim=0)
    s = scores[idx]
    y = labels[idx]
    # pair[i,j] ~= 1 when sample j ranks ahead of i.
    pair = torch.sigmoid((s.unsqueeze(0) - s.unsqueeze(1)) / max(float(tau), 1e-4))
    eye = torch.eye(pair.size(0), device=pair.device, dtype=pair.dtype)
    pair = pair * (1.0 - eye)
    rank_all = 1.0 + pair.sum(dim=1)
    rank_pos = 1.0 + (pair * y.unsqueeze(0)).sum(dim=1)
    precision = rank_pos[y > 0.5] / rank_all[y > 0.5].clamp_min(1.0)
    return 1.0 - precision.mean()

def dilate_binary_mask(mask: torch.Tensor, radius: int) -> torch.Tensor:
    if int(radius) <= 0:
        return mask.float()
    r = int(radius)
    return F.max_pool1d(mask.float().unsqueeze(1), kernel_size=2 * r + 1, stride=1, padding=r).squeeze(1)

class RobustEvidenceCalibrator(nn.Module):
    """Monotonic tail calibrator that preserves raw anomaly ranking.

    V20 treats the public anomaly evidence as upper-tail severity by default.
    Lower-tail severity is still exposed separately to the bounded direction
    head, but is no longer folded into ``abs(2F-1)`` where it can invert a
    naturally one-sided deviation score.
    """

    def __init__(self, n_evidence: int = 6, n_quantiles: int = 129):
        super().__init__()
        self.n_evidence = int(n_evidence)
        self.n_quantiles = max(17, int(n_quantiles))
        self.register_buffer("median", torch.zeros(n_evidence))
        self.register_buffer("mad", torch.ones(n_evidence))
        self.register_buffer(
            "quantile_levels",
            (torch.arange(self.n_quantiles, dtype=torch.float32) + 0.5) / (self.n_quantiles + 1.0),
        )
        self.register_buffer("quantiles", torch.zeros(self.n_quantiles, n_evidence))
        self.register_buffer("fitted", torch.tensor(False, dtype=torch.bool))
        # Keep robust-stat and ECDF readiness separate because Stage B/C fits them at different times.
        self.register_buffer("ecdf_fitted", torch.tensor(False, dtype=torch.bool))

    @staticmethod
    def stats_from(raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        flat = raw.detach().reshape(-1, raw.size(-1))
        med = flat.median(dim=0).values
        mad = (flat - med).abs().median(dim=0).values.clamp_min(1e-4)
        return med, mad

    @torch.no_grad()
    def fit(self, raw: torch.Tensor) -> None:
        flat = raw.detach().reshape(-1, raw.size(-1)).float()
        if flat.numel() == 0:
            return
        med, mad = self.stats_from(flat)
        levels = self.quantile_levels.to(device=flat.device, dtype=flat.dtype)
        q = torch.quantile(flat, levels, dim=0)
        # searchsorted requires a non-decreasing sequence.  Repeated normal
        # values are legitimate; a tiny monotonic epsilon avoids zero-width
        # interpolation intervals without changing the empirical ordering.
        eps = torch.arange(self.n_quantiles, device=q.device, dtype=q.dtype).view(-1, 1) * 1e-7
        q = torch.maximum(q + eps, torch.cummax(q + eps, dim=0).values)
        self.median.copy_(med.to(self.median))
        self.mad.copy_(mad.to(self.mad))
        self.quantiles.copy_(q.to(self.quantiles))
        self.fitted.fill_(True)
        self.ecdf_fitted.fill_(True)

    def _empirical_cdf(self, raw: torch.Tensor) -> torch.Tensor:
        levels = self.quantile_levels.to(device=raw.device, dtype=raw.dtype)
        cols = []
        for i in range(raw.size(-1)):
            x = raw[..., i]
            q = self.quantiles[:, i].to(device=raw.device, dtype=raw.dtype)
            idx = torch.searchsorted(q.contiguous(), x.contiguous(), right=False)
            idx = idx.clamp(1, self.n_quantiles - 1)
            lo = idx - 1
            hi = idx
            q_lo = q[lo]
            q_hi = q[hi]
            p_lo = levels[lo]
            p_hi = levels[hi]
            frac = ((x - q_lo) / (q_hi - q_lo).clamp_min(1e-7)).clamp(0.0, 1.0)
            cdf = p_lo + frac * (p_hi - p_lo)
            # Mid-rank ECDF smoothing plus monotone tail extrapolation prevents
            # exact 0/1 saturation *without* tying every extreme test point at
            # the same score.  Tail scales come only from fitted normal data.
            mad_i = self.mad[i].to(device=raw.device, dtype=raw.dtype).clamp_min(1e-6)
            lo_scale = torch.maximum((q[1] - q[0]).abs(), 0.25 * mad_i).clamp_min(1e-6)
            hi_scale = torch.maximum((q[-1] - q[-2]).abs(), 0.25 * mad_i).clamp_min(1e-6)
            lo_tail = levels[0] * torch.exp(((x - q[0]) / lo_scale).clamp(max=0.0))
            hi_tail = levels[-1] + (1.0 - levels[-1]) * (
                1.0 - torch.exp((-(x - q[-1]) / hi_scale).clamp(max=0.0))
            )
            cdf = torch.where(x <= q[0], lo_tail, cdf)
            cdf = torch.where(x >= q[-1], hi_tail, cdf)
            cdf = cdf.clamp(1e-6, 1.0 - 1e-6)
            cols.append(cdf)
        return torch.stack(cols, dim=-1).clamp(0.0, 1.0)

    def rank_coordinate(
        self,
        raw: torch.Tensor,
        stats: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Unbounded monotonic TRAIN-normal rank coordinate.

        Probability calibration and ranking are deliberately separated in V20.7.
        ECDF-like probabilities remain bounded for confidence/threshold logic,
        while this coordinate linearly extrapolates beyond the fitted normal
        quantile range so extreme anomalies never collapse into a shared 0.999...
        tie.  No TEST statistic enters the transform.
        """
        if stats is not None or not bool(self.ecdf_fitted.item()):
            if stats is not None:
                med, mad = stats
            elif bool(self.fitted.item()):
                med, mad = self.median, self.mad
            else:
                med, mad = self.stats_from(raw)
            return (raw - med.view(1, 1, -1)) / (1.4826 * mad.view(1, 1, -1) + 1e-6)

        levels = self.quantile_levels.to(device=raw.device, dtype=raw.dtype)
        ylevels = torch.logit(levels.clamp(1e-5, 1.0 - 1e-5))
        cols = []
        for i in range(raw.size(-1)):
            x = raw[..., i]
            q = self.quantiles[:, i].to(device=raw.device, dtype=raw.dtype)
            idx = torch.searchsorted(q.contiguous(), x.contiguous(), right=False)
            idx_mid = idx.clamp(1, self.n_quantiles - 1)
            lo = idx_mid - 1
            hi = idx_mid
            q_lo, q_hi = q[lo], q[hi]
            y_lo, y_hi = ylevels[lo], ylevels[hi]
            frac = (x - q_lo) / (q_hi - q_lo).clamp_min(1e-7)
            y = y_lo + frac * (y_hi - y_lo)

            mad_i = self.mad[i].to(device=raw.device, dtype=raw.dtype).clamp_min(1e-6)
            lo_dx = torch.maximum((q[1] - q[0]).abs(), 0.25 * mad_i).clamp_min(1e-6)
            hi_dx = torch.maximum((q[-1] - q[-2]).abs(), 0.25 * mad_i).clamp_min(1e-6)
            lo_slope = (ylevels[1] - ylevels[0]) / lo_dx
            hi_slope = (ylevels[-1] - ylevels[-2]) / hi_dx
            lo_y = ylevels[0] + (x - q[0]) * lo_slope
            hi_y = ylevels[-1] + (x - q[-1]) * hi_slope
            y = torch.where(x < q[0], lo_y, y)
            y = torch.where(x > q[-1], hi_y, y)
            cols.append(y)
        return torch.stack(cols, dim=-1)

    def rank_tail_evidence(
        self,
        raw: torch.Tensor,
        stats: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        coord = self.rank_coordinate(raw, stats=stats)
        upper = F.softplus(coord)
        lower = F.softplus(-coord)
        signed = coord / (1.0 + coord.abs())
        return upper, upper, lower, signed

    def bounded_rank_tail_evidence(
        self,
        raw: torch.Tensor,
        stats: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        tau: float = 4.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Strictly monotonic bounded severity built from the V20.7 rank coordinate.

        Unlike ECDF probability severity, this path extrapolates beyond the fitted
        TRAIN-normal quantile range before compression, so extreme anomalies do not
        collapse into shared tail ties.  ``x/(x+tau)`` keeps the public evidence in
        [0,1) without changing the ordering of either tail.
        """
        coord = self.rank_coordinate(raw, stats=stats)
        scale = max(float(tau), 1e-4)
        rank_up = F.softplus(coord)
        rank_lo = F.softplus(-coord)
        upper = (rank_up / (rank_up + scale)).clamp(0.0, 1.0 - 1e-7)
        lower = (rank_lo / (rank_lo + scale)).clamp(0.0, 1.0 - 1e-7)
        signed = (upper - lower).clamp(-1.0, 1.0)
        return upper, upper, lower, signed

    def cdf(
        self,
        raw: torch.Tensor,
        stats: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if stats is None and bool(self.ecdf_fitted.item()):
            return self._empirical_cdf(raw)
        # Differentiable robust fallback used before Stage-B calibration and for
        # the pre-ECDF training phase.
        if stats is not None:
            med, mad = stats
        elif bool(self.fitted.item()):
            med, mad = self.median, self.mad
        else:
            med, mad = self.stats_from(raw)
        z = (raw - med.view(1, 1, -1)) / (1.4826 * mad.view(1, 1, -1) + 1e-6)
        return torch.sigmoid(z.clamp(-12.0, 12.0))

    @staticmethod
    def _bounded_tail_severity(p_tail: torch.Tensor, tau: float = 4.0) -> torch.Tensor:
        severity = -torch.log(p_tail.clamp_min(1e-6))
        return (severity / (severity + float(tau))).clamp(0.0, 1.0)

    def normalize(
        self,
        raw: torch.Tensor,
        stats: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        cdf = self.cdf(raw, stats=stats)
        return self._bounded_tail_severity(1.0 - cdf)

    def signed_deviation(
        self,
        raw: torch.Tensor,
        stats: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Signed diagnostic only: -1 lower-tail, +1 upper-tail."""
        return (2.0 * self.cdf(raw, stats=stats) - 1.0).clamp(-1.0, 1.0)

    def tail_evidence(
        self,
        raw: torch.Tensor,
        stats: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return safe two-sided evidence and its two directional components.

        ``upper`` and ``lower`` are non-negative departures from the normal
        median in opposite tails.  ``two_sided`` is their maximum/sum (only one
        is non-zero), so it exactly matches the historical |2F-1| magnitude.
        The signed value is retained for diagnostics and legacy controls.
        """
        cdf = self.cdf(raw, stats=stats)
        upper = self._bounded_tail_severity(1.0 - cdf)
        lower = self._bounded_tail_severity(cdf)
        # Public evidence is monotonic in the raw score.  Directional lower-tail
        # information remains available to AME without contaminating ranking.
        evidence = upper
        signed = (upper - lower).clamp(-1.0, 1.0)
        return evidence, upper, lower, signed

    def calibration_reliability(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        """Entity-specific evidence stability prior, independent of test data.

        The prior is derived only from the currently fitted normal calibration
        distribution.  It deliberately does *not* use agreement with other
        evidences, so a correct specialist is not punished for disagreeing.
        """
        if not bool(self.fitted.item()):
            return torch.ones(self.n_evidence, dtype=dtype, device=device)
        med = self.median.to(device=device, dtype=dtype).abs()
        mad = self.mad.to(device=device, dtype=dtype).clamp_min(1e-6)
        if bool(self.ecdf_fitted.item()):
            q = self.quantiles.to(device=device, dtype=dtype)
            q25 = q[max(0, int(round(0.25 * (self.n_quantiles - 1))))]
            q75 = q[min(self.n_quantiles - 1, int(round(0.75 * (self.n_quantiles - 1))))]
            spread = (q75 - q25).abs()
        else:
            spread = 1.4826 * mad
        rel_spread = spread / (med + 1.4826 * mad + 1e-4)
        z = (rel_spread - rel_spread.mean()) / rel_spread.std(unbiased=False).clamp_min(1e-4)
        return (0.65 + 0.35 * torch.sigmoid(-z)).clamp(0.55, 1.0)

class FeaturePrototypeMemory(nn.Module):
    """Multi-regime normal feature memory + local tangent bases."""

    def __init__(
        self,
        dim: int,
        max_prototypes: int = 8,
        momentum: float = 0.995,
        tangent_variance: float = 0.90,
        tangent_rank_min: int = 4,
        tangent_rank_max: int = 16,
        boundary_quantile: float = 0.95,
        min_occupancy: float = 0.10,
        min_count: int = 32,
        stability_threshold: float = 0.60,
        stability_repeats: int = 2,
        density_query_strength: float = 0.20,
        min_density_ratio: float = 0.20,
    ):
        super().__init__()
        self.dim = int(dim)
        self.max_prototypes = int(max_prototypes)
        self.momentum = float(momentum)
        self.tangent_variance = float(tangent_variance)
        self.tangent_rank_min = max(1, min(int(tangent_rank_min), self.dim))
        self.tangent_rank_max = max(self.tangent_rank_min, min(int(tangent_rank_max), self.dim))
        self.boundary_quantile = float(boundary_quantile)
        self.min_occupancy = float(min_occupancy)
        self.min_count = int(min_count)
        self.stability_threshold = float(stability_threshold)
        self.stability_repeats = max(1, int(stability_repeats))
        self.density_query_strength = float(density_query_strength)
        self.min_density_ratio = float(min_density_ratio)
        self.last_selection_summary = {}
        self.last_selection_details = {}
        self.register_buffer("prototypes", torch.zeros(self.max_prototypes, self.dim))
        self.register_buffer("counts", torch.zeros(self.max_prototypes))
        self.register_buffer("radius", torch.ones(self.max_prototypes))
        self.register_buffer("median_radius", torch.full((self.max_prototypes,), 0.5))
        self.register_buffer("density_reliability", torch.ones(self.max_prototypes))
        self.register_buffer("tangent_basis", torch.zeros(self.max_prototypes, self.dim, self.tangent_rank_max))
        self.register_buffer("tangent_rank", torch.zeros(self.max_prototypes, dtype=torch.long))
        # V20.7 local-density proxy: diagonal variance in the fitted tangent
        # coordinates plus an orthogonal residual variance.  These statistics
        # reuse the existing TRAIN embeddings; no flow/backbone is added.
        self.register_buffer("tangent_var", torch.ones(self.max_prototypes, self.tangent_rank_max))
        self.register_buffer("orthogonal_var", torch.ones(self.max_prototypes))
        self.register_buffer("active_k", torch.tensor(1, dtype=torch.long))
        self.register_buffer("fitted", torch.tensor(False, dtype=torch.bool))

    def _active(self) -> torch.Tensor:
        return self.prototypes[: max(1, int(self.active_k.item()))]

    def query(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Density-aware regime assignment without creating an extra detector.

        Distance is normalized by each regime's fitted radius and low-density
        regimes receive a small penalty.  The returned distance is still the
        raw Euclidean distance for downstream confidence diagnostics.
        """
        p = self._active()
        dist = torch.cdist(z, p)
        k = p.size(0)
        scale = self.radius[:k].to(z.device, z.dtype).clamp_min(1e-3)
        density = self.density_reliability[:k].to(z.device, z.dtype).clamp_min(0.05)
        cost = dist / scale.unsqueeze(0) - self.density_query_strength * torch.log(density).unsqueeze(0)
        idx = cost.argmin(dim=1)
        d = dist.gather(1, idx.unsqueeze(1)).squeeze(1)
        return d, idx

    def normal_confidence(self, z: torch.Tensor) -> torch.Tensor:
        dist, idx = self.query(z)
        med = self.median_radius[idx].clamp_min(1e-4)
        rad = self.radius[idx].clamp_min(med + 1e-4)
        sigma = (rad - med).clamp_min(1e-3)
        density = self.density_reliability[idx].to(z.device, z.dtype).clamp(0.05, 1.0)
        return (torch.exp(-F.relu(dist - med) / sigma) * density.sqrt()).clamp(0.0, 1.0)

    def density_nll_proxy(self, z: torch.Tensor, idx: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Local tangent/orthogonal density score on the existing prototype bank.

        The score is intentionally a robust NLL *proxy* rather than a new
        normalizing-flow branch.  It distinguishes low-probability directions
        near a prototype center, which radius-only distance cannot represent.
        """
        if idx is None:
            _, idx = self.query(z)
        out = z.new_zeros(z.size(0))
        k_active = max(1, int(self.active_k.item()))
        total_count = self.counts[:k_active].to(z).sum().clamp_min(1.0)
        for i in range(z.size(0)):
            k = int(idx[i].item())
            center = self.prototypes[k].to(z)
            delta = z[i] - center
            r = int(self.tangent_rank[k].item())
            if r > 0:
                U = self.tangent_basis[k, :, :r].to(z)
                coeff = delta @ U
                tv = self.tangent_var[k, :r].to(z).clamp_min(1e-5)
                tangent_term = (coeff.square() / tv).mean()
                orth = delta - coeff @ U.transpose(0, 1)
            else:
                tangent_term = z.new_tensor(0.0)
                orth = delta
            ov = self.orthogonal_var[k].to(z).clamp_min(1e-5)
            orth_term = orth.square().mean() / ov
            prior = (self.counts[k].to(z).clamp_min(1.0) / total_count).clamp_min(1e-6)
            out[i] = 0.5 * tangent_term + 0.5 * orth_term - 0.10 * torch.log(prior)
        return out.clamp_min(0.0)

    def project_to_local_manifold(self, vectors: torch.Tensor, idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project [B,...,C] onto nearest prototype local tangent subspace."""
        original_shape = vectors.shape
        if vectors.dim() == 2:
            vectors = vectors.unsqueeze(1)
        b, n, c = vectors.shape
        p = self.prototypes[idx].unsqueeze(1)
        centered = vectors - p
        residual = torch.empty_like(centered)
        projected = torch.empty_like(centered)
        for i in range(b):
            r = int(self.tangent_rank[idx[i]].item())
            if r <= 0:
                projected[i] = p[i].expand_as(vectors[i])
                residual[i] = centered[i]
            else:
                U = self.tangent_basis[idx[i], :, :r]  # [C,r]
                coeff = centered[i] @ U
                tangent = coeff @ U.transpose(0, 1)
                projected[i] = p[i] + tangent
                residual[i] = centered[i] - tangent
        if len(original_shape) == 2:
            return projected.squeeze(1), residual.squeeze(1)
        return projected, residual

    def project_delta_orthogonal(self, delta: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(delta)
        for i in range(delta.size(0)):
            r = int(self.tangent_rank[idx[i]].item())
            if r <= 0:
                out[i] = delta[i]
            else:
                U = self.tangent_basis[idx[i], :, :r]
                coeff = delta[i] @ U
                out[i] = delta[i] - coeff @ U.transpose(0, 1)
        return out

    @torch.no_grad()
    def update(self, z: torch.Tensor) -> None:
        z = z.detach()
        if not bool(self.fitted.item()) and float(self.counts[0]) == 0.0:
            self.prototypes[0].copy_(z.mean(dim=0))
            self.counts[0] = float(z.size(0))
            d = torch.norm(z - self.prototypes[0], dim=-1)
            self.radius[0] = torch.quantile(d, min(max(self.boundary_quantile, 0.5), 0.999)).clamp_min(0.25)
            self.median_radius[0] = d.median().clamp_min(0.05)
            return
        _, idx = self.query(z)
        for k in range(max(1, int(self.active_k.item()))):
            mask = idx == k
            if mask.any():
                mean = z[mask].mean(dim=0)
                self.prototypes[k].mul_(self.momentum).add_(mean, alpha=1.0 - self.momentum)
                self.counts[k] += float(mask.sum())

    @staticmethod
    def _auto_regime_select(
        x_np: np.ndarray,
        k_max: int,
        seed: int,
        min_occupancy: float = 0.10,
        min_count: int = 32,
        stability_threshold: float = 0.60,
        stability_repeats: int = 2,
        min_density_ratio: float = 0.20,
    ):
        """Select a stable, density-supported normal-regime count in [1, Kmax].

        Raw BIC alone tends to accept small components that model nuisance variation
        rather than reusable normal regimes. The selector keeps BIC as the model-selection
        criterion but rejects K>1 candidates whose smallest component is too small
        or whose assignments are unstable under bootstrap refits.  K=1 remains a
        valid candidate and therefore the procedure stays fully data-driven.
        """
        n, d = x_np.shape
        if n < max(32, int(min_count)):
            center = x_np.mean(axis=0, keepdims=True)
            details = {1: {"bic": 0.0, "accepted": True, "min_occupancy": 1.0, "stability": 1.0}}
            return 1, np.zeros(n, dtype=np.int64), center, {1: 0.0}, details
        try:
            from sklearn.decomposition import PCA
            from sklearn.mixture import GaussianMixture
            from sklearn.metrics import adjusted_rand_score
        except Exception:
            center = x_np.mean(axis=0, keepdims=True)
            details = {1: {"bic": 0.0, "accepted": True, "min_occupancy": 1.0, "stability": 1.0}}
            return 1, np.zeros(n, dtype=np.int64), center, {1: 0.0}, details

        upper = max(1, min(int(k_max), max(1, n // max(1, int(min_count)))))
        pca_dim = max(1, min(16, d, n - 1))
        xp = PCA(n_components=pca_dim, whiten=False, random_state=seed).fit_transform(x_np)
        rng = np.random.RandomState(seed + 193)
        best = None
        scores = {}
        details = {}
        for k in range(1, upper + 1):
            try:
                gm = GaussianMixture(
                    n_components=k, covariance_type="diag", reg_covar=1e-4,
                    random_state=seed + k, n_init=3, max_iter=250,
                )
                labels = gm.fit_predict(xp)
                bic = float(gm.bic(xp))
                scores[k] = bic
                counts = np.bincount(labels, minlength=k)
                occ = counts.astype(np.float64) / max(1, n)
                min_occ = float(occ.min()) if occ.size else 0.0
                enough = bool(counts.min() >= int(min_count) and min_occ >= float(min_occupancy))
                # AUDIT correctness fix: never take a mean over an empty GMM
                # component. Such a candidate is invalid by construction.
                if np.any(counts == 0):
                    details[k] = {
                        "bic": bic, "accepted": False,
                        "min_occupancy": min_occ, "stability": 0.0,
                        "min_count": 0, "density_ratio": 0.0,
                        "density_ok": False, "reason": "empty_component",
                    }
                    continue
                # Density-guided split validation: reject candidate components
                # that only explain a diffuse/low-support tail of otherwise
                # normal TRAIN embeddings.  This is an in-place upgrade of the
                # regime selector, not a separate clustering detector.
                centers_p = np.stack([xp[labels == j].mean(axis=0) for j in range(k)], axis=0)
                density_values = []
                for j in range(k):
                    pts = xp[labels == j]
                    if len(pts) == 0:
                        density_values.append(0.0)
                        continue
                    rad = float(np.median(np.linalg.norm(pts - centers_p[j], axis=1))) + 1e-6
                    density_values.append(float(counts[j]) / max(1.0, float(n)) / rad)
                density_values = np.asarray(density_values, dtype=np.float64)
                positive_density = density_values[density_values > 0]
                if positive_density.size:
                    density_ratio = float(positive_density.min() / max(np.median(positive_density), 1e-12))
                else:
                    density_ratio = 0.0
                density_ok = bool(k == 1 or density_ratio >= float(min_density_ratio))
                stability = 1.0
                if k > 1 and enough:
                    aris = []
                    for r in range(max(1, int(stability_repeats))):
                        boot_idx = rng.choice(n, size=n, replace=True)
                        gm_b = GaussianMixture(
                            n_components=k, covariance_type="diag", reg_covar=1e-4,
                            random_state=seed + 1000 + 37 * k + r, n_init=1, max_iter=200,
                        )
                        gm_b.fit(xp[boot_idx])
                        labels_b = gm_b.predict(xp)
                        aris.append(float(adjusted_rand_score(labels, labels_b)))
                    stability = float(np.mean(aris)) if aris else 0.0
                accepted = (k == 1) or (
                    enough and density_ok and stability >= float(stability_threshold)
                )
                details[k] = {
                    "bic": bic, "accepted": bool(accepted),
                    "min_occupancy": min_occ, "stability": stability,
                    "min_count": int(counts.min()) if counts.size else 0,
                    "density_ratio": density_ratio,
                    "density_ok": bool(density_ok),
                }
                if accepted and (best is None or bic < best[0]):
                    centers = np.stack([x_np[labels == j].mean(axis=0) for j in range(k)], axis=0)
                    best = (bic, k, labels.astype(np.int64), centers)
            except Exception as exc:
                details[k] = {"accepted": False, "error": type(exc).__name__}
                continue
        if best is None:
            center = x_np.mean(axis=0, keepdims=True)
            return 1, np.zeros(n, dtype=np.int64), center, scores or {1: 0.0}, details
        _, k, labels, centers = best
        return int(k), labels, centers, scores, details

    @torch.no_grad()
    def fit_auto(self, embeddings: torch.Tensor, seed: int = 42) -> int:
        x = embeddings.detach().float().cpu()
        x_np = x.numpy()
        k, labels_np, centers_np, selection_scores, selection_details = self._auto_regime_select(
            x_np, self.max_prototypes, seed,
            min_occupancy=self.min_occupancy,
            min_count=self.min_count,
            stability_threshold=self.stability_threshold,
            stability_repeats=self.stability_repeats,
            min_density_ratio=self.min_density_ratio,
        )
        self.last_selection_summary = {int(kk): float(vv) for kk, vv in selection_scores.items()}
        self.last_selection_details = {int(kk): dict(vv) for kk, vv in selection_details.items()}
        self.prototypes.zero_()
        self.counts.zero_()
        self.radius.fill_(1.0)
        self.median_radius.fill_(0.5)
        self.density_reliability.fill_(1.0)
        self.tangent_basis.zero_()
        self.tangent_rank.zero_()
        self.tangent_var.fill_(1.0)
        self.orthogonal_var.fill_(1.0)
        self.active_k.fill_(int(k))
        centers = torch.as_tensor(centers_np, dtype=x.dtype)
        self.prototypes[:k].copy_(centers.to(self.prototypes.device))
        labels = torch.as_tensor(labels_np, dtype=torch.long)
        for j in range(k):
            cluster = x[labels == j]
            if cluster.numel() == 0:
                continue
            self.counts[j] = float(cluster.size(0))
            center = centers[j]
            centered = cluster - center
            d = torch.norm(centered, dim=-1)
            self.radius[j] = torch.quantile(d, min(max(self.boundary_quantile, 0.5), 0.999)).clamp_min(0.10).to(self.radius.device)
            self.median_radius[j] = d.median().clamp_min(0.02).to(self.median_radius.device)
            if cluster.size(0) >= 4:
                cov = centered.transpose(0, 1) @ centered / max(1, cluster.size(0) - 1)
                eigval, eigvec = torch.linalg.eigh(cov)
                order = torch.argsort(eigval, descending=True)
                eigval = eigval[order].clamp_min(0)
                eigvec = eigvec[:, order]
                total = eigval.sum().clamp_min(1e-8)
                csum = torch.cumsum(eigval, dim=0) / total
                r = int(torch.searchsorted(csum, torch.tensor(self.tangent_variance)).item() + 1)
                r = max(self.tangent_rank_min, min(self.tangent_rank_max, r, eigvec.size(1)))
                U = eigvec[:, :r]
                self.tangent_basis[j, :, :r].copy_(U.to(self.tangent_basis.device))
                self.tangent_rank[j] = r
                coeff = centered @ U
                tangent_var = coeff.var(dim=0, unbiased=False).clamp_min(1e-5)
                orth = centered - coeff @ U.transpose(0, 1)
                orth_var = orth.square().mean().clamp_min(1e-5)
                self.tangent_var[j, :r].copy_(tangent_var.to(self.tangent_var.device))
                self.orthogonal_var[j] = orth_var.to(self.orthogonal_var.device)
            else:
                self.orthogonal_var[j] = centered.square().mean().clamp_min(1e-5).to(self.orthogonal_var.device)
        # Relative density combines occupancy and compactness.  It is deliberately
        # bounded away from zero so rare-but-valid normal regimes are downweighted,
        # not deleted.
        counts = self.counts[:k].float().clamp_min(1.0)
        radii = self.radius[:k].float().clamp_min(1e-3)
        log_density = torch.log(counts / counts.sum().clamp_min(1.0)) - torch.log(radii)
        if k > 1:
            zden = (log_density - log_density.mean()) / log_density.std(unbiased=False).clamp_min(1e-4)
            rel = 0.15 + 0.85 * torch.sigmoid(zden)
        else:
            rel = torch.ones_like(log_density)
        self.density_reliability[:k].copy_(rel.to(self.density_reliability))
        self.fitted.fill_(True)
        return int(k)

class RegimeTokenManifoldMemory(nn.Module):
    """Per-global-regime point-token normal manifold.

    Global window embeddings choose an operating regime.  Point-wise anomaly
    geometry is then measured in the *token* latent space using a separate
    center/tangent/radius fitted only from normal TRAIN tokens.  This avoids the
    V10 scale mismatch of dividing token residuals by a window-global radius.
    """

    def __init__(
        self,
        dim: int,
        max_prototypes: int,
        tangent_variance: float = 0.90,
        tangent_rank_min: int = 4,
        tangent_rank_max: int = 16,
        boundary_quantile: float = 0.95,
    ):
        super().__init__()
        self.dim = int(dim)
        self.max_prototypes = int(max_prototypes)
        self.tangent_variance = float(tangent_variance)
        self.tangent_rank_min = max(1, min(int(tangent_rank_min), self.dim))
        self.tangent_rank_max = max(self.tangent_rank_min, min(int(tangent_rank_max), self.dim))
        self.boundary_quantile = float(boundary_quantile)
        self.register_buffer("centers", torch.zeros(self.max_prototypes, self.dim))
        self.register_buffer("counts", torch.zeros(self.max_prototypes))
        self.register_buffer("radius", torch.ones(self.max_prototypes))
        self.register_buffer("median_radius", torch.full((self.max_prototypes,), 0.5))
        self.register_buffer("density_reliability", torch.ones(self.max_prototypes))
        self.register_buffer("tangent_basis", torch.zeros(self.max_prototypes, self.dim, self.tangent_rank_max))
        self.register_buffer("tangent_rank", torch.zeros(self.max_prototypes, dtype=torch.long))
        self.register_buffer("initialized", torch.zeros(self.max_prototypes, dtype=torch.bool))
        self.register_buffer("fitted", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def reset(self):
        self.centers.zero_()
        self.counts.zero_()
        self.radius.fill_(1.0)
        self.median_radius.fill_(0.5)
        self.density_reliability.fill_(1.0)
        self.tangent_basis.zero_()
        self.tangent_rank.zero_()
        self.initialized.zero_()
        self.fitted.fill_(False)

    @torch.no_grad()
    def fit(self, tokens: torch.Tensor, regime_idx: torch.Tensor, active_k: int):
        x = tokens.detach().float().cpu().reshape(-1, self.dim)
        idx = regime_idx.detach().long().cpu().reshape(-1)
        if x.size(0) != idx.numel() or x.numel() == 0:
            raise ValueError("token manifold fit requires aligned non-empty tokens/regime_idx")
        self.reset()
        k_active = max(1, min(int(active_k), self.max_prototypes))
        for k in range(k_active):
            cluster = x[idx == k]
            if cluster.numel() == 0:
                continue
            center = cluster.mean(dim=0)
            centered = cluster - center
            self.centers[k].copy_(center.to(self.centers))
            self.counts[k] = float(cluster.size(0))
            r = 0
            U = None
            if cluster.size(0) >= 4:
                cov = centered.transpose(0, 1) @ centered / max(1, cluster.size(0) - 1)
                eigval, eigvec = torch.linalg.eigh(cov)
                order = torch.argsort(eigval, descending=True)
                eigval = eigval[order].clamp_min(0)
                eigvec = eigvec[:, order]
                total = eigval.sum().clamp_min(1e-8)
                csum = torch.cumsum(eigval, dim=0) / total
                r = int(torch.searchsorted(csum, torch.tensor(self.tangent_variance)).item() + 1)
                # Never request more dimensions than can be estimated from the
                # number of samples in this regime.
                r = max(1, min(self.tangent_rank_max, max(self.tangent_rank_min, r), eigvec.size(1), cluster.size(0) - 1))
                U = eigvec[:, :r]
                self.tangent_basis[k, :, :r].copy_(U.to(self.tangent_basis))
                self.tangent_rank[k] = r
            if U is None:
                residual = centered
            else:
                residual = centered - (centered @ U) @ U.transpose(0, 1)
            dist = residual.norm(dim=-1)
            q = min(max(self.boundary_quantile, 0.50), 0.999)
            self.radius[k] = torch.quantile(dist, q).clamp_min(1e-3).to(self.radius)
            self.median_radius[k] = dist.median().clamp_min(1e-4).to(self.median_radius)
            self.initialized[k] = True
        valid = self.initialized[:k_active]
        if bool(valid.any()):
            counts = self.counts[:k_active][valid].float().clamp_min(1.0)
            radii = self.radius[:k_active][valid].float().clamp_min(1e-3)
            log_density = torch.log(counts / counts.sum().clamp_min(1.0)) - torch.log(radii)
            if log_density.numel() > 1:
                zden = (log_density - log_density.mean()) / log_density.std(unbiased=False).clamp_min(1e-4)
                rel = 0.15 + 0.85 * torch.sigmoid(zden)
            else:
                rel = torch.ones_like(log_density)
            tmp = self.density_reliability[:k_active]
            tmp.fill_(0.15)
            tmp[valid] = rel.to(tmp)
        self.fitted.fill_(bool(valid.any()))

    def project(self, vectors: torch.Tensor, idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        original_shape = vectors.shape
        if vectors.dim() == 2:
            vectors = vectors.unsqueeze(1)
        b, _, _ = vectors.shape
        projected = torch.empty_like(vectors)
        residual = torch.empty_like(vectors)
        for i in range(b):
            k = int(idx[i].item())
            if k >= self.max_prototypes or not bool(self.initialized[k]):
                projected[i].zero_()
                residual[i] = vectors[i]
                continue
            center = self.centers[k].to(vectors.device, vectors.dtype)
            centered = vectors[i] - center
            r = int(self.tangent_rank[k].item())
            if r <= 0:
                tangent = torch.zeros_like(centered)
            else:
                U = self.tangent_basis[k, :, :r].to(vectors.device, vectors.dtype)
                tangent = (centered @ U) @ U.transpose(0, 1)
            projected[i] = center + tangent
            residual[i] = centered - tangent
        if len(original_shape) == 2:
            return projected.squeeze(1), residual.squeeze(1)
        return projected, residual

    def project_delta_orthogonal(self, delta: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        original_shape = delta.shape
        if delta.dim() == 2:
            delta = delta.unsqueeze(1)
        out = torch.empty_like(delta)
        for i in range(delta.size(0)):
            k = int(idx[i].item())
            r = int(self.tangent_rank[k].item()) if k < self.max_prototypes and bool(self.initialized[k]) else 0
            if r <= 0:
                out[i] = delta[i]
            else:
                U = self.tangent_basis[k, :, :r].to(delta.device, delta.dtype)
                out[i] = delta[i] - (delta[i] @ U) @ U.transpose(0, 1)
        if len(original_shape) == 2:
            return out.squeeze(1)
        return out

class RegimeTopologyMemory(nn.Module):
    """Order-invariant TRAIN-only topology reference for each normal regime.

    Earlier versions used a high-momentum EMA over shuffled TRAIN batches.
    That made the fitted topology depend on loader order and allowed the final
    refit to differ from the Stage-B reference even when the backbone was
    frozen.  V11-VP40 stores the exact streaming mean instead; the result is
    deterministic for a fixed backbone and set of normal windows.
    """

    def __init__(self, max_prototypes: int, n_nodes: int, momentum: float = 0.99):
        super().__init__()
        self.max_prototypes = int(max_prototypes)
        self.n_nodes = int(n_nodes)
        # Kept as metadata for checkpoint/config continuity; strict fitting uses
        # the exact running mean below rather than an order-dependent EMA.
        self.momentum = float(momentum)
        self.register_buffer("memory", torch.zeros(self.max_prototypes, self.n_nodes, self.n_nodes))
        self.register_buffer("counts", torch.zeros(self.max_prototypes))
        self.register_buffer("initialized", torch.zeros(self.max_prototypes, dtype=torch.bool))

    @torch.no_grad()
    def reset(self) -> None:
        self.memory.zero_()
        self.counts.zero_()
        self.initialized.zero_()

    @torch.no_grad()
    def update(self, signature: Optional[torch.Tensor], idx: torch.Tensor) -> None:
        if signature is None or signature.size(-1) != self.n_nodes:
            return
        signature = signature.detach()
        idx = idx.detach().long()
        for k0 in torch.unique(idx).tolist():
            k = int(k0)
            if k < 0 or k >= self.max_prototypes:
                continue
            mask = idx == k
            n_new = int(mask.sum().item())
            if n_new <= 0:
                continue
            batch_sum = signature[mask].sum(dim=0).to(self.memory)
            n_old = float(self.counts[k].item())
            total = n_old + float(n_new)
            if n_old <= 0.0:
                self.memory[k].copy_(batch_sum / float(n_new))
            else:
                self.memory[k].mul_(n_old / total).add_(batch_sum, alpha=1.0 / total)
            self.counts[k] = total
            self.initialized[k] = True

    def score(self, signature: Optional[torch.Tensor], idx: torch.Tensor) -> torch.Tensor:
        if signature is None or signature.size(-1) != self.n_nodes:
            return idx.new_zeros((idx.size(0),), dtype=torch.float32)
        ref = self.memory[idx]
        valid = self.initialized[idx].to(signature.dtype)
        diff = torch.sqrt((signature - ref).square().mean(dim=(1, 2)).clamp_min(1e-12))
        return diff * valid

    def node_score(self, signature: Optional[torch.Tensor], idx: torch.Tensor) -> torch.Tensor:
        """Row-wise topology departure, returning [B,N] instead of one window scalar."""
        if signature is None or signature.size(-1) != self.n_nodes:
            return idx.new_zeros((idx.size(0), self.n_nodes), dtype=torch.float32)
        ref = self.memory[idx]
        valid = self.initialized[idx].to(signature.dtype).unsqueeze(-1)
        diff = torch.sqrt((signature - ref).square().mean(dim=-1).clamp_min(1e-12))
        return diff * valid

class AssociationNormalMemory(nn.Module):
    """TRAIN-only stable pair-relation memory (SCRD) with legacy summaries.

    V21.2 preserves pair-specific channel relations instead of collapsing every
    neighbour into a per-channel mean/std.  The legacy summary buffers remain so
    old checkpoints/configs can still be loaded; production SCRD uses robust
    pairwise median/MAD on the most stable TRAIN-normal edges.
    """
    def __init__(self, n_features: int, pair_dim: int = 4, stable_topk: int = 8):
        super().__init__()
        self.n_features = int(n_features)
        self.pair_dim = int(pair_dim)
        self.summary_dim = 2 * self.pair_dim
        self.stable_topk = max(1, min(int(stable_topk), max(1, self.n_features - 1)))
        self.register_buffer("median", torch.zeros(self.n_features, self.summary_dim))
        self.register_buffer("mad", torch.ones(self.n_features, self.summary_dim))
        self.register_buffer("fitted", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("pair_median", torch.zeros(self.n_features, self.n_features, self.pair_dim))
        self.register_buffer("pair_mad", torch.ones(self.n_features, self.n_features, self.pair_dim))
        self.register_buffer("stable_edge_mask", torch.zeros(self.n_features, self.n_features))
        self.register_buffer("pair_fitted", torch.tensor(False, dtype=torch.bool))

    @staticmethod
    def summarize(pair_features: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if pair_features is None:
            return None
        mean = pair_features.mean(dim=2)
        std = pair_features.std(dim=2, unbiased=False)
        return torch.cat([mean, std], dim=-1)

    @torch.no_grad()
    def fit(self, summaries: torch.Tensor):
        x = summaries.detach().reshape(-1, self.n_features, self.summary_dim).float()
        if x.numel() == 0:
            return
        med = x.median(dim=0).values
        mad = (x - med).abs().median(dim=0).values.clamp_min(1e-4)
        self.median.copy_(med.to(self.median)); self.mad.copy_(mad.to(self.mad)); self.fitted.fill_(True)

    @torch.no_grad()
    def fit_pairwise(self, pair_features: torch.Tensor):
        x = pair_features.detach().reshape(-1, self.n_features, self.n_features, self.pair_dim).float()
        if x.numel() == 0:
            return
        med = x.median(dim=0).values
        mad = (x - med).abs().median(dim=0).values.clamp_min(1e-4)
        stability = 1.0 / mad.mean(dim=-1).clamp_min(1e-4)
        eye = torch.eye(self.n_features, device=stability.device, dtype=torch.bool)
        stability = stability.masked_fill(eye, float('-inf'))
        k = min(self.stable_topk, max(1, self.n_features - 1))
        ids = stability.topk(k=k, dim=-1).indices
        mask = torch.zeros_like(stability).scatter_(-1, ids, 1.0)
        mask = mask.masked_fill(eye, 0.0)
        self.pair_median.copy_(med.to(self.pair_median)); self.pair_mad.copy_(mad.to(self.pair_mad))
        self.stable_edge_mask.copy_(mask.to(self.stable_edge_mask)); self.pair_fitted.fill_(True)

    def channel_score(self, pair_features: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if pair_features is None:
            return None
        if bool(self.pair_fitted.item()):
            med = self.pair_median.to(pair_features).unsqueeze(0)
            mad = self.pair_mad.to(pair_features).unsqueeze(0).clamp_min(1e-4)
            z = (pair_features - med).abs() / (1.4826 * mad + 1e-6)
            pair_score = torch.sqrt(z.square().mean(dim=-1).clamp_min(1e-12))
            mask = self.stable_edge_mask.to(pair_score).unsqueeze(0)
            den = mask.sum(dim=-1).clamp_min(1.0)
            mean_stable = (pair_score * mask).sum(dim=-1) / den
            k = min(3, max(1, self.stable_topk))
            masked = pair_score.masked_fill(mask <= 0.0, float('-inf'))
            top = masked.topk(k=k, dim=-1).values
            top = torch.where(torch.isfinite(top), top, torch.zeros_like(top)).mean(dim=-1)
            return 0.65 * top + 0.35 * mean_stable
        summary = self.summarize(pair_features)
        if summary is None:
            return None
        if not bool(self.fitted.item()):
            return summary.new_zeros(summary.shape[:2])
        med = self.median.to(summary).unsqueeze(0); mad = self.mad.to(summary).unsqueeze(0).clamp_min(1e-4)
        z = (summary - med) / (1.4826 * mad + 1e-6)
        return torch.sqrt(z.square().mean(dim=-1).clamp_min(1e-12))

class EntityNormalState(nn.Module):
    """Non-neural normal state for one dataset/entity."""

    SUMMARY_DIM = 18

    def __init__(self, latent_dim: int, n_features: int, window_size: int, cfg: Dict, dataset_id: int):
        super().__init__()
        self.n_features = int(n_features)
        self.window_size = int(window_size)
        self.dataset_id = int(dataset_id)
        self.shared_center_ratio = float(cfg.get("memory_center_shrinkage_ratio", 0.0))
        self.shared_scale_ratio = float(cfg.get("memory_scale_shrinkage_ratio", 1.0))
        self.shared_density_ratio = float(cfg.get("memory_density_shrinkage_ratio", 1.0))
        self.shared_topology_ratio = float(cfg.get("memory_topology_shrinkage_ratio", 0.50))
        self.prototype = FeaturePrototypeMemory(
            dim=latent_dim,
            max_prototypes=int(cfg["prototype_k_max"]),
            momentum=float(cfg["prototype_momentum"]),
            tangent_variance=float(cfg["tangent_explained_variance"]),
            tangent_rank_min=int(cfg["tangent_rank_min"]),
            tangent_rank_max=int(cfg["tangent_rank_max"]),
            boundary_quantile=float(cfg["normal_boundary_quantile"]),
            min_occupancy=float(cfg["prototype_min_occupancy"]),
            min_count=int(cfg["prototype_min_count"]),
            stability_threshold=float(cfg["prototype_stability_threshold"]),
            stability_repeats=int(cfg["prototype_stability_repeats"]),
            density_query_strength=float(cfg.get("density_query_strength", 0.20)),
            min_density_ratio=float(cfg.get("prototype_min_density_ratio", 0.20)),
        )
        self.token_manifold = RegimeTokenManifoldMemory(
            dim=latent_dim,
            max_prototypes=int(cfg["prototype_k_max"]),
            tangent_variance=float(cfg["tangent_explained_variance"]),
            tangent_rank_min=int(cfg["tangent_rank_min"]),
            tangent_rank_max=int(cfg["tangent_rank_max"]),
            boundary_quantile=float(cfg["normal_boundary_quantile"]),
        )
        self.temporal_topology = RegimeTopologyMemory(
            int(cfg["prototype_k_max"]), self.window_size, float(cfg["topology_memory_momentum"])
        )
        self.channel_topology = RegimeTopologyMemory(
            int(cfg["prototype_k_max"]), self.n_features, float(cfg["topology_memory_momentum"])
        )
        self.association_memory = AssociationNormalMemory(
            self.n_features, pair_dim=4, stable_topk=int(cfg.get("scrd_stable_topk", 8))
        )
        self.evidence_calibrator = RobustEvidenceCalibrator(6, int(cfg["evidence_quantiles"]))
        # V20.5 point-first calibration is fitted on TRAIN/SCORE_FIT raw point
        # evidence after overlap aggregation.  Keeping it separate preserves the
        # historical window coordinate for Stage B/C while preventing nonlinear
        # window calibration from reordering final point scores.
        self.point_evidence_calibrator = RobustEvidenceCalibrator(6, int(cfg["evidence_quantiles"]))
        # V20.6: frequency-scale normalization must use TRAIN-normal reference
        # statistics, never the current test window.  The number of FFTs is
        # unchanged; these are tiny statistical buffers only.
        base_fft = int(cfg.get("frequency_n_fft", 32))
        freq_scales = [base_fft] + [int(v) for v in cfg.get("multiscale_frequency_n_ffts", [16, 32, 64]) if int(v) != base_fft]
        # V22 stores independent residual and raw spectral scales.
        self.frequency_scale_count = 2 * len(freq_scales)
        self.register_buffer("frequency_scale_median", torch.zeros(self.frequency_scale_count))
        self.register_buffer("frequency_scale_mad", torch.ones(self.frequency_scale_count))
        self.register_buffer("frequency_scale_stats_fitted", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("feature_median", torch.zeros(self.n_features))
        self.register_buffer("feature_mad", torch.ones(self.n_features))
        self.register_buffer("feature_reliability", torch.ones(self.n_features))
        self.register_buffer("feature_stats_fitted", torch.tensor(False, dtype=torch.bool))
        # V21.2 entity-conditioned external-effect memory.  It is tiny (Kx5)
        # and prevents MSL/SMD entity heterogeneity from being averaged into one
        # globally collapsed operator response.
        _k_eff = int(cfg.get("num_operators", 8))
        self.register_buffer("pre_alod_effect_ema", torch.zeros(_k_eff, 5))
        self.register_buffer("pre_alod_effect_count", torch.zeros(_k_eff))

    @torch.no_grad()
    def reset_frequency_scale_stats(self):
        self.frequency_scale_median.zero_()
        self.frequency_scale_mad.fill_(1.0)
        self.frequency_scale_stats_fitted.fill_(False)

    @torch.no_grad()
    def fit_frequency_scale_stats(self, freq_stack: torch.Tensor):
        # freq_stack [..., S], fitted only from the same capped TRAIN/SCORE_FIT
        # forwards already used by the evidence calibrator.
        flat = freq_stack.detach().reshape(-1, freq_stack.size(-1)).float()
        if flat.numel() == 0:
            return
        if flat.size(-1) != self.frequency_scale_count:
            raise ValueError(
                f"frequency scale count mismatch: got {flat.size(-1)} expected {self.frequency_scale_count}"
            )
        med = flat.median(dim=0).values
        mad = (flat - med).abs().median(dim=0).values.clamp_min(1e-4)
        self.frequency_scale_median.copy_(med.to(self.frequency_scale_median))
        self.frequency_scale_mad.copy_(mad.to(self.frequency_scale_mad))
        self.frequency_scale_stats_fitted.fill_(True)

    @torch.no_grad()
    def fit_feature_stats(self, x_points: torch.Tensor):
        # x_points [N,C]
        med = x_points.median(dim=0).values
        mad = (x_points - med).abs().median(dim=0).values.clamp_min(1e-4)
        zabs = (x_points - med).abs() / (1.4826 * mad + 1e-6)
        q95 = torch.quantile(zabs.float(), 0.95, dim=0).clamp_min(0.25)
        rel = (q95.median() / q95).clamp(0.50, 1.50)
        self.feature_median.copy_(med.to(self.feature_median.device))
        self.feature_mad.copy_(mad.to(self.feature_mad.device))
        self.feature_reliability.copy_(rel.to(self.feature_reliability.device))
        self.feature_stats_fitted.fill_(True)

    def summary(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        k = max(1, int(self.prototype.active_k.item()))
        p = self.prototype.prototypes[:k].to(device=device, dtype=dtype)
        if bool(self.token_manifold.fitted.item()):
            r = self.token_manifold.radius[:k].to(device=device, dtype=dtype)
            tr = self.token_manifold.tangent_rank[:k].to(device=device, dtype=dtype)
        else:
            r = self.prototype.radius[:k].to(device=device, dtype=dtype)
            tr = self.prototype.tangent_rank[:k].to(device=device, dtype=dtype)
        ts = self.temporal_topology.memory[:k].to(device=device, dtype=dtype)
        cs = self.channel_topology.memory[:k].to(device=device, dtype=dtype)
        def offdiag_mean(a):
            if a.size(-1) <= 1:
                return a.mean()
            eye = torch.eye(a.size(-1), device=a.device, dtype=torch.bool).unsqueeze(0)
            vals = a.masked_select(~eye.expand_as(a))
            return vals.mean() if vals.numel() else a.new_tensor(0.0)
        vals = [
            p.mean(), p.std(unbiased=False), p.norm(dim=-1).mean(), p.norm(dim=-1).std(unbiased=False),
            r.mean(), r.std(unbiased=False), r.max(), r.min(),
            tr.mean() / max(1.0, float(self.prototype.dim)),
            p.new_tensor(float(k) / float(self.prototype.max_prototypes)),
            self.prototype.density_reliability[:k].to(device=device, dtype=dtype).mean(),
            self.token_manifold.density_reliability[:k].to(device=device, dtype=dtype).mean(),
            ts.mean(), ts.std(unbiased=False), offdiag_mean(ts),
            cs.mean(), cs.std(unbiased=False), offdiag_mean(cs),
        ]
        return torch.stack(vals)

    def regime_reliability(self, idx: torch.Tensor, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        pd = self.prototype.density_reliability[idx].to(device=device, dtype=dtype)
        if bool(self.token_manifold.fitted.item()):
            td = self.token_manifold.density_reliability[idx].to(device=device, dtype=dtype)
            return torch.sqrt((pd * td).clamp_min(1e-4)).clamp(0.05, 1.0)
        return pd.clamp(0.05, 1.0)

    @torch.no_grad()
    def apply_shared_prior(
        self,
        shared_global_center: torch.Tensor,
        shared_global_radius: torch.Tensor,
        shared_token_center: torch.Tensor,
        shared_token_radius: torch.Tensor,
        shared_density: torch.Tensor,
        shared_temporal_topology: Optional[torch.Tensor],
        shared_channel_topology: Optional[torch.Tensor],
        weight: float,
    ) -> None:
        """Shrink noisy entity statistics toward a TRAIN-only dataset prior.

        Tangent directions remain entity-specific; only low-order location,
        scale, density and topology statistics are shrunk.  The shared weight is
        capped by configuration in the runtime so large entities remain nearly
        unchanged while very small entities receive stabilizing support.
        """
        w = float(min(max(weight, 0.0), 0.95))
        if w <= 0.0:
            return
        # Preserve entity identity: by default the shared prior does not move
        # entity centers at all.  It stabilizes only scale/density/topology,
        # which are the statistics most unreliable for very small entities.
        wc = min(0.95, w * max(0.0, self.shared_center_ratio))
        ws = min(0.95, w * max(0.0, self.shared_scale_ratio))
        wd = min(0.95, w * max(0.0, self.shared_density_ratio))
        wt = min(0.95, w * max(0.0, self.shared_topology_ratio))
        k = max(1, int(self.prototype.active_k.item()))
        gp = shared_global_center.to(self.prototype.prototypes.device, self.prototype.prototypes.dtype)
        gr = shared_global_radius.to(self.prototype.radius.device, self.prototype.radius.dtype)
        tp = shared_token_center.to(self.token_manifold.centers.device, self.token_manifold.centers.dtype)
        tr = shared_token_radius.to(self.token_manifold.radius.device, self.token_manifold.radius.dtype)
        dr = shared_density.to(self.prototype.density_reliability.device, self.prototype.density_reliability.dtype)

        old_gp = self.prototype.prototypes[:k].clone()
        self.prototype.prototypes[:k].mul_(1.0 - wc).add_(gp.view(1, -1), alpha=wc)
        shift_g = (old_gp - gp.view(1, -1)).norm(dim=-1)
        self.prototype.radius[:k].mul_(1.0 - ws).add_(gr.expand(k), alpha=ws)
        self.prototype.radius[:k].add_(0.10 * wc * shift_g.to(self.prototype.radius))
        self.prototype.median_radius[:k].clamp_max_(self.prototype.radius[:k])
        self.prototype.density_reliability[:k].mul_(1.0 - wd).add_(dr.expand(k), alpha=wd)

        if bool(self.token_manifold.fitted.item()):
            valid = self.token_manifold.initialized[:k]
            ids = torch.nonzero(valid, as_tuple=False).reshape(-1)
            if ids.numel():
                old_tc = self.token_manifold.centers[:k].clone()
                shift_t = (old_tc - tp.view(1, -1)).norm(dim=-1)
                self.token_manifold.centers[ids] = (
                    (1.0 - wc) * self.token_manifold.centers[ids] + wc * tp.view(1, -1)
                )
                self.token_manifold.radius[ids] = (
                    (1.0 - ws) * self.token_manifold.radius[ids]
                    + ws * tr
                    + 0.10 * wc * shift_t[ids].to(self.token_manifold.radius)
                )
                self.token_manifold.median_radius[ids] = torch.minimum(
                    self.token_manifold.median_radius[ids], self.token_manifold.radius[ids]
                )
                self.token_manifold.density_reliability[ids] = (
                    (1.0 - wd) * self.token_manifold.density_reliability[ids] + wd * dr
                )

        if shared_temporal_topology is not None:
            st = shared_temporal_topology.to(self.temporal_topology.memory.device, self.temporal_topology.memory.dtype)
            ids = torch.nonzero(self.temporal_topology.initialized[:k], as_tuple=False).reshape(-1)
            if ids.numel():
                self.temporal_topology.memory[ids] = (
                    (1.0 - wt) * self.temporal_topology.memory[ids] + wt * st.unsqueeze(0)
                )
        if shared_channel_topology is not None and shared_channel_topology.shape == self.channel_topology.memory.shape[1:]:
            sc = shared_channel_topology.to(self.channel_topology.memory.device, self.channel_topology.memory.dtype)
            ids = torch.nonzero(self.channel_topology.initialized[:k], as_tuple=False).reshape(-1)
            if ids.numel():
                self.channel_topology.memory[ids] = (
                    (1.0 - wt) * self.channel_topology.memory[ids] + wt * sc.unsqueeze(0)
                )

class EntityMemoryBank(nn.Module):
    def __init__(self, latent_dim: int, window_size: int, cfg: Dict):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.window_size = int(window_size)
        self.cfg = dict(cfg)
        self.states = nn.ModuleDict()
        self._key_map: Dict[str, str] = {}

    def ensure(self, key: str, n_features: int, dataset_id: int) -> EntityNormalState:
        sk = _safe_key(key)
        if sk not in self.states:
            self.states[sk] = EntityNormalState(
                self.latent_dim, int(n_features), self.window_size, self.cfg, int(dataset_id)
            )
            self._key_map[str(key)] = sk
        state = self.states[sk]
        if state.n_features != int(n_features):
            raise ValueError(f"entity {key} channel count changed: {state.n_features} -> {n_features}")
        return state

    def get(self, key: str) -> EntityNormalState:
        sk = self._key_map.get(str(key), _safe_key(key))
        if sk not in self.states:
            raise KeyError(f"entity memory not initialized: {key}")
        return self.states[sk]

    def metadata(self):
        return {
            k: {"safe_key": sk, "n_features": self.states[sk].n_features, "dataset_id": self.states[sk].dataset_id}
            for k, sk in self._key_map.items()
        }

    def restore_metadata(self, metadata):
        for key, info in (metadata or {}).items():
            self.ensure(key, int(info["n_features"]), int(info["dataset_id"]))

class EntityContextEncoder(nn.Module):
    def __init__(self, num_datasets: int, dataset_dim: int, context_dim: int, dropout: float, dataset_dropout: float):
        super().__init__()
        self.dataset_embedding = nn.Embedding(num_datasets, dataset_dim)
        self.dataset_dropout = float(dataset_dropout)
        self.net = nn.Sequential(
            nn.LayerNorm(EntityNormalState.SUMMARY_DIM + dataset_dim),
            nn.Linear(EntityNormalState.SUMMARY_DIM + dataset_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, context_dim),
            nn.LayerNorm(context_dim),
        )

    def forward(self, state: EntityNormalState, dataset_id: torch.Tensor, batch_size: int, dtype, device):
        summary = state.summary(dtype=dtype, device=device).unsqueeze(0).expand(batch_size, -1)
        emb = self.dataset_embedding(dataset_id.long())
        if self.training and self.dataset_dropout > 0:
            keep = (torch.rand((batch_size, 1), device=device) >= self.dataset_dropout).to(emb.dtype)
            emb = emb * keep
        return self.net(torch.cat([summary, emb], dim=-1))

class EntityConditionedALOD(nn.Module):
    def __init__(self, cfg: Dict):
        super().__init__()
        d = int(cfg["latent_dim"])
        k = int(cfg["num_operators"])
        cdim = int(cfg["entity_context_dim"])
        rank = int(cfg["operator_adapter_rank"])
        hidden = int(cfg["operator_router_hidden"])
        self.latent_dim, self.num_operators, self.context_dim = d, k, cdim
        self.router_topk = max(1, min(int(cfg["operator_router_topk"]), k))
        # Stage-B operator routing uses a curriculum: dense early for gradient
        # coverage, top-k mid-stage for specialization, and the exact inference
        # top-k near the end. This removes both early gradient starvation and the
        # V12 dense-train/sparse-test distribution jump.
        self.router_dense_train = bool(cfg.get("operator_router_dense_train", True))
        self.router_curriculum = bool(cfg.get("operator_router_curriculum", True))
        self.router_dense_until = float(cfg.get("operator_router_dense_until", 0.35))
        self.router_mid_until = float(cfg.get("operator_router_mid_until", 0.70))
        self.router_mid_topk = max(1, min(int(cfg.get("operator_router_mid_topk", 4)), k))
        if not (0.0 <= self.router_dense_until <= self.router_mid_until <= 1.0):
            raise ValueError("operator router curriculum requires 0 <= dense_until <= mid_until <= 1")
        self.temperature = float(cfg["operator_temperature"])
        self.unknown_margin = float(cfg["operator_unknown_margin"])
        self.unknown_temperature = float(cfg["operator_unknown_temperature"])
        self.structural_weight = float(cfg.get("operator_structural_weight", 0.65))
        self.learned_weight = float(cfg.get("operator_learned_weight", 0.35))
        self.known_match_mix = float(cfg.get("operator_known_match_mix", 0.50))
        self.unknown_density_weight = float(cfg.get("unknown_density_weight", 0.50))
        self.time_ratio_min = float(cfg["operator_time_ratio_min"])
        self.time_ratio_max = float(cfg["operator_time_ratio_max"])
        self.feature_ratio_max = float(cfg["operator_feature_ratio_max"])
        self.boundary_inner = float(cfg["boundary_inner_scale"])
        self.boundary_outer = float(cfg["boundary_outer_scale"])
        self.boundary_cap = float(cfg["boundary_hard_cap"])
        self.direction_temperature = float(cfg["operator_direction_temperature"])
        self.operator_soft_target_mix = float(cfg.get("operator_soft_target_mix", 0.25))
        self.operator_soft_target_temperature = float(cfg.get("operator_soft_target_temperature", 0.15))
        self.operator_anchor_weight = float(cfg.get("operator_anchor_weight", 0.35))
        self.operator_identity_residual_ratio_max = float(cfg.get("operator_identity_residual_ratio_max", 0.35))
        self.operator_local_separation_margin = float(cfg.get("operator_local_separation_margin", 0.65))
        self.operator_local_separation_mix = float(cfg.get("operator_local_separation_mix", 0.50))
        self.operator_bank_ema_enabled = bool(cfg.get("operator_bank_ema_enabled", True))
        self.operator_bank_ema = float(cfg.get("operator_bank_ema", 0.005))
        self.operator_bank_ema_min_confidence = float(cfg.get("operator_bank_ema_min_confidence", 0.50))
        self.density_geometry_strength = float(cfg.get("density_geometry_strength", 0.25))
        self.unknown_entropy_weight = float(cfg.get("unknown_entropy_weight", 0.75))
        self.boundary_curriculum_shift = float(cfg.get("boundary_curriculum_shift", 0.04))
        self.selection_boundary_inner = float(cfg.get("selection_boundary_inner_scale", 1.001))
        self.selection_boundary_outer = float(cfg.get("selection_boundary_outer_scale", 1.025))
        self.selection_time_ratio_min = float(cfg.get("selection_time_ratio_min", 0.02))
        self.selection_time_ratio_max = float(cfg.get("selection_time_ratio_max", 0.10))
        self.selection_feature_ratio_max = float(cfg.get("selection_feature_ratio_max", 0.25))
        self.selection_normality_preference = float(cfg.get("selection_normality_preference", 2.0))
        self.synthetic_min_radial_step = float(cfg.get("synthetic_min_radial_step", 0.005))
        self.progress = 0.0
        self.topology_dim = 4
        self.mcr_enabled = bool(cfg.get("pre_alod_mcr_enabled", False))
        self.mcr_mechanism_mix = float(cfg.get("pre_alod_mcr_mechanism_mix", 0.75))
        self.mcr_residual_ratio = float(cfg.get("pre_alod_mcr_residual_ratio", 0.25))
        self.mcr_frequency_cycles_min = float(cfg.get("pre_alod_mcr_frequency_cycles_min", 1.5))
        self.mcr_frequency_cycles_max = float(cfg.get("pre_alod_mcr_frequency_cycles_max", 4.0))
        self.mcr_lag_max = max(1, int(cfg.get("pre_alod_mcr_lag_max", 8)))

        self.global_operator = nn.Parameter(torch.randn(k, d) * (d ** -0.5))
        # V19 Knowledge-First mechanism bank.  Each operator owns both a latent
        # identity and a learned composition over manifold / temporal-HG /
        # channel-HG primitives.  ``operator_effect_code`` stores the expected
        # six-evidence response signature and is trained only from realized,
        # quality-screened synthetic samples.
        primitive_init = torch.full((k, 3), -0.5)
        for _i in range(k):
            primitive_init[_i, _i % 3] = 1.0
        self.operator_primitive_logits = nn.Parameter(primitive_init)
        # V21 PRE-ALOD keeps the legacy learnable effect code only for checkpoint
        # compatibility/audit.  The production path learns realized effects from
        # rank-normalized detector responses and stores them in an EMA memory,
        # preventing the generator and an effect-code parameter from drifting
        # together toward a self-consistent but physically collapsed solution.
        self.operator_effect_code = nn.Parameter(torch.randn(k, 6) * 0.02)
        self.pre_alod_enabled = bool(cfg.get("pre_alod_enabled", False))
        self.pre_effect_ema_decay = float(cfg.get("pre_alod_effect_ema_decay", 0.95))
        self.pre_effect_sep_margin = float(cfg.get("pre_alod_effect_separation_margin", 0.65))
        self.pre_effect_collision_target = float(cfg.get("pre_alod_effect_collision_target", 0.35))
        self.pre_effect_collision_power = float(cfg.get("pre_alod_effect_collision_power", 2.0))
        # Keep a 6-D buffer for checkpoint compatibility, but V21.1 treats only
        # dimensions 0..4 as external observers.  Dimension 5 (ALOD itself) is
        # forced to zero so the scorer cannot prove its own mechanism separation.
        self.pre_effect_observer_dims = 5
        self.register_buffer("realized_effect_ema", torch.zeros(k, 6), persistent=True)
        self.register_buffer("realized_effect_count", torch.zeros(k), persistent=True)
        self.operator_identity_floor = float(cfg.get("operator_identity_floor", 0.50))
        self.operator_topology_primitive_scale = float(cfg.get("operator_topology_primitive_scale", 0.60))
        self.operator_mechanism_similarity_margin = float(cfg.get("operator_mechanism_similarity_margin", 0.75))
        self.context_proj = nn.Sequential(nn.LayerNorm(cdim), nn.Linear(cdim, rank), nn.GELU())
        self.adapter = nn.Parameter(torch.randn(k, rank, d) * 0.02)
        self.residual_token = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.GELU())
        self.residual_attention = nn.Linear(hidden, 1)
        self.router = nn.Sequential(
            nn.LayerNorm(hidden + cdim + self.topology_dim), nn.Linear(hidden + cdim + self.topology_dim, hidden), nn.GELU(), nn.Linear(hidden, k)
        )
        self.anomaly_head = nn.Sequential(
            nn.LayerNorm(hidden + cdim + 5 + self.topology_dim),
            nn.Linear(hidden + cdim + 5 + self.topology_dim, int(cfg["operator_anomaly_hidden"])),
            nn.GELU(), nn.Dropout(0.10), nn.Linear(int(cfg["operator_anomaly_hidden"]), 1),
        )
        gen_hidden = int(cfg["operator_generator_hidden"])
        self.context_to_latent = nn.Linear(cdim, d)
        self.topology_to_latent = nn.Linear(self.topology_dim, d)
        self.generator = nn.Sequential(
            nn.LayerNorm(d * 4), nn.Linear(d * 4, gen_hidden), nn.GELU(), nn.Linear(gen_hidden, gen_hidden), nn.GELU()
        )
        self.delta_head = nn.Linear(gen_hidden, d)
        self.time_mask_head = nn.Linear(gen_hidden, 1)
        self.feature_mask_head = nn.Linear(gen_hidden, d)
        self.strength_head = nn.Linear(gen_hidden, 1)
        self.operator_head = LatentOperatorRecognitionHead(d, k, hidden=96, dropout=0.05)

    def set_progress(self, progress: float):
        self.progress = float(min(max(progress, 0.0), 1.0))

    def adapted_operators(self, context: torch.Tensor) -> torch.Tensor:
        h = self.context_proj(context)
        delta = torch.einsum("br,krd->bkd", h, self.adapter)
        return F.normalize(self.global_operator.unsqueeze(0) + delta, dim=-1)

    @staticmethod
    def _soft_ce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return -(target * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()

    def _residual_summary(self, residual: torch.Tensor):
        h = self.residual_token(residual)
        w = torch.softmax(self.residual_attention(h).squeeze(-1), dim=1)
        return (h * w.unsqueeze(-1)).sum(dim=1), h

    def _active_router_topk(self) -> int:
        """Return the Stage-B routing support size for the current curriculum."""
        if not self.training:
            return self.router_topk
        if not self.router_dense_train:
            return self.router_topk
        if not self.router_curriculum:
            return self.num_operators
        if self.progress < self.router_dense_until:
            return self.num_operators
        if self.progress < self.router_mid_until:
            return self.router_mid_topk
        return self.router_topk

    def _sparse_router(self, summary: torch.Tensor, context: torch.Tensor, topology_context: torch.Tensor):
        logits = self.router(torch.cat([summary, context, topology_context], dim=-1))
        dense_prob = torch.softmax(logits / max(self.temperature, 1e-4), dim=-1)
        active_topk = self._active_router_topk()
        if active_topk >= self.num_operators:
            return dense_prob, logits, active_topk, dense_prob
        _, idx = dense_prob.topk(active_topk, dim=-1)
        mask = torch.zeros_like(dense_prob).scatter_(-1, idx, 1.0)
        sparse = dense_prob * mask
        sparse = sparse / sparse.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        # IMPORTANT: sparse routing is the inference mechanism, but it must not be
        # the only posterior used for Stage-B supervision.  Once a target class
        # falls outside top-k, sparse+clamp gives that class effectively zero
        # gradient.  We therefore return both sparse and dense distributions.
        return sparse, logits, active_topk, dense_prob

    def analyze(self, tokens: torch.Tensor, state: EntityNormalState, context: torch.Tensor, topology_context: torch.Tensor, proto_idx: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        z_global = tokens.mean(dim=1)
        if proto_idx is None:
            _, proto_idx = state.prototype.query(z_global)
        if not bool(state.token_manifold.fitted.item()):
            raise RuntimeError(
                "V22 requires a TRAIN-fitted token manifold before EC-ALOD analysis."
            )
        projected, residual = state.token_manifold.project(tokens, proto_idx)
        radius = state.token_manifold.radius[proto_idx].clamp_min(1e-3).unsqueeze(-1)
        residual_norm = residual.norm(dim=-1)
        regime_reliability = state.regime_reliability(proto_idx, tokens.dtype, tokens.device)
        # ``raw_deviation`` is the exact radius-normalized manifold distance.
        # Keep it before density correction so synthetic boundary realization
        # can be supervised against the generator's intended shell.
        raw_deviation = residual_norm / radius
        deviation = raw_deviation * (
            1.0 + self.density_geometry_strength * (1.0 - regime_reliability).unsqueeze(-1)
        )
        geometry = torch.sigmoid((deviation - 1.0) / 0.25)

        operators = self.adapted_operators(context)
        # Operators are defined in the local normal-space complement.  This turns
        # operator identity into a structured *departure from normality* instead
        # of an arbitrary latent direction.
        if not bool(state.token_manifold.fitted.item()):
            raise RuntimeError(
                "V22 requires a TRAIN-fitted token manifold before operator analysis."
            )
        operators = state.token_manifold.project_delta_orthogonal(operators, proto_idx)
        operators = F.normalize(operators, dim=-1)
        rdir = F.normalize(residual, dim=-1)
        # Operators are directional departure mechanisms.  Positive cosine
        # denotes a known mechanism; the opposite direction is not silently
        # folded into the same class and is instead handled by the UNKNOWN path.
        similarity = F.relu(torch.einsum("btd,bkd->btk", rdir, operators)).clamp(0.0, 1.0)
        summary, token_h = self._residual_summary(residual)
        router_prob, router_logits, router_active_topk, router_dense_prob = self._sparse_router(
            summary, context, topology_context
        )
        match_logits = torch.log(similarity.clamp_min(1e-5)) / max(self.temperature, 1e-4)
        posterior = torch.softmax(match_logits + torch.log(router_prob.clamp_min(1e-5)).unsqueeze(1), dim=-1)
        # Dense training posterior has support on every operator.  The sparse
        # posterior above remains the exact inference path used by anomaly_score.
        posterior_dense = torch.softmax(
            match_logits + torch.log(router_dense_prob.clamp_min(1e-5)).unsqueeze(1), dim=-1
        )
        max_sim = similarity.max(dim=-1).values
        route_match = (posterior * similarity).sum(dim=-1)
        entropy = -(posterior * torch.log(posterior.clamp_min(1e-8))).sum(dim=-1) / math.log(max(2, self.num_operators))
        # Structural open-set logic.  A point is known-anomalous only when it
        # leaves the local normal manifold *and* matches a learned departure
        # operator.  A point is unknown-anomalous when it leaves the manifold
        # but no learned operator explains that departure.
        known_match = (
            self.known_match_mix * max_sim
            + (1.0 - self.known_match_mix) * route_match
        ).clamp(0.0, 1.0)
        known_score = (geometry * known_match).clamp(0.0, 1.0)
        unknown_logit = (
            (self.unknown_margin - max_sim) / max(self.unknown_temperature, 1e-4)
            + self.unknown_entropy_weight * (entropy - 0.5)
            + self.unknown_density_weight * (1.0 - regime_reliability).unsqueeze(-1)
        )
        unknown_base = torch.sigmoid(unknown_logit)
        unknown_prob = (geometry * unknown_base).clamp(0.0, 1.0)
        structural = (1.0 - (1.0 - known_score) * (1.0 - unknown_prob)).clamp(0.0, 1.0)

        anomaly_input = torch.cat([
            token_h,
            context.unsqueeze(1).expand(-1, tokens.size(1), -1),
            topology_context.unsqueeze(1).expand(-1, tokens.size(1), -1),
            deviation.unsqueeze(-1), max_sim.unsqueeze(-1), route_match.unsqueeze(-1),
            unknown_prob.unsqueeze(-1), entropy.unsqueeze(-1),
        ], dim=-1)
        learned = torch.sigmoid(self.anomaly_head(anomaly_input).squeeze(-1))
        denom = max(1e-8, self.structural_weight + self.learned_weight)
        score = (
            self.structural_weight * structural + self.learned_weight * learned
        ) / denom
        score = score.clamp(0.0, 1.0)
        # V18 separates mechanism-ID certainty from anomaly-space certainty.
        # SMD showed the old aggregate confidence could be anti-correlated with
        # operator evidence quality, because UNKNOWN anomalies are legitimate
        # even when no known operator identity is confident.
        operator_id_confidence = ((1.0 - entropy) * max_sim).clamp(0.0, 1.0)
        operator_anomaly_confidence = torch.maximum(known_score, unknown_prob).clamp(0.0, 1.0)
        operator_confidence = operator_anomaly_confidence  # backward-compatible alias
        energy_w = torch.softmax(deviation, dim=1)
        window_operator_prob = (posterior * energy_w.unsqueeze(-1)).sum(dim=1)
        return {
            "projected": projected,
            "residual": residual,
            "residual_norm": residual_norm,
            "raw_deviation": raw_deviation,
            "deviation": deviation,
            "geometry_score": geometry,
            "adapted_operators": operators,
            "operator_similarity": similarity,
            "operator_posterior_point": posterior,
            "operator_posterior_dense_point": posterior_dense,
            "operator_prob": window_operator_prob,
            "router_prob": router_prob,
            "router_dense_prob": router_dense_prob,
            "router_logits": router_logits,
            "router_active_topk": tokens.new_tensor(float(router_active_topk)),
            "known_match": known_match,
            "known_score": known_score,
            "unknown_base": unknown_base,
            "unknown_prob": unknown_prob,
            "structural_score": structural,
            "operator_confidence": operator_confidence,
            "operator_id_confidence": operator_id_confidence,
            "operator_anomaly_confidence": operator_anomaly_confidence,
            "anomaly_prob": learned,
            "anomaly_score": score,
            "proto_idx": proto_idx,
            "regime_reliability": regime_reliability,
        }

    @staticmethod
    def _st_topk_mask(score: torch.Tensor, k: int, dim: int):
        k = max(1, min(int(k), score.size(dim)))
        soft = torch.sigmoid(score)
        idx = soft.topk(k=k, dim=dim).indices
        hard = torch.zeros_like(soft).scatter_(dim, idx, 1.0)
        return hard.detach() - soft.detach() + soft

    def generate(
        self, tokens: torch.Tensor, state: EntityNormalState, context: torch.Tensor,
        topology_context: torch.Tensor, mode: str = "train",
        temporal_break: Optional[torch.Tensor] = None,
        channel_break: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Mechanism-constrained adaptive latent anomaly generator.

        V21.2 fixes the semantic identity of the first six mechanisms and lets
        the neural generator adapt only location, duration, affected latent
        features and residual direction.  This prevents all operators from
        converging to the same easiest channel-HG perturbation.
        """
        b, t, d = tokens.shape
        z_global = tokens.mean(dim=1)
        _, proto_idx = state.prototype.query(z_global)
        operators = self.adapted_operators(context)
        if not bool(state.token_manifold.fitted.item()):
            raise RuntimeError("V22 requires a TRAIN-fitted token manifold before operator generation.")
        operators = F.normalize(state.token_manifold.project_delta_orthogonal(operators, proto_idx), dim=-1)
        if self.training and b >= self.num_operators:
            offset = int(torch.randint(0, self.num_operators, (1,), device=tokens.device).item())
            op_idx = (torch.arange(b, device=tokens.device) + offset) % self.num_operators
        else:
            op_idx = torch.randint(0, self.num_operators, (b,), device=tokens.device)
        mechanism_id = torch.remainder(op_idx, 8)
        op = operators[torch.arange(b, device=tokens.device), op_idx]
        c_lat = self.context_to_latent(context); topo_lat = self.topology_to_latent(topology_context)
        h = self.generator(torch.cat([
            tokens, op.unsqueeze(1).expand(-1, t, -1),
            c_lat.unsqueeze(1).expand(-1, t, -1), topo_lat.unsqueeze(1).expand(-1, t, -1),
        ], dim=-1))
        raw_delta = self.delta_head(h)
        strength = torch.sigmoid(self.strength_head(h.mean(dim=1))).clamp(0.0, 1.0).view(b, 1, 1)
        time_logits = self.time_mask_head(h).squeeze(-1)
        feat_logits = self.feature_mask_head(h.mean(dim=1))
        if not (torch.isfinite(raw_delta).all() and torch.isfinite(time_logits).all() and torch.isfinite(feat_logits).all()):
            raise FloatingPointError("PRE-ALOD MCR generated non-finite controls")
        hard_selection = str(mode).lower() in {"selection", "selection_hard", "hard"}
        _, clean_residual = state.token_manifold.project(tokens, proto_idx)
        radius = state.token_manifold.radius[proto_idx].clamp_min(1e-3).view(b, 1)
        clean_norm = clean_residual.norm(dim=-1)
        clean_deviation = clean_norm / radius
        if hard_selection:
            time_logits = time_logits - self.selection_normality_preference * F.relu(clean_deviation.detach() - 0.85)

        base_time_min = self.selection_time_ratio_min if hard_selection else self.time_ratio_min
        base_time_max = self.selection_time_ratio_max if hard_selection else self.time_ratio_max
        feature_cap = self.selection_feature_ratio_max if hard_selection else self.feature_ratio_max
        tm, fm, envelopes, analytic_conf = [], [], [], []
        for i in range(b):
            mid = int(mechanism_id[i].detach().item())
            s_i = float(strength[i].detach().reshape(-1)[0].item())
            # Mechanism-specific support: point is sparse, segment/trend/frequency
            # are contiguous, relation/lag use a moderate causal context window.
            if self.mcr_enabled and mid == 0:  # point
                kt = 1
            elif self.mcr_enabled and mid == 3:  # frequency needs several cycles
                rt = max(0.18, base_time_min + (base_time_max - base_time_min) * s_i)
                kt = max(5, min(t, int(round(t * min(0.60, rt * 2.0)))))
            elif self.mcr_enabled and mid in {4, 5}:
                rt = max(0.08, base_time_min + (base_time_max - base_time_min) * s_i)
                kt = max(3, min(t, int(round(t * min(0.35, rt * 1.4)))))
            else:
                rt = base_time_min + (base_time_max - base_time_min) * s_i
                kt = max(1, min(t, int(round(t * rt))))
            kf = max(1, min(d, int(round(d * min(feature_cap, 0.05 + 0.35 * s_i)))))
            soft_t = torch.sigmoid(time_logits[i:i+1])
            center = int(soft_t.detach().argmax(dim=1).item())
            lo = max(0, min(t - kt, center - kt // 2)); hi = lo + kt
            hard_t = torch.zeros_like(soft_t); hard_t[:, lo:hi] = 1.0
            tm.append(hard_t.detach() - soft_t.detach() + soft_t)
            fm.append(self._st_topk_mask(feat_logits[i:i+1], kf, dim=1))
            u = torch.linspace(0.0, 1.0, kt, device=tokens.device, dtype=tokens.dtype)
            if self.mcr_enabled and mid == 0:
                env = torch.ones_like(u)
            elif self.mcr_enabled and mid == 2:  # trend/drift
                env = 0.15 + 0.85 * u
            elif self.mcr_enabled and mid == 3:  # frequency amplitude modulation
                cyc = self.mcr_frequency_cycles_min + (self.mcr_frequency_cycles_max-self.mcr_frequency_cycles_min) * s_i
                phase = float((int(op_idx[i].detach()) % 4) * math.pi / 2.0)
                env = 0.25 + 0.75 * (0.5 + 0.5 * torch.sin(2.0 * math.pi * cyc * u + phase))
            elif self.mcr_enabled and mid == 5:  # lag violation: emphasize shifted boundaries
                env = 0.35 + 0.65 * torch.sin(math.pi * u).clamp_min(0.0)
            elif self.mcr_enabled and mid == 1:
                env = torch.ones_like(u)
            else:
                env = 0.30 + 0.70 * torch.sin(math.pi * u).clamp_min(0.0)
            full = torch.zeros((1,t), device=tokens.device, dtype=tokens.dtype); full[:,lo:hi] = env
            envelopes.append(full); analytic_conf.append(tokens.new_tensor(1.0 if mid < 6 else 0.65))
        time_mask = torch.cat(tm, dim=0).unsqueeze(-1)
        segment_envelope = torch.cat(envelopes, dim=0).unsqueeze(-1)
        feat_mask = torch.cat(fm, dim=0).unsqueeze(1)

        free_delta = state.token_manifold.project_delta_orthogonal(raw_delta * feat_mask, proto_idx)
        op_tokens = op.unsqueeze(1).expand_as(free_delta)
        along = (free_delta * op_tokens).sum(dim=-1, keepdim=True) * op_tokens
        free_perp = F.normalize(free_delta - along, dim=-1)
        zero_break = torch.zeros_like(op_tokens)
        temp_break = zero_break if temporal_break is None else temporal_break.to(op_tokens)
        ch_break = zero_break if channel_break is None else channel_break.to(op_tokens)
        temp_break = F.normalize(state.token_manifold.project_delta_orthogonal(temp_break * feat_mask, proto_idx), dim=-1)
        ch_break = F.normalize(state.token_manifold.project_delta_orthogonal(ch_break * feat_mask, proto_idx), dim=-1)

        # Fixed mechanism basis.  Composite operators 6/7 retain a learned
        # mixture, but the six named mechanisms cannot silently change identity.
        dirs=[]; primitive_rows=[]
        learned_primitive = torch.softmax(self.operator_primitive_logits[op_idx], dim=-1)
        for i in range(b):
            mid=int(mechanism_id[i].detach().item())
            oi=op_tokens[i]; fi=free_perp[i]; ti=temp_break[i]; ci=ch_break[i]
            if not self.mcr_enabled:
                w=learned_primitive[i]; di=w[0]*oi + self.operator_topology_primitive_scale*w[1]*ti + self.operator_topology_primitive_scale*w[2]*ci + self.mcr_residual_ratio*fi
                prim=w
            elif mid in {0,1,2,3}:
                di=self.mcr_mechanism_mix*oi + self.mcr_residual_ratio*fi
                prim=oi.new_tensor([1.0,0.0,0.0])
            elif mid == 4:  # relation break
                causal = ci if float(ci.norm().detach()) > 1e-6 else oi
                di=self.mcr_mechanism_mix*causal + (1.0-self.mcr_mechanism_mix)*oi + self.mcr_residual_ratio*fi
                prim=oi.new_tensor([0.0,0.0,1.0])
            elif mid == 5:  # lag violation: shifted temporal mechanism
                lag = 1 + (int(op_idx[i].detach().item()) % self.mcr_lag_max)
                shifted=torch.roll(ti, shifts=lag, dims=0)
                causal=shifted if float(shifted.norm().detach()) > 1e-6 else oi
                di=self.mcr_mechanism_mix*causal + (1.0-self.mcr_mechanism_mix)*oi + self.mcr_residual_ratio*fi
                prim=oi.new_tensor([0.0,1.0,0.0])
            else:
                w=learned_primitive[i]; di=w[0]*oi + self.operator_topology_primitive_scale*w[1]*ti + self.operator_topology_primitive_scale*w[2]*ci + self.mcr_residual_ratio*fi
                prim=w
            dirs.append(F.normalize(di, dim=-1)); primitive_rows.append(prim)
        direction=torch.stack(dirs,dim=0); primitive=torch.stack(primitive_rows,dim=0)

        if hard_selection:
            inner, outer = self.selection_boundary_inner, self.selection_boundary_outer
        else:
            shift=self.boundary_curriculum_shift*(1.0-self.progress)
            inner=min(self.boundary_cap,self.boundary_inner+shift); outer=min(self.boundary_cap,self.boundary_outer+shift)
        shell=(inner+(outer-inner)*strength.view(b)).clamp(max=self.boundary_cap)
        min_step=max(0.0,self.synthetic_min_radial_step)*radius
        target_radius=torch.maximum(shell.view(b,1)*radius, clean_norm+min_step)
        target_deviation=target_radius/radius.clamp_min(1e-6)
        dot=(clean_residual*direction).sum(dim=-1); base2=clean_residual.square().sum(dim=-1)
        disc=dot.square()+target_radius.square()-base2
        alpha=(-dot+torch.sqrt(disc.clamp_min(1e-8))).clamp_min(min_step.clamp_min(1e-5))
        departure=time_mask*segment_envelope*alpha.unsqueeze(-1)*direction
        z_syn=tokens+departure
        dep_global=F.normalize((departure*time_mask).sum(dim=1)/time_mask.sum(dim=1).clamp_min(1e-6),dim=-1)
        sim_target=F.relu(torch.einsum('bd,bkd->bk',dep_global,operators)).clamp(0.0,1.0)
        soft=torch.softmax(sim_target/max(self.operator_soft_target_temperature,1e-4),dim=-1)
        onehot=F.one_hot(op_idx,num_classes=self.num_operators).to(soft.dtype)
        operator_target=(1.0-self.operator_soft_target_mix)*onehot+self.operator_soft_target_mix*soft
        return {
            'tokens':z_syn,'operator_index':op_idx,'operator_target':operator_target,
            'mechanism_id':mechanism_id.detach(),
            'mechanism_analytic_confidence':torch.stack(analytic_conf).detach(),
            'time_mask':time_mask.squeeze(-1),'segment_envelope':segment_envelope.squeeze(-1),
            'feature_mask':feat_mask.squeeze(1),'adapted_operators':operators,
            'operator_primitive_weights':primitive,'boundary_shell':shell,
            'target_deviation':target_deviation,'clean_proto_idx':proto_idx.detach(),'generation_mode':mode,
        }

    def direction_loss(
        self,
        syn_tokens: torch.Tensor,
        clean_tokens: torch.Tensor,
        operator_target: torch.Tensor,
        operators: torch.Tensor,
        reduction: str = "mean",
    ):
        dep_tokens = syn_tokens - clean_tokens
        energy = dep_tokens.norm(dim=-1)
        k = max(1, int(math.ceil(dep_tokens.size(1) * 0.10)))
        ids = energy.topk(k=k, dim=1).indices
        dep = dep_tokens.gather(1, ids.unsqueeze(-1).expand(-1, -1, dep_tokens.size(-1))).mean(dim=1)
        dep = F.normalize(dep, dim=-1)
        logits = torch.einsum("bd,bkd->bk", dep, F.normalize(operators, dim=-1)) / max(self.direction_temperature, 1e-4)
        each = -(operator_target * F.log_softmax(logits, dim=-1)).sum(dim=-1)
        if reduction == "none":
            return each, logits
        if reduction != "mean":
            raise ValueError(f"unsupported direction_loss reduction={reduction!r}")
        return each.mean(), logits

    def diversity_loss(self):
        base = F.normalize(self.global_operator, dim=-1)
        gram = base @ base.transpose(0, 1)
        eye = torch.eye(self.num_operators, device=gram.device, dtype=gram.dtype)
        return (gram - eye).square().mean()

    def _external_effect_descriptor(self, effect: torch.Tensor) -> torch.Tensor:
        """Centered relative external-response descriptor (no ALOD self-score)."""
        if effect.size(-1) < self.pre_effect_observer_dims:
            raise ValueError(f"realized effect needs at least {self.pre_effect_observer_dims} external dimensions")
        ext = torch.log1p(effect[..., :self.pre_effect_observer_dims].clamp_min(0.0))
        # Compare response *shape*, not absolute all-positive magnitude.  This
        # avoids the simplex-cosine pathology that made every operator collide.
        ext = ext - ext.mean(dim=-1, keepdim=True)
        scale = torch.sqrt(ext.square().mean(dim=-1, keepdim=True) + 1e-6)
        ext = ext / scale
        return F.normalize(ext, dim=-1, eps=1e-6)

    @torch.no_grad()
    def update_realized_effect_memory(self, operator_index: torch.Tensor, effect: torch.Tensor,
                                      quality: Optional[torch.Tensor]=None,
                                      state: Optional[EntityNormalState]=None) -> None:
        if not self.pre_alod_enabled or effect.numel()==0: return
        op=operator_index.detach().long().reshape(-1); v=self._external_effect_descriptor(effect.detach().float())
        q=torch.ones(v.size(0),device=v.device,dtype=v.dtype) if quality is None else quality.detach().float().reshape(-1).clamp(0.0,1.0)
        decay=min(max(self.pre_effect_ema_decay,0.0),0.9999)
        for k in op.unique().tolist():
            sel=op==int(k); w=q[sel]
            if not bool(sel.any()) or float(w.sum().item())<=1e-6: continue
            cur=(v[sel]*w.unsqueeze(-1)).sum(dim=0)/w.sum().clamp_min(1e-6)
            # Global memory remains for backward-compatible diagnostics.
            cur6=self.realized_effect_ema[int(k)].new_zeros(6); cur6[:self.pre_effect_observer_dims]=cur.to(cur6)
            if float(self.realized_effect_count[int(k)].item())<=0: self.realized_effect_ema[int(k)].copy_(cur6)
            else: self.realized_effect_ema[int(k)].mul_(decay).add_(cur6,alpha=1.0-decay)
            self.realized_effect_count[int(k)].add_(float(sel.sum().item()))
            if state is not None:
                ce=cur.to(state.pre_alod_effect_ema)
                if float(state.pre_alod_effect_count[int(k)].item())<=0: state.pre_alod_effect_ema[int(k)].copy_(ce)
                else: state.pre_alod_effect_ema[int(k)].mul_(decay).add_(ce,alpha=1.0-decay)
                state.pre_alod_effect_count[int(k)].add_(float(sel.sum().item()))

    def realized_effect_reference(self, operator_index: torch.Tensor, state: Optional[EntityNormalState]=None) -> torch.Tensor:
        idx=operator_index.long()
        if state is not None:
            local=state.pre_alod_effect_ema.to(device=idx.device); lcnt=state.pre_alod_effect_count.to(device=idx.device)
        else:
            local=self.realized_effect_ema[..., :self.pre_effect_observer_dims].to(device=idx.device); lcnt=self.realized_effect_count.to(device=idx.device)
        global_e=self.realized_effect_ema[..., :self.pre_effect_observer_dims].to(device=idx.device)
        gcnt=self.realized_effect_count.to(device=idx.device)
        lref=local[idx]; gref=global_e[idx]
        # Empirical-Bayes shrinkage: low-count entity/operator memories fall back
        # to the global mechanism prototype, never to a learnable effect code.
        n=lcnt[idx].unsqueeze(-1); shrink=(8.0/(8.0+n)).clamp(0.0,1.0)
        ref=(1.0-shrink)*lref+shrink*gref
        cold=(gcnt[idx]<=0).unsqueeze(-1)
        fallback=torch.zeros_like(ref); fallback[...,0]=1.0
        ref=torch.where(cold,fallback,ref)
        return F.normalize(ref,dim=-1,eps=1e-6)

    @torch.no_grad()
    def realized_effect_memory_collision(self, state: Optional[EntityNormalState]=None) -> torch.Tensor:
        if state is not None:
            cnt=state.pre_alod_effect_count; mem=state.pre_alod_effect_ema
        else:
            cnt=self.realized_effect_count; mem=self.realized_effect_ema[..., :self.pre_effect_observer_dims]
        warm=cnt>0
        if int(warm.sum().item())<2: return mem.new_tensor(1.0)
        v=F.normalize(mem[warm],dim=-1,eps=1e-6); gram=v@v.transpose(0,1)
        eye=torch.eye(v.size(0),device=v.device,dtype=torch.bool); pair=~eye
        margin=min(max(self.pre_effect_sep_margin,0.0),0.99)
        return ((gram>margin)&pair).float().sum()/pair.float().sum().clamp_min(1.0)

    def realized_effect_batch_loss(self, operator_index: torch.Tensor, effect: torch.Tensor,
                                   quality: Optional[torch.Tensor]=None,
                                   state: Optional[EntityNormalState]=None):
        if (not self.pre_alod_enabled) or effect.size(0)<2:
            z=effect.new_tensor(0.0); return z,z,z
        v=self._external_effect_descriptor(effect); gram=v@v.transpose(0,1)
        op=operator_index.long().reshape(-1); diff=op.unsqueeze(0)!=op.unsqueeze(1)
        eye=torch.eye(v.size(0),device=v.device,dtype=torch.bool); pair=diff&(~eye)
        if not bool(pair.any()): z=effect.new_tensor(0.0); return z,z,z
        if quality is None: qpair=torch.ones_like(gram)
        else:
            q=quality.reshape(-1).clamp(0.0,1.0); qpair=torch.sqrt(q.unsqueeze(0)*q.unsqueeze(1))
        margin=min(max(self.pre_effect_sep_margin,0.0),0.99); sim=gram.clamp(-1.0,1.0)
        collision=((sim>margin)&pair).float().sum()/pair.float().sum().clamp_min(1.0)
        penalty=F.relu(sim-margin).square()*qpair*pair.to(sim.dtype)
        base=penalty.sum()/(qpair*pair.to(sim.dtype)).sum().clamp_min(1.0)
        adaptive=1.0+max(0.0,self.pre_effect_collision_power)*F.relu(collision.detach()-float(self.pre_effect_collision_target))
        sep=adaptive*base
        ref=self.realized_effect_reference(op,state=state).to(v).detach()
        consistency_each=1.0-(v*ref).sum(dim=-1)
        if quality is None: consistency=consistency_each.mean()
        else: consistency=(consistency_each*q).sum()/q.sum().clamp_min(1e-6)
        return sep,consistency,collision

    def mechanism_regularization(self):
        """Prevent operator mechanism/effect collapse while preserving diversity."""
        mix = torch.softmax(self.operator_primitive_logits, dim=-1)
        mix_use = mix[6:] if self.mcr_enabled and self.num_operators > 6 else mix
        mean_mix = mix_use.mean(dim=0).clamp_min(1e-8)
        balance = (mean_mix * torch.log(mean_mix * float(mean_mix.numel()))).sum()
        mix_n = F.normalize(mix_use, dim=-1)
        gram = (mix_n @ mix_n.transpose(0, 1)).abs()
        eye = torch.eye(mix_use.size(0), device=gram.device, dtype=gram.dtype)
        margin = min(max(self.operator_mechanism_similarity_margin, 0.0), 0.99)
        primitive_sep = (F.relu(gram - margin).square() * (1.0 - eye)).sum() / (1.0 - eye).sum().clamp_min(1.0) if mix_use.size(0)>1 else balance.new_tensor(0.0)

        if self.pre_alod_enabled:
            # PRE-ALOD semantics come from the detached realized-effect memory.
            # The legacy trainable effect code remains in the state dict only for
            # compatibility and must not create a second, self-consistent semantic
            # objective.
            effect_sep = balance.new_tensor(0.0)
        else:
            effect = torch.softmax(self.operator_effect_code, dim=-1)
            effect_n = F.normalize(effect, dim=-1)
            egram = (effect_n @ effect_n.transpose(0, 1)).abs()
            effect_entropy = -(effect * torch.log(effect.clamp_min(1e-8))).sum(dim=-1)
            effect_conf = (
                1.0 - effect_entropy / math.log(float(effect.size(-1)))
            ).clamp(0.0, 1.0)
            pair_conf = torch.sqrt(
                effect_conf.unsqueeze(0) * effect_conf.unsqueeze(1)
            ).detach() * (1.0 - eye)
            effect_pen = F.relu(egram - margin).square() * pair_conf
            effect_sep = effect_pen.sum() / pair_conf.sum().clamp_min(1.0)
        return balance, primitive_sep, effect_sep

    def local_separation_loss(self, operators: torch.Tensor):
        """Penalize collisions after entity/prototype-local operator projection."""
        op = F.normalize(operators, dim=-1)
        gram = torch.einsum("bkd,bjd->bkj", op, op).abs()
        eye = torch.eye(self.num_operators, device=gram.device, dtype=gram.dtype).unsqueeze(0)
        off = gram * (1.0 - eye)
        margin = float(min(max(self.operator_local_separation_margin, 0.0), 0.99))
        loss = F.relu(off - margin).square().sum() / (1.0 - eye).sum().clamp_min(1.0) / max(1, operators.size(0))
        masked = off.masked_fill(eye.bool(), 0.0)
        max_cos = masked.amax(dim=(-1, -2)).mean()
        collision = (masked > margin).to(operators.dtype).sum(dim=(-1, -2))
        collision = collision / float(max(1, self.num_operators * (self.num_operators - 1)))
        return loss, max_cos, collision.mean()

    @torch.no_grad()
    def ema_update_operator_bank(
        self, residual: torch.Tensor, similarity: torch.Tensor, mask: torch.Tensor,
        requested_index: Optional[torch.Tensor] = None, sample_quality: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """P2: adapt global operators from high-confidence realized residuals.

        The update is strictly training-time and label-free.  Residuals are the
        same off-manifold vectors used by inference.  Entropy gates ambiguous
        samples, while soft responsibilities avoid hard pseudo-label collapse.
        """
        if not self.operator_bank_ema_enabled or self.operator_bank_ema <= 0.0:
            return {"updated": 0.0, "confidence": 0.0}
        m = mask.to(residual.dtype).clamp(0.0, 1.0)
        if not bool((m.sum() > 0).item()):
            return {"updated": 0.0, "confidence": 0.0}
        if requested_index is not None:
            # V18: synthetic generation knows the intended operator exactly.
            # Use that assignment for bank adaptation instead of asking the
            # current bank to pseudo-label itself. Physical realization quality
            # only decides whether the update is accepted.
            req = requested_index.detach().long().to(residual.device)
            probs_sample = F.one_hot(req, num_classes=self.num_operators).to(residual.dtype)
            probs = probs_sample.unsqueeze(1).expand(-1, residual.size(1), -1)
            if sample_quality is None:
                sample_conf = torch.ones(residual.size(0), device=residual.device, dtype=residual.dtype)
            else:
                sample_conf = sample_quality.detach().to(residual).clamp(0.0, 1.0)
            conf = sample_conf.unsqueeze(-1).expand_as(m)
            valid = (sample_conf >= self.operator_bank_ema_min_confidence).to(residual.dtype).unsqueeze(-1) * m
        else:
            probs = torch.softmax(
                torch.log(similarity.detach().clamp_min(1e-5)) / max(self.temperature, 1e-4), dim=-1
            )
            entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1) / math.log(float(max(2, self.num_operators)))
            conf = (1.0 - entropy).clamp(0.0, 1.0)
            valid = (conf >= self.operator_bank_ema_min_confidence).to(residual.dtype) * m
        if not bool((valid.sum() > 0).item()):
            return {"updated": 0.0, "confidence": float((conf * m).sum().item() / m.sum().clamp_min(1.0).item())}
        r = F.normalize(residual.detach(), dim=-1)
        resp = probs * valid.unsqueeze(-1)
        denom = resp.sum(dim=(0, 1))  # [K]
        numer = torch.einsum("btk,btd->kd", resp, r)
        old = F.normalize(self.global_operator.data, dim=-1)
        new = old.clone()
        active = denom > 1e-4
        if bool(active.any().item()):
            means = F.normalize(numer[active] / denom[active].unsqueeze(-1).clamp_min(1e-6), dim=-1)
            eta = min(max(self.operator_bank_ema, 0.0), 1.0)
            new[active] = F.normalize((1.0 - eta) * old[active] + eta * means, dim=-1)
            self.global_operator.data.copy_(new.to(self.global_operator))
        return {
            "updated": float(active.float().mean().item()),
            "confidence": float((conf * m).sum().item() / m.sum().clamp_min(1.0).item()),
        }

class PointwiseAME(nn.Module):
    """V22 reliability-safe pointwise evidence router.

    Six evidence families receive independent reliability/utility estimates.
    A learned residual can affect production only after held-out Stage-C
    validation grants trust; the static fallback is parameter-free.
    """

    def __init__(self, cfg: Dict):
        super().__init__()
        d = int(cfg["latent_dim"])
        cdim = int(cfg["entity_context_dim"])
        k = int(cfg["num_operators"])
        h = int(cfg["ame_hidden"])
        drop = float(cfg["ame_dropout"])
        self.min_weight = float(cfg.get("ame_min_evidence_weight", 0.002))
        self.router_mode = "reliability_safe"
        self.mono_prior_strength = float(cfg.get("ame_mono_prior_strength", 0.05))

        # V15 safe-fusion parameters.
        self.reliability_gamma = float(cfg.get("ame_reliability_gamma", 1.25))
        self.utility_power = float(cfg.get("ame_utility_power", 1.50))
        self.utility_predict_temperature = float(cfg.get("ame_utility_predict_temperature", 0.70))
        self.entity_utility_strength = float(cfg.get("ame_entity_utility_strength", 0.20))
        self.utility_min_prob = float(cfg.get("ame_utility_min_prob", 0.005))
        # V20.6: borrow the useful part of the competence-router branch: the
        # learned local utility head is bounded so one unstable point cannot
        # create an arbitrarily large expert monopoly.  The static fallback is
        # still completely independent of this learned head.
        self.utility_learned_logit_cap = float(cfg.get("ame_utility_learned_logit_cap", 0.65))
        self.safe_beta_max = float(cfg.get("ame_safe_beta_max", 0.60))
        self.robust_quantile = float(cfg.get("ame_robust_quantile", 0.75))
        self.fallback_max_mix = float(cfg.get("ame_fallback_max_mix", 0.50))
        self.entropy_conf_start = float(cfg.get("ame_entropy_confidence_start", 0.95))
        self.entropy_conf_full = float(cfg.get("ame_entropy_confidence_full", 0.65))
        self.route_confidence_mode = str(cfg.get("ame_route_confidence_mode", "product")).strip().lower()
        self.route_confidence_floor = float(cfg.get("ame_route_confidence_floor", 0.25))
        self.route_entropy_mix = float(cfg.get("ame_route_entropy_mix", 1.00))
        self.direction_conf_floor = float(cfg.get("ame_direction_confidence_floor", 0.00))
        self.direction_conf_max = float(cfg.get("ame_direction_confidence_max", 0.75))
        self.semantic_prior_enabled = bool(cfg.get("ame_semantic_prior_enabled", True))
        self.semantic_prior_cap = float(cfg.get("ame_semantic_prior_cap", 0.10))
        self.specialist_gate_cap = float(cfg.get("ame_specialist_gate_cap", 0.50))
        self.regularized_mean_rho = float(cfg.get("ame_regularized_mean_rho", 0.40))
        self.residual_beta_cap = float(cfg.get("ame_residual_beta_cap", 0.30))
        self.residual_score_cap = float(cfg.get("ame_residual_score_cap", 0.20))
        # V20.5: the fallback must be independent of every trainable AME head.
        # When validation_trust==0 the final score is therefore a deterministic
        # function of calibrated evidence + TRAIN-normal reliability priors only.
        # This closes a V20.4 leak where Stage-C rollback still left the
        # unvalidated direction/reliability heads inside the so-called robust
        # baseline.
        self.register_buffer(
            "validation_trust",
            torch.tensor(float(cfg.get("ame_validation_trust_default", 0.0))),
            persistent=True,
        )
        # V18 dataset/entity fidelity policy is learned from TRAIN synthetic
        # diagnostics only and persisted inside the checkpoint.  It never uses
        # TEST labels.  A low-quality synthetic teacher therefore cannot force a
        # learned fusion to override strong raw evidence.
        self.register_buffer("fidelity_beta_scale", torch.tensor(1.0), persistent=True)
        self.register_buffer(
            "fidelity_fallback_max_mix",
            torch.tensor(float(self.fallback_max_mix)),
            persistent=True,
        )
        self.register_buffer("fidelity_direction_scale", torch.tensor(1.0), persistent=True)

        if self.reliability_gamma <= 0.0:
            raise ValueError("ame_reliability_gamma must be > 0")
        if self.utility_power <= 0.0:
            raise ValueError("ame_utility_power must be > 0")
        if self.utility_predict_temperature <= 0.0:
            raise ValueError("ame_utility_predict_temperature must be > 0")
        if not (0.0 <= self.entity_utility_strength <= 1.0):
            raise ValueError("ame_entity_utility_strength must be in [0,1]")
        if not (0.0 <= self.utility_min_prob < 1.0 / 6.0):
            raise ValueError("ame_utility_min_prob must be in [0,1/6)")
        if self.utility_learned_logit_cap <= 0.0:
            raise ValueError("ame_utility_learned_logit_cap must be > 0")
        if not (0.0 <= self.safe_beta_max <= 1.0):
            raise ValueError("ame_safe_beta_max must be in [0,1]")
        if not (0.50 <= self.robust_quantile <= 1.0):
            raise ValueError("ame_robust_quantile must be in [0.5,1]")
        if not (0.0 <= self.fallback_max_mix <= 1.0):
            raise ValueError("ame_fallback_max_mix must be in [0,1]")
        if not (0.0 <= self.entropy_conf_full < self.entropy_conf_start <= 1.0):
            raise ValueError("AME entropy confidence requires 0 <= full < start <= 1")
        if not (0.0 <= self.route_entropy_mix <= 1.0):
            raise ValueError("ame_route_entropy_mix must be in [0,1]")
        if not (0.0 <= self.direction_conf_floor <= self.direction_conf_max <= 1.0):
            raise ValueError("invalid AME direction confidence range")
        if 6.0 * self.min_weight >= 1.0:
            raise ValueError("ame_min_evidence_weight must be < 1/6")

        self.mono_context_net = nn.Sequential(
            nn.LayerNorm(cdim), nn.Linear(cdim, h), nn.GELU()
        )
        self.mono_prior_out = nn.Linear(h, 6)
        self.mono_direction_out = nn.Linear(h, 6)
        nn.init.zeros_(self.mono_prior_out.weight); nn.init.zeros_(self.mono_prior_out.bias)
        nn.init.zeros_(self.mono_direction_out.weight); nn.init.zeros_(self.mono_direction_out.bias)

        # V15 independent reliability head.  Inputs are six safe magnitudes,
        # upper/lower components, six normal-calibration trust priors and one
        # cross-evidence disagreement scalar: 6*4+1 = 25.
        self.reliability_local = nn.Sequential(
            nn.LayerNorm(25), nn.Linear(25, h), nn.GELU(), nn.Dropout(drop),
            nn.Linear(h, 6),
        )
        # V17 relative-utility head is deliberately separate from absolute
        # reliability.  The reliability head can legitimately say that several
        # families are trustworthy at once; this utility head must still rank
        # which family is most useful for the current anomaly mechanism.
        self.utility_local = nn.Sequential(
            nn.LayerNorm(25), nn.Linear(25, h), nn.GELU(), nn.Dropout(drop),
            nn.Linear(h, 6),
        )
        self.entity_utility_out = nn.Linear(h, 6)
        nn.init.zeros_(self.entity_utility_out.weight); nn.init.zeros_(self.entity_utility_out.bias)
        # Capped mechanism prior: operator posterior/UNKNOWN/topology may nudge
        # utility, but cannot create anomaly evidence or dominate local evidence.
        semantic_in = k + 1 + 4
        self.semantic_utility = nn.Sequential(
            nn.LayerNorm(semantic_in), nn.Linear(semantic_in, h), nn.GELU(),
            nn.Linear(h, 6),
        )
        nn.init.zeros_(self.semantic_utility[-1].weight); nn.init.zeros_(self.semantic_utility[-1].bias)
        # Direction is learned independently for each evidence.  It is not a
        # hard switch: confidence gates a fallback to the two-sided magnitude.
        self.direction_local = nn.Sequential(
            nn.LayerNorm(19), nn.Linear(19, h), nn.GELU(), nn.Dropout(drop),
        )
        self.direction_pref_out = nn.Linear(h, 6)
        self.direction_conf_out = nn.Linear(h, 6)
        nn.init.zeros_(self.direction_pref_out.weight); nn.init.zeros_(self.direction_pref_out.bias)
        nn.init.zeros_(self.direction_conf_out.weight); nn.init.constant_(self.direction_conf_out.bias, -1.5)

    @torch.no_grad()
    def set_fidelity_policy(self, beta_scale: float, fallback_max_mix: float, direction_scale: float = 1.0):
        """Persist a TRAIN-synthetic trust policy for final fusion.

        ``beta_scale`` controls how much the learned utility router may override
        the robust fallback. ``fallback_max_mix`` moves the fallback toward the
        strongest specialist when synthetic utility supervision is unreliable.
        ``direction_scale`` can suppress an untrained direction head in the
        low-fidelity regime without removing directional learning elsewhere.
        """
        self.fidelity_beta_scale.fill_(float(min(max(beta_scale, 0.0), 1.0)))
        self.fidelity_fallback_max_mix.fill_(float(min(max(fallback_max_mix, 0.0), 1.0)))
        self.fidelity_direction_scale.fill_(float(min(max(direction_scale, 0.0), 1.0)))

    @torch.no_grad()
    def set_validation_trust(self, trust: float):
        self.validation_trust.fill_(float(min(max(trust, 0.0), 1.0)))

    @staticmethod
    def _robust_quantile_value(evidence: torch.Tensor, q: float) -> torch.Tensor:
        """Differentiable linear quantile for exactly six evidences."""
        vals = evidence.sort(dim=-1).values
        pos = float(q) * float(vals.size(-1) - 1)
        lo = int(math.floor(pos)); hi = int(math.ceil(pos))
        if lo == hi:
            return vals[..., lo]
        frac = pos - lo
        return (1.0 - frac) * vals[..., lo] + frac * vals[..., hi]

    def _safe_forward(
        self, context, operator_prob, unknown_prob, topology_context,
        evidence, upper, lower, signed, reliability,
    ):
        reliability_prior = reliability.to(evidence.dtype).clamp(0.05, 1.0)
        disagreement = evidence.var(dim=-1, unbiased=False, keepdim=True).sqrt()
        ctx = torch.tanh(self.mono_context_net(context))

        # P1: learned direction is only a refinement; uncertainty falls back to
        # the guaranteed two-sided evidence.
        dir_local_h = self.direction_local(torch.cat([upper, lower, signed, disagreement], dim=-1))
        dir_logits = self.direction_pref_out(dir_local_h) + self.mono_direction_out(ctx).unsqueeze(1)
        dir_prob = torch.sigmoid(dir_logits)
        dir_conf_raw = torch.sigmoid(self.direction_conf_out(dir_local_h))
        dir_conf = self.direction_conf_floor + (
            self.direction_conf_max - self.direction_conf_floor
        ) * dir_conf_raw
        directed = dir_prob * upper + (1.0 - dir_prob) * lower
        effective_dir_conf = dir_conf * self.fidelity_direction_scale.to(dir_conf)
        safe_evidence = (1.0 - effective_dir_conf) * evidence + effective_dir_conf * directed

        local_features = torch.cat([safe_evidence, upper, lower, reliability_prior, disagreement], dim=-1)

        # V17: absolute reliability and relative utility are different tasks.
        # Reliability may be high for several evidence families simultaneously;
        # it therefore only attenuates unstable families and never decides the
        # winner by itself.
        rel_logits = self.reliability_local(local_features)
        rel_raw = torch.sigmoid(rel_logits)
        rel_raw = rel_raw * (0.50 + 0.50 * reliability_prior)

        # Relative utility is a six-way distribution.  The point head sees the
        # current evidence state, while a small entity-context term provides a
        # hierarchical prior for heterogeneous datasets such as SMD.
        utility_local_raw = self.utility_local(local_features)
        cap = max(float(self.utility_learned_logit_cap), 1e-4)
        # cap*tanh(raw/cap) is approximately identity near zero while bounding
        # pathological logits; this keeps useful B-router stabilization without
        # adding the raw-evidence self-bias feedback loop from that branch.
        utility_local_logits = cap * torch.tanh(utility_local_raw / cap)
        entity_utility = self.entity_utility_strength * torch.tanh(self.entity_utility_out(ctx))
        entity_utility = entity_utility - entity_utility.mean(dim=-1, keepdim=True)
        semantic_bias = torch.zeros_like(entity_utility)
        if self.semantic_prior_enabled and self.semantic_prior_cap > 0.0:
            unknown_window = unknown_prob.mean(dim=1, keepdim=True)
            semantic_feature = torch.cat([operator_prob, unknown_window, topology_context], dim=-1)
            semantic_bias = self.semantic_prior_cap * torch.tanh(self.semantic_utility(semantic_feature))
            semantic_bias = semantic_bias - semantic_bias.mean(dim=-1, keepdim=True)
        utility_logits = utility_local_logits + entity_utility.unsqueeze(1) + semantic_bias.unsqueeze(1)
        utility_prob = torch.softmax(
            utility_logits / max(self.utility_predict_temperature, 1e-4), dim=-1
        )
        if self.utility_min_prob > 0.0:
            utility_prob = self.utility_min_prob + (1.0 - 6.0 * self.utility_min_prob) * utility_prob
            utility_prob = utility_prob / utility_prob.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        powered = (
            rel_raw.clamp_min(1e-5).pow(self.reliability_gamma)
            * utility_prob.clamp_min(1e-6).pow(self.utility_power)
        )
        w_soft = powered / powered.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        w = self.min_weight + (1.0 - 6.0 * self.min_weight) * w_soft
        learned = (safe_evidence * w).sum(dim=-1)

        # V20.5 true static fallback.  This path deliberately does NOT consume
        # direction_local/reliability_local/utility_local or any other AME
        # parameter.  A failed/rolled-back Stage C can therefore never alter the
        # fallback through an unvalidated neural head.
        static_rel = reliability_prior.clamp_min(1e-5).pow(self.reliability_gamma)
        static_rel = static_rel / static_rel.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        rho = min(max(self.regularized_mean_rho, 0.0), 1.0)
        static_w = (1.0 - rho) / 6.0 + rho * static_rel
        static_rel_mean = (evidence * static_w).sum(dim=-1)
        static_mean6 = evidence.mean(dim=-1)
        static_robust = 0.50 * static_mean6 + 0.50 * static_rel_mean

        central = static_robust

        entropy = -(w_soft * torch.log(w_soft.clamp_min(1e-8))).sum(dim=-1) / math.log(6.0)
        utility_entropy = -(
            utility_prob * torch.log(utility_prob.clamp_min(1e-8))
        ).sum(dim=-1) / math.log(6.0)
        utility_conf = (1.0 - utility_entropy).clamp(0.0, 1.0)
        rel_conf = 0.5 * rel_raw.mean(dim=-1) + 0.5 * rel_raw.max(dim=-1).values
        cal_conf = reliability_prior.mean(dim=-1)
        entropy_conf = (
            (self.entropy_conf_start - entropy)
            / max(self.entropy_conf_start - self.entropy_conf_full, 1e-6)
        ).clamp(0.0, 1.0)
        if self.route_confidence_mode == "soft_product":
            # V23: the V22 four-way product collapses to ~0 whenever routing
            # entropy is high, making a validated AME residual effectively inert.
            floor = min(max(self.route_confidence_floor, 0.0), 0.95)
            entropy_gate = floor + (1.0 - floor) * entropy_conf
            utility_gate = floor + (1.0 - floor) * utility_conf
            route_conf = (torch.sqrt((rel_conf * cal_conf).clamp_min(1e-8)) * entropy_gate * utility_gate).clamp(0.0, 1.0)
        else:
            route_conf = (rel_conf * cal_conf * entropy_conf * utility_conf).clamp(0.0, 1.0)

        candidate_quality = (
            rel_raw.clamp_min(1e-5)
            * reliability_prior.clamp_min(1e-5)
            * utility_prob.clamp_min(1e-6)
        )
        top = candidate_quality.topk(k=2, dim=-1).indices
        top_e = safe_evidence.gather(-1, top)
        top_q = candidate_quality.gather(-1, top)
        specialist = (top_e * top_q).sum(dim=-1) / top_q.sum(dim=-1).clamp_min(1e-6)

        fidelity_trust = self.fidelity_beta_scale.to(route_conf).clamp(0.0, 1.0)
        # Specialist is diagnostic; the safe baseline already preserves it through
        # the non-trimmed regularized mean.  Learned AME is a bounded residual and
        # may only act after held-out Stage-C validation grants trust.
        robust = central
        validation_trust = self.validation_trust.to(route_conf).clamp(0.0, 1.0)
        beta = (
            self.residual_beta_cap * route_conf * fidelity_trust * validation_trust
        ).clamp(0.0, self.residual_beta_cap)
        delta = (learned - robust).clamp(-self.residual_score_cap, self.residual_score_cap)
        score = robust + beta * delta

        # Historical context prior remains visible for audits.
        prior = self.mono_prior_strength * torch.tanh(self.mono_prior_out(ctx))
        prior = prior - prior.mean(dim=-1, keepdim=True)
        prior_logits = prior.unsqueeze(1).expand_as(utility_logits)

        aux = {
            "learned": learned,
            "specialist": specialist,
            "robust": robust,
            "static_robust": static_robust,
            "static_weight": static_w,
            "reliability": rel_raw,
            "reliability_prior": reliability_prior,
            "disagreement": disagreement.squeeze(-1),
            "specialist_beta": beta,
            "safe_beta": beta,
            "route_confidence": route_conf,
            "specialist_index": top[..., 0],
            "routing_logits": utility_logits,
            "prior_logits": prior_logits,
            "utility_logits": utility_logits,
            "utility_prob": utility_prob,
            "entity_utility_logits": entity_utility,
            "semantic_utility_bias": semantic_bias,
            "utility_entropy": utility_entropy,
            "routing_temperature": torch.full_like(score, self.utility_predict_temperature),
            "max_weight": w.max(dim=-1).values,
            "direction_prob": dir_prob,
            "direction_confidence": effective_dir_conf,
            "safe_evidence": safe_evidence,
            "routing_entropy": entropy,
        }
        return score.clamp(0.0, 1.0), w, aux

    def forward(
        self, z_global, context, operator_prob, unknown_prob, topology_context,
        evidence, upper, lower, signed, reliability, regime_reliability,
    ):
        del z_global, regime_reliability
        return self._safe_forward(
            context, operator_prob, unknown_prob, topology_context,
            evidence, upper, lower, signed, reliability
        )
