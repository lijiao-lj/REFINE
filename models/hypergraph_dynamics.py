"""Integral-relation hypergraphs with stable TRAIN-normal references for M3T-HG V25.7.

V25.7 retains the removal of trainable hyperedge queries and all anti-collapse
auxiliary objectives. Hyperedges are induced directly from multiscale temporal
relations and lag/spectral channel relations. Propagation follows an explicit
Euler discretisation of the hypergraph diffusion equation

    dZ/ds = -(I - P_H) Z,

and the path-integrated diffusion residual is exposed as anomaly evidence.
"""
from __future__ import annotations

import math
from typing import Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def topology_signature(H: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Return the same symmetric propagator used by hypergraph diffusion."""
    if H.dim() == 2:
        H = H.unsqueeze(0)
    return _normalised_hypergraph_propagator(H, eps=eps)


def _normalised_hypergraph_propagator(H: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Symmetric normalised hypergraph propagator.

    With unit hyperedge weights,

        P_H = D_v^{-1/2} H D_e^{-1} H^T D_v^{-1/2},
        L_H = I - P_H.

    No post-hoc row normalisation is applied: doing so would generally destroy
    symmetry and make the implemented operator differ from the Laplacian used
    in the diffusion equation.
    """
    de = H.sum(dim=1).clamp_min(eps)                       # [B,E]
    dv = H.sum(dim=2).clamp_min(eps)                       # [B,N]
    hs = H / de.unsqueeze(1)
    A = torch.einsum("bne,bme->bnm", hs, H)
    inv = dv.rsqrt()
    P = inv.unsqueeze(-1) * A * inv.unsqueeze(-2)
    # Symmetrise only against floating-point round-off. Mathematically A and P
    # are already symmetric because they have the form H D_e^{-1} H^T.
    return 0.5 * (P + P.transpose(-1, -2))


def _neighbourhood_incidence(affinity: torch.Tensor, topk: int) -> torch.Tensor:
    """Turn a dense relation matrix into one soft hyperedge per centre node."""
    b, n, _ = affinity.shape
    k = max(1, min(int(topk), n))
    # Each centre node defines a hyperedge containing its strongest neighbours.
    idx = affinity.topk(k=k, dim=-1).indices
    mask = torch.zeros_like(affinity).scatter_(-1, idx, 1.0)
    H = affinity * mask
    # Keep self-membership to avoid isolated hyperedges.
    eye = torch.eye(n, device=affinity.device, dtype=affinity.dtype).unsqueeze(0)
    H = torch.maximum(H, eye)
    # affinity is [B, centre, member]; incidence is [B, member, edge].
    return H.transpose(1, 2).contiguous()


def _nonuniform_trapezoid_weights(
    coordinates: Iterable[float], device, dtype, eps: float = 1e-8
) -> torch.Tensor:
    """Composite-trapezoid weights for non-uniform scale coordinates.

    For ordered coordinates ``s_0 < ... < s_{K-1}``,

        integral f(s) ds ~= sum_i w_i f(s_i),

    where endpoint weights use half of the adjacent interval and each interior
    weight uses half of the span between its two neighbours. We normalise by
    the total scale interval so affinity magnitudes stay comparable when the
    scale grid changes.
    """
    coords = torch.as_tensor(tuple(float(v) for v in coordinates), device=device, dtype=dtype)
    n = int(coords.numel())
    if n <= 1:
        return torch.ones(1, device=device, dtype=dtype)
    delta = coords[1:] - coords[:-1]
    if bool((delta <= 0).any()):
        raise ValueError(f"temporal_hg_scales must be strictly increasing, got {coords.tolist()}")
    w = torch.zeros_like(coords)
    w[0] = 0.5 * delta[0]
    w[-1] = 0.5 * delta[-1]
    if n > 2:
        w[1:-1] = 0.5 * (coords[2:] - coords[:-2])
    return w / w.sum().clamp_min(eps)


class MultiScaleEncoder(nn.Module):
    """Convolutional multiscale encoder with *diagnostic* scale disagreement.

    There is no cross-scale prediction loss in V25. The individual scale views
    are used directly by the integral temporal relation kernel.
    """

    def __init__(self, in_dim: int, hid_dim: int, scales: Iterable[int] = (3, 5, 9, 15), dropout: float = 0.1):
        super().__init__()
        self.scales = tuple(int(s) for s in scales)
        self.branches = nn.ModuleList()
        for k0 in self.scales:
            k = max(1, int(k0))
            if k % 2 == 0:
                k += 1
            self.branches.append(nn.Sequential(
                nn.Conv1d(in_dim, hid_dim, kernel_size=k, padding=k // 2, bias=False),
                nn.GroupNorm(next(g for g in range(min(8, hid_dim), 0, -1) if hid_dim % g == 0), hid_dim),
                nn.GELU(),
            ))
        self.mix = nn.Sequential(
            nn.Conv1d(hid_dim * len(self.branches), hid_dim, kernel_size=1, bias=False),
            nn.GELU(), nn.Dropout(dropout),
        )
        self.last_scale_features = None
        self.last_cross_scale_error = None
        self.last_cross_scale_health = None
        self.last_scale_reliability = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        ys_cf = [branch(xt) for branch in self.branches]
        ys = [y.transpose(1, 2) for y in ys_cf]
        self.last_scale_features = ys
        if len(ys) > 1:
            z = torch.stack([F.normalize(y, dim=-1) for y in ys], dim=1)
            centre = z.mean(dim=1, keepdim=True)
            disagreement = torch.sqrt((z - centre).square().mean(dim=(1, 3)).clamp_min(1e-12))
            point_disagreement = torch.sqrt((z - centre).square().mean(dim=(1, 3)).clamp_min(1e-12))
            self.last_cross_scale_error = point_disagreement
            self.last_cross_scale_health = point_disagreement.detach()
            self.last_scale_reliability = 1.0 / (1.0 + disagreement)
        else:
            b, t, _ = ys[0].shape
            self.last_cross_scale_error = ys[0].new_zeros((b, t))
            self.last_cross_scale_health = self.last_cross_scale_error
            self.last_scale_reliability = ys[0].new_ones((b, t))
        return self.mix(torch.cat(ys_cf, dim=1)).transpose(1, 2)


class PatchTokenEncoder(nn.Module):
    """Retained lightweight local token path; no auxiliary objective."""
    def __init__(self, in_dim: int, hid_dim: int, patch_len: int = 8, patch_stride: int = 4, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv1d(in_dim, hid_dim, kernel_size=max(2, patch_len), stride=max(1, patch_stride),
                      padding=max(2, patch_len) // 2, bias=False),
            nn.GELU(), nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        y = self.proj(x.transpose(1, 2))
        if y.size(-1) != t:
            y = F.interpolate(y, size=t, mode="nearest")
        return y.transpose(1, 2)


class HypergraphDiffusion(nn.Module):
    """Explicit Euler solver for ``dZ/ds = -(I-P)Z``.

    ``logit_step`` is a single learnable physical time-step parameter, not a
    loss-specific control. The path energy uses composite trapezoidal quadrature
    over the Euler trajectory.
    """
    def __init__(self, steps: int = 3, init_step: float = 0.35):
        super().__init__()
        self.steps = max(1, int(steps))
        init_step = min(max(float(init_step), 1e-3), 0.95)
        self.logit_step = nn.Parameter(torch.tensor(math.log(init_step / (1.0 - init_step))))

    def forward(self, z: torch.Tensor, H: torch.Tensor, reference_P: torch.Tensor | None = None, reference_is_atlas: bool = False):
        """Diffuse with a strict-normal reference propagator when available.

        ``current_P`` is always computed from the current window and is retained
        for topology-shift evidence.  ``used_P`` is the operator governing the
        diffusion equation.  During inference/Stage-B this is the TRAIN-normal
        reference, so an anomalous window cannot construct a graph that explains
        itself.
        """
        current_P = _normalised_hypergraph_propagator(H)
        reference_index = torch.zeros(z.size(0), dtype=torch.long, device=z.device)
        if reference_P is None:
            used_P = current_P
        else:
            ref = torch.as_tensor(reference_P, device=z.device, dtype=z.dtype)
            if ref.dim() == 2:
                ref = ref.unsqueeze(0)
            if ref.shape[-2:] != current_P.shape[-2:]:
                raise ValueError(
                    f"reference hypergraph shape mismatch: ref={tuple(ref.shape)} current={tuple(current_P.shape)}"
                )
            if reference_is_atlas:
                # Nearest normal regime under the Frobenius metric. Each test/train
                # window is governed by its nearest *normal* propagator rather than a
                # global average topology.
                if ref.dim() != 3:
                    raise ValueError(f"topology atlas must be [K,N,N], got {tuple(ref.shape)}")
                dist = (current_P.unsqueeze(1) - ref.unsqueeze(0)).square().mean(dim=(-1, -2))
                reference_index = dist.argmin(dim=1)
                used_P = ref[reference_index]
            else:
                used_P = ref
                if used_P.size(0) == 1 and z.size(0) > 1:
                    used_P = used_P.expand(z.size(0), -1, -1)
                elif used_P.size(0) != z.size(0):
                    raise ValueError(f"reference hypergraph batch mismatch: ref={used_P.size(0)} batch={z.size(0)}")

        dt = torch.sigmoid(self.logit_step).clamp(0.02, 0.95)
        states = [z]
        fluxes = []
        current = z
        for _ in range(self.steps):
            propagated = torch.einsum("bnm,bmd->bnd", used_P, current)
            flux = current - propagated
            fluxes.append(flux)
            current = current - dt * flux
            states.append(current)
        final_propagated = torch.einsum("bnm,bmd->bnd", used_P, current)
        final_flux = current - final_propagated
        path_fluxes = fluxes + [final_flux]
        magnitudes = torch.stack(
            [f.square().mean(dim=-1).add(1e-12).sqrt() for f in path_fluxes], dim=0
        )
        trap = 0.5 * magnitudes[0] + 0.5 * magnitudes[-1]
        if magnitudes.size(0) > 2:
            trap = trap + magnitudes[1:-1].sum(dim=0)
        energy = dt * trap
        first_prop = states[0] - fluxes[0]
        return current, first_prop, used_P, current_P, energy, torch.stack(states, dim=0), reference_index


class MSHTransHypergraphModule(nn.Module):
    """Integral multiscale temporal hypergraph + diffusion equation."""
    def __init__(
        self, in_dim: int, hid_dim: int, seq_len: int = 100, scales=(3, 5, 9, 15),
        hypergraph_topk: int = 7, dropout: float = 0.1, diffusion_steps: int = 3,
        temporal_kernel_temperature: float = 0.35, **_: dict,
    ):
        super().__init__()
        del seq_len
        self.encoder = MultiScaleEncoder(in_dim, hid_dim, scales, dropout)
        self.patch = PatchTokenEncoder(in_dim, hid_dim, 8, 4, dropout)
        self.patch_gate = nn.Sequential(nn.Linear(hid_dim * 2, hid_dim), nn.Sigmoid())
        self.pre_norm = nn.LayerNorm(hid_dim)
        self.topk = int(hypergraph_topk)
        self.kernel_temperature = float(temporal_kernel_temperature)
        self.diffusion = HypergraphDiffusion(diffusion_steps)
        self.out_norm = nn.LayerNorm(hid_dim)
        self.last_H = self.last_H_soft = None
        self.last_base = self.last_propagated = None
        self.last_signature = None
        self.last_diffusion_energy = None
        self.last_P = None
        self.last_current_P = None
        self.last_topology_shift = None
        self.last_states = None
        self.last_reference_index = None

    def _integral_affinity(self, scale_features):
        affinities = []
        for feat in scale_features:
            q = F.normalize(feat, dim=-1)
            # Cosine distance kernel. exp((cos-1)/tau) is bounded in (0,1].
            cos = torch.einsum("btd,bsd->bts", q, q).clamp(-1.0, 1.0)
            affinities.append(torch.exp((cos - 1.0) / max(self.kernel_temperature, 1e-3)))
        w = _nonuniform_trapezoid_weights(
            self.encoder.scales, affinities[0].device, affinities[0].dtype
        )
        A = sum(wi * ai for wi, ai in zip(w, affinities))
        eye = torch.eye(A.size(1), device=A.device, dtype=A.dtype).unsqueeze(0)
        return (A + eye).clamp_min(0.0)

    def set_progress(self, progress: float):
        del progress

    def forward(self, x: torch.Tensor, reference_P: torch.Tensor | None = None, reference_is_atlas: bool = False):
        base = self.encoder(x)
        patch = self.patch(x)
        gate = self.patch_gate(torch.cat([base, patch], dim=-1))
        base = self.pre_norm(base + gate * patch)
        affinity = self._integral_affinity(self.encoder.last_scale_features)
        H = _neighbourhood_incidence(affinity, self.topk)
        diffused, propagated, P, current_P, energy, states, reference_index = self.diffusion(
            base, H, reference_P=reference_P, reference_is_atlas=reference_is_atlas
        )
        out = self.out_norm(diffused)
        self.last_H = H
        self.last_H_soft = H
        self.last_base = base
        self.last_propagated = propagated
        self.last_signature = P
        self.last_diffusion_energy = energy
        self.last_P = P
        self.last_current_P = current_P
        self.last_topology_shift = (current_P - P).square().mean(dim=-1).add(1e-12).sqrt()
        self.last_states = states
        self.last_reference_index = reference_index
        return out, H


class SharedVariableTokenizer(nn.Module):
    """Channel-count-agnostic tokenizer based on per-variable invariants."""
    def __init__(self, token_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(12, token_dim), nn.GELU(), nn.LayerNorm(token_dim), nn.Dropout(dropout),
            nn.Linear(token_dim, token_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x [B,T,C]
        dx = torch.zeros_like(x); dx[:, 1:] = x[:, 1:] - x[:, :-1]
        ddx = torch.zeros_like(x); ddx[:, 1:] = dx[:, 1:] - dx[:, :-1]
        def stats(v):
            return torch.stack([
                v.mean(dim=1), v.std(dim=1, unbiased=False),
                v.abs().mean(dim=1), v.square().mean(dim=1).add(1e-8).sqrt(),
            ], dim=-1)
        features = torch.cat([stats(x), stats(dx), stats(ddx)], dim=-1)
        return self.net(features)


class DynamicLagAwareChannelHypergraph(nn.Module):
    """Lag-integral + spectral-relation channel hypergraph.

    Instead of selecting a single best lag, V25 integrates normalised
    cross-correlation over all lags with a power-law kernel. A spectral cosine
    relation supplies a complementary phase-insensitive term.
    """
    def __init__(
        self, token_dim: int, topk_cap: int = 6, lag_min: int = 0, lag_max_cap: int = 16,
        lag_topk: int = 2, dropout: float = 0.1, dynamic_signed_relation: bool = False,
        dynamic_subseries: int = 2, use_hypergraph: bool = True, diffusion_steps: int = 3,
        lag_power: float = 1.25, lag_mix: float = 0.70, **_: dict,
    ):
        super().__init__()
        del lag_min, lag_topk, dynamic_signed_relation, dynamic_subseries, use_hypergraph
        self.tokenizer = SharedVariableTokenizer(token_dim, dropout)
        self.topk_cap = int(topk_cap)
        self.lag_max = int(lag_max_cap)
        self.lag_power = float(lag_power)
        self.lag_mix = float(lag_mix)
        self.diffusion = HypergraphDiffusion(diffusion_steps)
        self.out_norm = nn.LayerNorm(token_dim)
        self.last_H = self.last_H_soft = None
        self.last_base = self.last_propagated = None
        self.last_diffusion_energy = None
        self.last_P = None
        self.last_current_P = None
        self.last_topology_shift = None
        self.last_lag_similarity = None
        self.last_semantic_affinity = None
        self.last_causal_affinity = None
        self.last_pair_features = None
        self.last_relation_filter = None
        self.last_states = None
        self.last_reference_index = None

    @staticmethod
    def _standardise(x: torch.Tensor):
        return (x - x.mean(dim=1, keepdim=True)) / (x.std(dim=1, keepdim=True, unbiased=False) + 1e-5)

    def _lag_integral(self, x: torch.Tensor):
        xs = self._standardise(x)
        b, t, c = xs.shape
        max_lag = min(self.lag_max, max(0, t - 2))
        acc = x.new_zeros((b, c, c))
        wsum = 0.0
        for lag in range(max_lag + 1):
            if lag == 0:
                a, d = xs, xs
            else:
                a, d = xs[:, lag:], xs[:, :-lag]
            corr = torch.einsum("btc,btd->bcd", a, d) / max(1, a.size(1))
            w = (1.0 + float(lag)) ** (-self.lag_power)
            acc = acc + float(w) * corr.abs()
            wsum += float(w)
        return acc / max(wsum, 1e-8)

    @staticmethod
    def _spectral_affinity(x: torch.Tensor):
        # Magnitude-spectrum cosine, excluding DC.
        spec = torch.fft.rfft(x, dim=1).abs()
        if spec.size(1) > 1:
            spec = spec[:, 1:]
        spec = spec.transpose(1, 2)  # [B,C,F]
        spec = F.normalize(spec + 1e-8, dim=-1)
        return torch.einsum("bcf,bdf->bcd", spec, spec).clamp(0.0, 1.0)

    def forward(self, x: torch.Tensor, reference_P: torch.Tensor | None = None, reference_is_atlas: bool = False):
        base = self.tokenizer(x)
        lag = self._lag_integral(x)
        spectral = self._spectral_affinity(x)
        A = self.lag_mix * lag + (1.0 - self.lag_mix) * spectral
        eye = torch.eye(A.size(1), device=A.device, dtype=A.dtype).unsqueeze(0)
        A = (A + eye).clamp_min(0.0)
        H = _neighbourhood_incidence(A, min(self.topk_cap, A.size(1)))
        diffused, propagated, P, current_P, energy, states, reference_index = self.diffusion(
            base, H, reference_P=reference_P, reference_is_atlas=reference_is_atlas
        )
        out = self.out_norm(diffused)
        self.last_H = H
        self.last_H_soft = H
        self.last_base = base
        self.last_propagated = propagated
        self.last_diffusion_energy = energy
        self.last_P = P
        self.last_current_P = current_P
        self.last_topology_shift = (current_P - P).square().mean(dim=-1).add(1e-12).sqrt()
        self.last_lag_similarity = lag
        self.last_semantic_affinity = spectral
        self.last_causal_affinity = A
        self.last_pair_features = A.unsqueeze(-1)
        self.last_relation_filter = A
        self.last_states = states
        self.last_reference_index = reference_index
        lag_idx = A.argmax(dim=-1)
        return out, H, lag_idx
