"""Markov State Model (MSM) and 2D Free Energy Surface utilities compatible with deeptime/msmneo."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from deeptime.clustering import KMeans
from deeptime.markov.msm import MaximumLikelihoodMSM


@dataclass
class MSMResult:
    """Container for fitted KMeans + reversible MSM and equilibrium frame weights."""

    n_clusters: int
    lagtime: int
    n_active_states: int
    dtrajs: list[np.ndarray]
    weights: np.ndarray
    stationary_distribution: np.ndarray


def build_reversible_msm(
    feature_trajs: Sequence[np.ndarray],
    n_clusters: int = 100,
    max_iter: int = 75,
    lagtime: int = 100,
    fixed_seed: int = 1,
    n_jobs: int = 4,
) -> MSMResult:
    """Cluster feature trajectories via K-means++ and fit a reversible ML-MSM in deeptime.

    Parameters
    ----------
    feature_trajs : sequence of 2D numpy arrays
        List of trajectory feature arrays, e.g., sin/cos-transformed side-chain dihedrals.
    n_clusters : int
        Number of K-means microstates.
    max_iter : int
        Maximum K-means iterations.
    lagtime : int
        MSM lag time in frames.
    fixed_seed : int
        Deterministic random seed for K-means++ initialization.
    n_jobs : int
        Number of parallel threads for K-means clustering.

    Returns
    -------
    MSMResult
        Fitted clustering, discrete trajectories, active state count, and normalized
        equilibrium frame weights concatenated across all trajectories.
    """
    concat = np.concatenate(feature_trajs).astype(np.float64)
    clustering = (
        KMeans(
            n_clusters=n_clusters,
            init_strategy="kmeans++",
            max_iter=max_iter,
            fixed_seed=fixed_seed,
            n_jobs=n_jobs,
        )
        .fit(concat)
        .fetch_model()
    )
    dtrajs = [clustering.transform(t.astype(np.float64)) for t in feature_trajs]
    msm = MaximumLikelihoodMSM(reversible=True, lagtime=lagtime).fit(dtrajs).fetch_model()
    traj_weights = msm.compute_trajectory_weights(dtrajs)
    weights = np.concatenate(traj_weights).astype(np.float64)
    weights /= weights.sum()

    return MSMResult(
        n_clusters=n_clusters,
        lagtime=lagtime,
        n_active_states=int(msm.n_states),
        dtrajs=dtrajs,
        weights=weights,
        stationary_distribution=np.asarray(msm.stationary_distribution, dtype=np.float64),
    )


def compute_fes_2d(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None = None,
    nbins: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a 2D free energy surface F(x, y) = -ln P(x, y) in kT units (minimum shifted to 0).

    Matches ``pyemma.plots.plot_free_energy(..., legacy=False)`` without requiring PyEMMA.
    """
    hist, xedge, yedge = np.histogram2d(x, y, bins=nbins, weights=weights)
    xc = 0.5 * (xedge[:-1] + xedge[1:])
    yc = 0.5 * (yedge[:-1] + yedge[1:])
    hist = hist.T
    pi = hist / hist.sum()

    fes = np.full_like(pi, np.nan, dtype=np.float64)
    mask = pi > 0
    fes[mask] = -np.log(pi[mask])
    fes[mask] -= np.nanmin(fes[mask])
    return xc, yc, fes
