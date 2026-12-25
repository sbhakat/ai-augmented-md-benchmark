"""Reusable utilities for benchmarking generative ensembles against MD-MSM FES in msmneo."""

from .msm import build_reversible_msm, compute_fes_2d, compute_pcca, assign_points_to_pcca, apply_core_threshold
from .features import load_ensemble, extract_residue_chi1_chi2, extract_atom_pair_distance
from .plotting import (
    plot_fes_background,
    plot_fes_overlay,
    plot_fes_panels,
    plot_standalone_pie,
    plot_multipanel_pie,
    plot_standalone_legend,
)

__all__ = [
    "build_reversible_msm",
    "compute_fes_2d",
    "compute_pcca",
    "assign_points_to_pcca",
    "apply_core_threshold",
    "load_ensemble",
    "extract_residue_chi1_chi2",
    "extract_atom_pair_distance",
    "plot_fes_background",
    "plot_fes_overlay",
    "plot_fes_panels",
    "plot_standalone_pie",
    "plot_multipanel_pie",
    "plot_standalone_legend",
]
