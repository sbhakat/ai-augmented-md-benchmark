#!/usr/bin/env python3
"""Reproducible Human GlyT1 analysis pipeline (msmneo / MSMBuilder Neo + deeptime + MDTraj).

Builds a reversible distance-based Markov State Model (`msmdist`) on 34 adaptive MD
trajectories (8 Occluded + 10 Inward + 16 Outward = 340,034 frames at dt = 10 ps,
3.40 us aggregate; K-means++ k = 200, reversible MSM lag = 2500 frames = 25 ns) in the
2D extracellular/intracellular gating coordinate space:
  - d1 (x-axis): R71 - D474 (TM1 <-> TM10) CA-CA distance (nm)  [cutoff = 1.10 nm]
  - d6 (y-axis): Y62 - W322 (TM1 <-> TM6)  CA-CA distance (nm)  [cutoff = 1.18 nm]

Projects rMSA-AF2 (n = 50), BioEmu-2 (n = 200), Gibbs 300 K (n = 100), and
optionally Gibbs 310 K (automatically detected if present in `data/`) onto the
MSM-reweighted Free Energy Surface and quantifies the four conformational states:
  - Inward:     R71-D474 < 1.10 nm  and  Y62-W322 > 1.18 nm
  - Occluded:   R71-D474 < 1.10 nm  and  Y62-W322 <= 1.18 nm
  - Outward:    R71-D474 >= 1.10 nm and  Y62-W322 <= 1.18 nm
  - Unassigned: R71-D474 >= 1.10 nm and  Y62-W322 > 1.18 nm  (double-open)

Residue numbering offset (verified on GlyT1 mmCIF structures, 570 residues):
  canonical_resSeq = local_1based + 44  (0-based MDTraj resid = canonical - 45)
  - Y62  -> TYR 18  (resid 17)
  - R71  -> ARG 27  (resid 26)
  - W322 -> TRP 278 (resid 277)
  - D474 -> ASP 430 (resid 429)

Fixes two bugs from the legacy PyEMMA notebook (`mom-ml-cv.ipynb`):
  1. Cells 74/76 passed `weightdist=...` (ignored by PyEMMA with a UserWarning),
     producing an unweighted FES; here `weights=msm_res.weights` is properly applied.
  2. Cell 77 indexed `weightsdist` (ordered Occluded + Inward + Outward) using masks
     built on `geometric` (ordered Inward + Outward + Occluded); here masks are
     computed directly on `dxxcomb` aligned 1:1 with `msm_res.weights`.

Usage (in msmneo environment):
    python systems/glyt1/run_glyt1.py
    python systems/glyt1/run_glyt1.py --featurize-only
"""

from __future__ import annotations

import argparse
import pickle
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
import mdtraj as md
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from msmneo_bench import (  # noqa: E402
    build_reversible_msm,
    compute_fes_2d,
    plot_fes_background,
    plot_fes_overlay,
    plot_multipanel_pie,
    plot_standalone_legend,
    plot_standalone_pie,
)
from msmneo_bench.plotting import _render_pie_on_axis, configure_mpl  # noqa: E402

# -----------------------------------------------------------------------------
# GlyT1 Residue Offset & Gate Definitions
#   canonical = local_1based + 44  ->  0-based MDTraj resid = canonical - 45
# -----------------------------------------------------------------------------
RESIDUE_OFFSET = 44
CANONICAL_RESIDUES = {
    62:  "TYR",  # Y62  (local TYR 18,  resid 17)
    71:  "ARG",  # R71  (local ARG 27,  resid 26)
    322: "TRP",  # W322 (local TRP 278, resid 277)
    474: "ASP",  # D474 (local ASP 430, resid 429)
}

D1_CUTOFF_NM = 1.10  # R71 - D474 (TM1 <-> TM10) extracellular gate cutoff
D6_CUTOFF_NM = 1.18  # Y62 - W322 (TM1 <-> TM6)  intracellular gate cutoff

XLIM = (0.75, 1.60)
YLIM = (0.80, 1.80)
XLABEL = "R71 – D474 (TM1 ↔ TM10) (nm)"
YLABEL = "Y62 – W322 (TM1 ↔ TM6) (nm)"

Y62_LIM = (-np.pi, np.pi)
Y62_XLABEL = r"Y62 $\chi_1$ (radian)"
Y62_YLABEL = r"Y62 $\chi_2$ (radian)"

# Candidate mmCIF filenames in data/ (supports both .cif and .cif.gz)
CIF_CANDIDATES = {
    "bioemu2": [
        "human-glycine-transporter-n200-bioemu2.cif.gz",
        "human-glycine-transporter-n200-bioemu2.cif",
    ],
    "gibbs300": [
        "human-glycin-transporter-t300-n100-gibbs.cif",
        "human-glycin-transporter-t300-n100-gibbs.cif.gz",
        "human-glycine-transporter-t300-n100-gibbs.cif",
        "human-glycine-transporter-t300-n100-gibbs.cif.gz",
    ],
    "gibbs310": [
        "human-glycine-transporter-n100-t310-gibbs.cif",
        "human-glycine-transporter-n100-t310-gibbs.cif.gz",
        "human-glycin-transporter-t310-n100-gibbs.cif",
        "human-glycin-transporter-t310-n100-gibbs.cif.gz",
        "human-glycine-transporter-t310-n100-gibbs.cif",
        "human-glycine-transporter-t310-n100-gibbs.cif.gz",
    ],
}

STATE_KEYS = ["Inward", "Occluded", "Outward", "Unassigned"]

STATE_LABELS = {
    "Inward":     "Inward",
    "Occluded":   "Occluded",
    "Outward":    "Outward",
    "Unassigned": "Unassigned",
}

STATE_DESC = {
    "Inward":     r"Inward: $\mathrm{R71\text{–}D474} < 1.10\ \mathrm{nm},\ \mathrm{Y62\text{–}W322} > 1.18\ \mathrm{nm}$",
    "Occluded":   r"Occluded: $\mathrm{R71\text{–}D474} < 1.10\ \mathrm{nm},\ \mathrm{Y62\text{–}W322} \leq 1.18\ \mathrm{nm}$",
    "Outward":    r"Outward: $\mathrm{R71\text{–}D474} \geq 1.10\ \mathrm{nm},\ \mathrm{Y62\text{–}W322} \leq 1.18\ \mathrm{nm}$",
    "Unassigned": r"Unassigned (Double-open): $\mathrm{R71\text{–}D474} \geq 1.10\ \mathrm{nm},\ \mathrm{Y62\text{–}W322} > 1.18\ \mathrm{nm}$",
}

STATE_DESC_COMPACT = {
    "Inward":     r"Inward ($d_1 < 1.10,\ d_6 > 1.18\ \mathrm{nm}$)",
    "Occluded":   r"Occluded ($d_1 < 1.10,\ d_6 \leq 1.18\ \mathrm{nm}$)",
    "Outward":    r"Outward ($d_1 \geq 1.10,\ d_6 \leq 1.18\ \mathrm{nm}$)",
    "Unassigned": r"Unassigned ($d_1 \geq 1.10,\ d_6 > 1.18\ \mathrm{nm}$)",
}

# Okabe-Ito seaborn colorblind palette (exact order used in mom-ml-cv.ipynb Cells 63 & 77)
STATE_COLORS = {
    "Inward":     "#0173B2",  # rich blue
    "Occluded":   "#DE8F05",  # warm amber
    "Outward":    "#029E73",  # bluish green
    "Unassigned": "#D55E00",  # vermilion
}

TEXT_COLORS = {
    "Inward":     "white",
    "Occluded":   "#111111",
    "Outward":    "white",
    "Unassigned": "white",
}

# Y62 chi1 rotamer states (trans / gauche- / gauche+)
Y62_STATE_KEYS = ["trans", "gauche-", "gauche+"]

Y62_STATE_LABELS = {
    "trans":   "trans",
    "gauche-": "gauche−",
    "gauche+": "gauche+",
}

Y62_STATE_DESC = {
    "trans":   r"trans: $|\chi_1| > 2.0\ \mathrm{rad}$",
    "gauche-": r"gauche−: $-2.0 \leq \chi_1 < 0.0\ \mathrm{rad}$",
    "gauche+": r"gauche+: $0.0 \leq \chi_1 \leq 2.0\ \mathrm{rad}$",
}

Y62_STATE_DESC_COMPACT = {
    "trans":   r"trans ($|\chi_1| > 2.0\ \mathrm{rad}$)",
    "gauche-": r"gauche− ($-2.0 \leq \chi_1 < 0.0\ \mathrm{rad}$)",
    "gauche+": r"gauche+ ($0.0 \leq \chi_1 \leq 2.0\ \mathrm{rad}$)",
}

Y62_STATE_COLORS = {
    "trans":   "#0173B2",  # rich blue
    "gauche-": "#DE8F05",  # warm amber
    "gauche+": "#029E73",  # bluish green
}

Y62_TEXT_COLORS = {
    "trans":   "white",
    "gauche-": "#111111",
    "gauche+": "white",
}


def make_scatter_style(key: str, n: int) -> dict:
    """Consistent scatter styling across GlyT1 FES overlays."""
    base = {
        "af2":      dict(color="#1A1A1A", marker="o", s=46, edgecolor="white", linewidth=0.65, alpha=0.88, zorder=7),
        "bioemu2":  dict(color="#E6194B", marker="D", s=40, edgecolor="black", linewidth=0.50, alpha=0.82, zorder=6),
        "gibbs300": dict(color="#FF8C00", marker="s", s=40, edgecolor="black", linewidth=0.50, alpha=0.82, zorder=6),
        "gibbs310": dict(color="#00CED1", marker="v", s=46, edgecolor="black", linewidth=0.50, alpha=0.82, zorder=6),
    }[key]
    names = {
        "af2":      f"rMSA-AF2 (n={n})",
        "bioemu2":  f"BioEmu-2 (n={n})",
        "gibbs300": f"Gibbs 300 K (n={n})",
        "gibbs310": f"Gibbs 310 K (n={n})",
    }
    return {**base, "label": names[key]}


def find_cif_file(data_dir: Path, key: str) -> Path | None:
    """Locate an mmCIF or gzipped mmCIF file in data_dir for a given ensemble key."""
    for fname in CIF_CANDIDATES.get(key, []):
        p = data_dir / fname
        if p.exists():
            return p
    # Fallback glob for gibbs310 in case filename has a variant spelling
    if key == "gibbs310":
        for pat in ("*310*gibbs*.cif*", "*gibbs*310*.cif*"):
            matches = sorted(data_dir.glob(pat))
            if matches:
                return matches[0]
    return None


def extract_glyt1_cif_features(cif_path: Path) -> dict[str, np.ndarray]:
    """Extract R71-D474 (d1) and Y62-W322 (d6) CA-CA distances and Y62 chi1/chi2 from mmCIF."""
    traj = md.load(str(cif_path))
    top = traj.topology

    for canon_res, expected_name in CANONICAL_RESIDUES.items():
        r0 = canon_res - RESIDUE_OFFSET - 1
        actual = top.residue(r0).name
        if actual != expected_name:
            raise ValueError(
                f"Residue mismatch in {cif_path.name}: expected {expected_name} at "
                f"canonical {canon_res} (0-based resid {r0}), found {actual}"
            )

    def ca_idx(canon_res: int) -> int:
        r0 = canon_res - RESIDUE_OFFSET - 1
        sel = top.select(f"resid {r0} and name CA")
        if len(sel) != 1:
            raise ValueError(f"Expected 1 CA atom for canonical residue {canon_res} (resid {r0}), got {sel}")
        return int(sel[0])

    pairs = np.array([
        [ca_idx(71), ca_idx(474)],   # d1: R71 - D474 (TM1 <-> TM10)
        [ca_idx(62), ca_idx(322)],   # d6: Y62 - W322 (TM1 <-> TM6)
    ])
    dists = md.compute_distances(traj, pairs, periodic=False)

    # Also extract Y62 chi1 and chi2 (radians) to match COLVAR-geometric metadata
    y62_r0 = 62 - RESIDUE_OFFSET - 1
    y62_atoms = {
        name: int(top.select(f"resid {y62_r0} and name {name}")[0])
        for name in ("N", "CA", "CB", "CG", "CD1")
    }
    chi_quads = np.array([
        [y62_atoms["N"], y62_atoms["CA"], y62_atoms["CB"], y62_atoms["CG"]],
        [y62_atoms["CA"], y62_atoms["CB"], y62_atoms["CG"], y62_atoms["CD1"]],
    ])
    chis = md.compute_dihedrals(traj, chi_quads, periodic=False)

    return {
        "d1": dists[:, 0].astype(np.float64),
        "d6": dists[:, 1].astype(np.float64),
        "y62_chi1": chis[:, 0].astype(np.float64),
        "y62_chi2": chis[:, 1].astype(np.float64),
    }


def load_af2_colvar(colvar_path: Path) -> dict[str, np.ndarray]:
    """Load rMSA-AF2 COLVAR-geometric (columns: time d1 d2 d3 argasp.1 argser.1 d6 y18chi1 y18chi2)."""
    arr = np.loadtxt(colvar_path, comments="#", ndmin=2)
    return {
        "d1": arr[:, 1].astype(np.float64),
        "d6": arr[:, 6].astype(np.float64),
        "y62_chi1": arr[:, 7].astype(np.float64),
        "y62_chi2": arr[:, 8].astype(np.float64),
    }


def featurize_and_save_ensembles(data_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    """Featurize rMSA-AF2 + available generative mmCIF ensembles and export .csv and .pkl files."""
    ensembles: dict[str, dict[str, np.ndarray]] = {}

    af2_path = data_dir / "COLVAR-geometric"
    if af2_path.exists():
        ensembles["af2"] = load_af2_colvar(af2_path)
        _save_ensemble_table(data_dir, "af2", ensembles["af2"])

    for key in ("bioemu2", "gibbs300", "gibbs310"):
        cif_path = find_cif_file(data_dir, key)
        if cif_path is not None:
            print(f"   Loading {key}: {cif_path.name} ...")
            feats = extract_glyt1_cif_features(cif_path)
            ensembles[key] = feats
            _save_ensemble_table(data_dir, key, feats)
        else:
            if key == "gibbs310":
                print("   Note: Gibbs 310 K mmCIF not yet present in data/ (skipping for now).")
            else:
                raise FileNotFoundError(f"Missing required mmCIF file for {key} in {data_dir}")

    return ensembles


def _save_ensemble_table(data_dir: Path, key: str, feats: dict[str, np.ndarray]) -> None:
    df = pd.DataFrame({
        "frame": np.arange(len(feats["d1"])),
        "d1_r71_d474_nm": feats["d1"],
        "d6_y62_w322_nm": feats["d6"],
        "y62_chi1_rad": feats["y62_chi1"],
        "y62_chi2_rad": feats["y62_chi2"],
    })
    df.to_csv(data_dir / f"featurized_{key}.csv", index=False)
    with open(data_dir / f"featurized_{key}.pkl", "wb") as f:
        pickle.dump(feats, f)


def compute_state_populations(
    d1: np.ndarray,
    d6: np.ndarray,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute normalized 4-state populations (Inward, Occluded, Outward, Unassigned)."""
    if weights is None:
        w = np.ones(len(d1), dtype=np.float64) / len(d1)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum()
    masks = {
        "Inward":     (d6 >  D6_CUTOFF_NM) & (d1 <  D1_CUTOFF_NM),
        "Occluded":   (d6 <= D6_CUTOFF_NM) & (d1 <  D1_CUTOFF_NM),
        "Outward":    (d6 <= D6_CUTOFF_NM) & (d1 >= D1_CUTOFF_NM),
        "Unassigned": (d6 >  D6_CUTOFF_NM) & (d1 >= D1_CUTOFF_NM),
    }
    raw = {k: float(w[m].sum()) for k, m in masks.items()}
    total = sum(raw.values())
    return {k: v / total for k, v in raw.items()}


def compute_y62_rotamer_populations(
    chi1: np.ndarray,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute canonical Y62 chi1 rotamer populations (trans, gauche-, gauche+)."""
    if weights is None:
        w = np.ones(len(chi1), dtype=np.float64) / len(chi1)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum()
    masks = {
        "trans":   np.abs(chi1) > 2.0,
        "gauche-": (chi1 >= -2.0) & (chi1 < 0.0),
        "gauche+": (chi1 >= 0.0) & (chi1 <= 2.0),
    }
    raw = {k: float(w[m].sum()) for k, m in masks.items()}
    total = sum(raw.values())
    return {k: v / total for k, v in raw.items()}


def plot_single_fes(
    xc: np.ndarray,
    yc: np.ndarray,
    fes: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    style: dict,
    out_path: Path,
    *,
    xlabel: str = XLABEL,
    ylabel: str = YLABEL,
    xlim: tuple[float, float] = XLIM,
    ylim: tuple[float, float] = YLIM,
    vlines: tuple[float, ...] = (D1_CUTOFF_NM,),
    hlines: tuple[float, ...] = (D6_CUTOFF_NM,),
    dpi: int = 400,
) -> Path:
    """Clean standalone single-ensemble FES projection (no header, no inset box)."""
    configure_mpl(dpi=dpi)
    fig, ax = plt.subplots(figsize=(9.2, 8.0))
    cf = plot_fes_background(ax, xc, yc, fes, alpha=0.52)

    for xv in vlines:
        ax.axvline(xv, color="black", linestyle="--", linewidth=2.0, zorder=3)
    for yv in hlines:
        ax.axhline(yv, color="black", linestyle="--", linewidth=2.0, zorder=3)
    ax.scatter(x, y, **style)

    ax.set_xlabel(xlabel, fontsize=23)
    ax.set_ylabel(ylabel, fontsize=23)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.tick_params(axis="both", labelsize=18)

    cbar = fig.colorbar(cf, ax=ax, pad=0.03, fraction=0.046)
    cbar.set_label("free energy / kT", fontsize=18, labelpad=10)
    cbar.locator = MultipleLocator(2)
    cbar.update_ticks()
    cbar.ax.tick_params(labelsize=15)

    leg = ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=1,
        fontsize=14.5,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
        markerscale=1.1,
    )
    leg.set_zorder(11)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fes_panels(
    xc: np.ndarray,
    yc: np.ndarray,
    fes: np.ndarray,
    panel_specs: list[dict],
    out_path: Path,
    *,
    xlabel: str = XLABEL,
    ylabel: str = YLABEL,
    xlim: tuple[float, float] = XLIM,
    ylim: tuple[float, float] = YLIM,
    vlines: tuple[float, ...] = (D1_CUTOFF_NM,),
    hlines: tuple[float, ...] = (D6_CUTOFF_NM,),
    dpi: int = 400,
) -> Path:
    """Side-by-side FES comparison grid (1x3 for 3 ensembles; 2x2 for 4 ensembles)."""
    configure_mpl(dpi=dpi)
    n_panels = len(panel_specs)
    if n_panels <= 3:
        nrows, ncols = 1, n_panels
        figsize = (6.3 * ncols, 6.5)
    else:
        nrows, ncols = 2, 2
        figsize = (13.4, 12.2)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True, sharey=True)
    axes_flat = np.atleast_1d(axes).ravel()
    cf_ref = None

    for idx, (ax, spec) in enumerate(zip(axes_flat, panel_specs)):
        cf_ref = plot_fes_background(ax, xc, yc, fes, alpha=0.50)
        for xv in vlines:
            ax.axvline(xv, color="black", linestyle="--", linewidth=1.8, zorder=3)
        for yv in hlines:
            ax.axhline(yv, color="black", linestyle="--", linewidth=1.8, zorder=3)
        ax.scatter(spec["x"], spec["y"], **spec["style"])
        ax.set_title(spec["title"], fontsize=17.0, fontweight="bold", pad=10)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.tick_params(axis="both", labelsize=14.5)
        row = idx // ncols
        col = idx % ncols
        if row == nrows - 1:
            ax.set_xlabel(xlabel, fontsize=17.5)
        if col == 0:
            ax.set_ylabel(ylabel, fontsize=17.5)

    if nrows == 1:
        fig.subplots_adjust(left=0.06, right=0.89, top=0.88, bottom=0.14, wspace=0.08)
        cbar_ax = fig.add_axes([0.91, 0.16, 0.018, 0.70])
    else:
        fig.subplots_adjust(left=0.08, right=0.88, top=0.93, bottom=0.08, wspace=0.08, hspace=0.16)
        cbar_ax = fig.add_axes([0.90, 0.16, 0.022, 0.68])

    cbar = fig.colorbar(cf_ref, cax=cbar_ax)
    cbar.set_label("free energy / kT", fontsize=17, labelpad=10)
    cbar.locator = MultipleLocator(2)
    cbar.update_ticks()
    cbar.ax.tick_params(labelsize=14)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_combined_fes(
    xc: np.ndarray,
    yc: np.ndarray,
    fes: np.ndarray,
    series: list[tuple[np.ndarray, np.ndarray, dict]],
    out_path: Path,
    *,
    xlabel: str = XLABEL,
    ylabel: str = YLABEL,
    xlim: tuple[float, float] = XLIM,
    ylim: tuple[float, float] = YLIM,
    vlines: tuple[float, ...] = (D1_CUTOFF_NM,),
    hlines: tuple[float, ...] = (D6_CUTOFF_NM,),
    dpi: int = 400,
) -> Path:
    """Clean combined FES overlay with balanced 2-column legend above (no header/inset)."""
    configure_mpl(dpi=dpi)
    fig, ax = plt.subplots(figsize=(10.2, 8.4))
    cf = plot_fes_background(ax, xc, yc, fes, alpha=0.50)

    for xv in vlines:
        ax.axvline(xv, color="black", linestyle="--", linewidth=2.0, zorder=3)
    for yv in hlines:
        ax.axhline(yv, color="black", linestyle="--", linewidth=2.0, zorder=3)
    for x, y, style in series:
        ax.scatter(x, y, **style)

    ax.set_xlabel(xlabel, fontsize=24)
    ax.set_ylabel(ylabel, fontsize=24)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.tick_params(axis="both", labelsize=19)

    cbar = fig.colorbar(cf, ax=ax, pad=0.03, fraction=0.046)
    cbar.set_label("free energy / kT", fontsize=19, labelpad=10)
    cbar.locator = MultipleLocator(2)
    cbar.update_ticks()
    cbar.ax.tick_params(labelsize=15)

    ncol = 2 if len(series) == 4 else len(series)
    leg = ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=ncol,
        fontsize=13.5,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
        columnspacing=1.2,
        handletextpad=0.45,
        markerscale=1.1,
    )
    leg.set_zorder(11)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_pie_summary(
    ensembles_pies: list[tuple[str, dict[str, float]]],
    out_path: Path,
    dpi: int = 500,
) -> Path:
    """Multi-panel conformational state pie summary with shared explicit-threshold legend."""
    if len(ensembles_pies) == 5:
        return plot_multipanel_pie(
            ensembles=ensembles_pies,
            state_keys=STATE_KEYS,
            state_labels=STATE_LABELS,
            state_desc_compact=STATE_DESC_COMPACT,
            state_colors=STATE_COLORS,
            text_colors=TEXT_COLORS,
            suptitle="Human GlyT1 — Conformational State Populations (Distance MSM)",
            legend_title="GlyT1 Gating States ($d_1$ = R71–D474, $d_6$ = Y62–W322)",
            legend_note="MD MSM weighted by reversible MSM stationary\ndistribution (k = 200, lag = 25 ns).",
            out_path=out_path,
            dpi=dpi,
        )

    configure_mpl(dpi=dpi)
    n = len(ensembles_pies)
    tags = [f"({chr(65 + i)})" for i in range(n)]
    nrows, ncols = 2, 2
    figsize = (13.0, 10.8)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax in axes_flat[n:]:
        ax.axis("off")

    for tag, ax, (title, probs) in zip(tags, axes_flat, ensembles_pies):
        _render_pie_on_axis(
            ax, probs, STATE_KEYS, STATE_LABELS, STATE_COLORS, TEXT_COLORS, font_scale=0.90
        )
        ax.set_title(f"{tag}  {title}", fontsize=16.5, fontweight="bold", pad=12)
        ax.set_xlim(-1.95, 1.65)
        ax.set_ylim(-1.18, 1.30)

    handles = [
        Patch(facecolor=STATE_COLORS[k], edgecolor="white", linewidth=1.2, label=STATE_DESC_COMPACT[k])
        for k in STATE_KEYS
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=2,
        frameon=True,
        facecolor="#F8F9FA",
        edgecolor="#CCCCCC",
        fontsize=12.0,
        title="GlyT1 Gating States ($d_1$ = R71–D474 TM1↔TM10, $d_6$ = Y62–W322 TM1↔TM6)",
        title_fontsize=12.8,
        columnspacing=1.8,
        labelspacing=0.65,
        borderpad=0.75,
    )
    fig.suptitle("Human GlyT1 — Conformational State Populations (Distance MSM)", fontsize=19.0, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.90, bottom=0.16, wspace=0.06, hspace=0.22)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_lag_convergence(df_lag: pd.DataFrame, out_path: Path, dpi: int = 400) -> Path:
    """Plot distance-MSM macrostate population stability across lag times (2-25 ns)."""
    configure_mpl(dpi=dpi)
    fig, ax = plt.subplots(figsize=(8.6, 5.4))

    for state in STATE_KEYS:
        ax.plot(
            df_lag["lag_ns"],
            df_lag[f"{state}_pct"],
            marker="o",
            linewidth=2.4,
            markersize=7.5,
            color=STATE_COLORS[state],
            label=state,
        )

    ax.axvline(25.0, color="#555555", linestyle=":", linewidth=1.6, label="Selected lag (25 ns)")
    ax.set_xlabel("MSM Lag Time (ns)", fontsize=17)
    ax.set_ylabel("Equilibrium Population (%)", fontsize=17)
    ax.set_ylim(0, 58)
    ax.grid(True, alpha=0.28, linestyle="--")
    ax.tick_params(axis="both", labelsize=14)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        fontsize=12.0,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
    )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Human GlyT1 generative AI vs. distance-MSM benchmark")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--fig-dir", type=Path, default=Path(__file__).resolve().parent / "figures")
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--mirror-fig-dir", type=Path, default=None)
    parser.add_argument("--featurize-only", action="store_true")
    parser.add_argument("--use-cached-features", action="store_true")
    parser.add_argument("--n-clusters", type=int, default=200)
    parser.add_argument("--lagtime", type=int, default=2500)
    parser.add_argument("--max-iter", type=int, default=100)
    args = parser.parse_args()

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    if args.use_cached_features:
        print("1. Loading cached GlyT1 featurized ensembles from data/featurized_*.pkl...")
        ensembles = {}
        for key in ("af2", "bioemu2", "gibbs300", "gibbs310"):
            pkl_path = args.data_dir / f"featurized_{key}.pkl"
            if pkl_path.exists():
                with open(pkl_path, "rb") as f:
                    ensembles[key] = pickle.load(f)
    else:
        print("1. Featurizing GlyT1 ensembles (rMSA-AF2, BioEmu-2, Gibbs 300 K [+ Gibbs 310 K if present])...")
        ensembles = featurize_and_save_ensembles(args.data_dir)
    if args.featurize_only:
        print("Featurization complete (--featurize-only).")
        return

    print(
        f"2. Loading GlyT1 MD distance pickles and fitting reversible distance MSM "
        f"(k={args.n_clusters}, lag={args.lagtime} frames = {args.lagtime * 0.01:.1f} ns)..."
    )
    with open(args.data_dir / "distance_occluded.pkl", "rb") as f:
        dist_occ = pickle.load(f)
    with open(args.data_dir / "distance_inward.pkl", "rb") as f:
        dist_inw = pickle.load(f)
    with open(args.data_dir / "distance_outward.pkl", "rb") as f:
        dist_out = pickle.load(f)

    dist_comb = [np.asarray(t, dtype=np.float64) for t in (dist_occ + dist_inw + dist_out)]
    dxx_comb = np.concatenate(dist_comb, axis=0)
    print(
        f"   Trajectories: {len(dist_occ)} Occluded + {len(dist_inw)} Inward + "
        f"{len(dist_out)} Outward = {len(dist_comb)} total ({len(dxx_comb):,} frames)"
    )

    msm_res = build_reversible_msm(
        dist_comb,
        n_clusters=args.n_clusters,
        lagtime=args.lagtime,
        max_iter=args.max_iter,
        fixed_seed=1,
        n_jobs=4,
    )
    print(
        f"   Active states: {msm_res.n_active_states}/{msm_res.n_clusters}, "
        f"total frames: {len(msm_res.weights):,}"
    )

    d1_md = dxx_comb[:, 0]
    d6_md = dxx_comb[:, 1]
    weights = msm_res.weights

    # 3. Lag-time convergence diagnostics using the same k-means discretization
    print("3. Computing distance-MSM lag-time convergence (2 to 25 ns)...")
    from deeptime.markov.msm import MaximumLikelihoodMSM  # noqa: E402

    lag_rows = []
    for lag in (200, 500, 1000, 1500, 2000, 2500):
        m_lag = MaximumLikelihoodMSM(reversible=True, lagtime=lag).fit(msm_res.dtrajs).fetch_model()
        w_lag = np.concatenate(m_lag.compute_trajectory_weights(msm_res.dtrajs))
        w_lag = w_lag / w_lag.sum()
        p_lag = compute_state_populations(d1_md, d6_md, weights=w_lag)
        ts_ns = m_lag.timescales(k=3) * 0.01  # dt = 10 ps = 0.01 ns
        lag_rows.append({
            "lag_frames": lag,
            "lag_ns": lag * 0.01,
            "active_states": m_lag.n_states,
            "Inward_pct": round(p_lag["Inward"] * 100.0, 2),
            "Occluded_pct": round(p_lag["Occluded"] * 100.0, 2),
            "Outward_pct": round(p_lag["Outward"] * 100.0, 2),
            "Unassigned_pct": round(p_lag["Unassigned"] * 100.0, 2),
            "its1_ns": round(float(ts_ns[0]), 2) if len(ts_ns) > 0 else np.nan,
            "its2_ns": round(float(ts_ns[1]), 2) if len(ts_ns) > 1 else np.nan,
            "its3_ns": round(float(ts_ns[2]), 2) if len(ts_ns) > 2 else np.nan,
        })
    df_lag = pd.DataFrame(lag_rows)
    df_lag.to_csv(args.results_dir / "glyt1_msm_lag_convergence.csv", index=False)
    plot_lag_convergence(df_lag, args.fig_dir / "glyt1_lag_convergence.png")

    # 4. State populations & summary statistics
    print("4. Computing 4-state populations and ensemble summary tables...")
    pop_md = compute_state_populations(d1_md, d6_md, weights=weights)
    pop_unw = compute_state_populations(d1_md, d6_md, weights=None)

    display_names = {
        "af2":      f"rMSA-AF2 (n = {len(ensembles['af2']['d1'])})",
        "bioemu2":  f"BioEmu-2 (n = {len(ensembles['bioemu2']['d1'])})",
        "gibbs300": f"Gibbs 300 K (n = {len(ensembles['gibbs300']['d1'])})",
    }
    if "gibbs310" in ensembles:
        display_names["gibbs310"] = f"Gibbs 310 K (n = {len(ensembles['gibbs310']['d1'])})"

    pop_table: dict[str, dict[str, float]] = {
        "MD MSM": pop_md,
        "Unweighted MD": pop_unw,
    }
    for key in display_names:
        pop_table[display_names[key]] = compute_state_populations(
            ensembles[key]["d1"], ensembles[key]["d6"], weights=None
        )

    pop_rows = []
    for name, probs in pop_table.items():
        row = {"Ensemble": name}
        for k in STATE_KEYS:
            row[f"{k}_pct"] = round(probs[k] * 100.0, 2)
        pop_rows.append(row)
    df_pop = pd.DataFrame(pop_rows)
    df_pop.to_csv(args.results_dir / "glyt1_state_populations.csv", index=False)

    stat_rows = []
    for name, d1_arr, d6_arr, w_arr in [
        ("MD MSM", d1_md, d6_md, weights),
        ("Unweighted MD", d1_md, d6_md, None),
        *[(display_names[k], ensembles[k]["d1"], ensembles[k]["d6"], None) for k in display_names],
    ]:
        if w_arr is None:
            mean_d1, std_d1 = float(np.mean(d1_arr)), float(np.std(d1_arr))
            mean_d6, std_d6 = float(np.mean(d6_arr)), float(np.std(d6_arr))
        else:
            wn = w_arr / w_arr.sum()
            mean_d1 = float(np.sum(wn * d1_arr))
            std_d1 = float(np.sqrt(np.sum(wn * (d1_arr - mean_d1) ** 2)))
            mean_d6 = float(np.sum(wn * d6_arr))
            std_d6 = float(np.sqrt(np.sum(wn * (d6_arr - mean_d6) ** 2)))
        stat_rows.append({
            "Ensemble": name,
            "n_samples": len(d1_arr),
            "d1_mean_nm": round(mean_d1, 3),
            "d1_std_nm": round(std_d1, 3),
            "d1_min_nm": round(float(np.min(d1_arr)), 3),
            "d1_max_nm": round(float(np.max(d1_arr)), 3),
            "d6_mean_nm": round(mean_d6, 3),
            "d6_std_nm": round(std_d6, 3),
            "d6_min_nm": round(float(np.min(d6_arr)), 3),
            "d6_max_nm": round(float(np.max(d6_arr)), 3),
        })
    df_stats = pd.DataFrame(stat_rows)
    df_stats.to_csv(args.results_dir / "glyt1_ensemble_summary.csv", index=False)

    # 5. Compute MSM-reweighted 2D FES & render FES figures
    print("5. Computing MSM-reweighted 2D FES and generating FES overlay figures...")
    xc, yc, fes = compute_fes_2d(d1_md, d6_md, weights=weights, nbins=100)

    ensemble_order = [k for k in ("af2", "bioemu2", "gibbs300", "gibbs310") if k in ensembles]
    styles = {k: make_scatter_style(k, len(ensembles[k]["d1"])) for k in ensemble_order}

    # Combined FES overlay (legend cleanly above)
    combined_series = [
        (ensembles[k]["d1"], ensembles[k]["d6"], styles[k])
        for k in ensemble_order
    ]
    plot_combined_fes(
        xc, yc, fes,
        series=combined_series,
        out_path=args.fig_dir / "glyt1_gate_fes_combined.png",
    )

    # Panel comparison grid (1x3 or 2x2)
    panel_tags = [f"({chr(65 + i)})" for i in range(len(ensemble_order))]
    panel_specs = [
        {
            "x": ensembles[k]["d1"],
            "y": ensembles[k]["d6"],
            "style": {mk: mv for mk, mv in styles[k].items() if mk != "label"},
            "title": f"{tag}  {display_names[k]}",
        }
        for tag, k in zip(panel_tags, ensemble_order)
    ]
    plot_fes_panels(xc, yc, fes, panel_specs, args.fig_dir / "glyt1_gate_fes_panels.png")

    # Standalone single-ensemble FES plots (no header, no inset box)
    for k in ensemble_order:
        plot_single_fes(
            xc, yc, fes,
            ensembles[k]["d1"], ensembles[k]["d6"],
            styles[k],
            args.fig_dir / f"glyt1_gate_fes_{k}.png",
        )

    # 6. Conformational state pie charts (independent + legend + combined summary + SI unweighted MD)
    print("6. Generating 4-state conformational pie charts (independent + summary + SI unweighted MD)...")
    pie_specs: list[tuple[str, str, dict[str, float]]] = [
        ("pie_md_msm.png", "MD MSM", pop_md),
        ("pie_md_unweighted.png", "Unweighted MD", pop_unw),
    ]
    for k in ensemble_order:
        pie_specs.append((f"pie_{k}.png", display_names[k], pop_table[display_names[k]]))

    for fname, title, probs in pie_specs:
        plot_standalone_pie(
            probs=probs,
            title=title,
            state_keys=STATE_KEYS,
            state_labels=STATE_LABELS,
            state_colors=STATE_COLORS,
            text_colors=TEXT_COLORS,
            out_path=args.fig_dir / fname,
        )

    plot_standalone_legend(
        state_keys=STATE_KEYS,
        state_desc=STATE_DESC,
        state_colors=STATE_COLORS,
        title="GlyT1 Gating State Definitions (R71–D474 & Y62–W322 Cα–Cα Distances)",
        out_path=args.fig_dir / "pie_legend.png",
    )

    summary_pies = [("MD MSM", pop_md)] + [
        (display_names[k], pop_table[display_names[k]]) for k in ensemble_order
    ]
    plot_pie_summary(summary_pies, args.fig_dir / "pie_summary.png")

    # 7. Y62 flipping (chi1 vs chi2) MSM-reweighted FES & rotamer populations
    y62_pickles = [
        args.data_dir / "y62_chi_occluded.pkl",
        args.data_dir / "y62_chi_inward.pkl",
        args.data_dir / "y62_chi_outward.pkl",
    ]
    df_y62 = None
    if all(p.exists() for p in y62_pickles):
        print("7. Computing MSM-reweighted Y62 flipping (chi1 vs chi2) FES and rotamer summary...")
        y62_trajs = []
        for p in y62_pickles:
            with open(p, "rb") as f:
                y62_trajs.extend(pickle.load(f))
        y62_comb = np.concatenate([np.asarray(t, dtype=np.float64) for t in y62_trajs], axis=0)
        if len(y62_comb) != len(weights):
            raise ValueError(f"Y62 MD frame count ({len(y62_comb)}) != MSM weights ({len(weights)})")

        y62_c1_md, y62_c2_md = y62_comb[:, 0], y62_comb[:, 1]
        xc_y, yc_y, fes_y = compute_fes_2d(y62_c1_md, y62_c2_md, weights=weights, nbins=100)

        y62_combined_series = [
            (ensembles[k]["y62_chi1"], ensembles[k]["y62_chi2"], styles[k])
            for k in ensemble_order
        ]
        plot_combined_fes(
            xc_y, yc_y, fes_y,
            series=y62_combined_series,
            out_path=args.fig_dir / "glyt1_y62_fes_combined.png",
            xlabel=Y62_XLABEL,
            ylabel=Y62_YLABEL,
            xlim=Y62_LIM,
            ylim=Y62_LIM,
            vlines=(),
            hlines=(),
        )

        y62_panel_specs = [
            {
                "x": ensembles[k]["y62_chi1"],
                "y": ensembles[k]["y62_chi2"],
                "style": {mk: mv for mk, mv in styles[k].items() if mk != "label"},
                "title": f"{tag}  {display_names[k]}",
            }
            for tag, k in zip(panel_tags, ensemble_order)
        ]
        plot_fes_panels(
            xc_y, yc_y, fes_y,
            y62_panel_specs,
            args.fig_dir / "glyt1_y62_fes_panels.png",
            xlabel=Y62_XLABEL,
            ylabel=Y62_YLABEL,
            xlim=Y62_LIM,
            ylim=Y62_LIM,
            vlines=(),
            hlines=(),
        )

        for k in ensemble_order:
            plot_single_fes(
                xc_y, yc_y, fes_y,
                ensembles[k]["y62_chi1"], ensembles[k]["y62_chi2"],
                styles[k],
                args.fig_dir / f"glyt1_y62_fes_{k}.png",
                xlabel=Y62_XLABEL,
                ylabel=Y62_YLABEL,
                xlim=Y62_LIM,
                ylim=Y62_LIM,
                vlines=(),
                hlines=(),
            )

        y62_rows = []
        y62_pop_map: dict[str, dict[str, float]] = {}
        for name, c1_arr, w_arr in [
            ("MD MSM", y62_c1_md, weights),
            ("Unweighted MD", y62_c1_md, None),
            *[(display_names[k], ensembles[k]["y62_chi1"], None) for k in ensemble_order],
        ]:
            rp = compute_y62_rotamer_populations(c1_arr, weights=w_arr)
            y62_pop_map[name] = rp
            y62_rows.append({
                "Ensemble": name,
                "n_samples": len(c1_arr),
                "trans_pct": round(rp["trans"] * 100.0, 2),
                "gauche_minus_pct": round(rp["gauche-"] * 100.0, 2),
                "gauche_plus_pct": round(rp["gauche+"] * 100.0, 2),
            })
        df_y62 = pd.DataFrame(y62_rows)
        df_y62.to_csv(args.results_dir / "glyt1_y62_rotamer_populations.csv", index=False)

        # Y62 rotamer pie charts (independent + legend + combined summary + SI unweighted MD)
        y62_pie_specs: list[tuple[str, str, dict[str, float]]] = [
            ("pie_y62_md_msm.png", "MD MSM", y62_pop_map["MD MSM"]),
            ("pie_y62_md_unweighted.png", "Unweighted MD", y62_pop_map["Unweighted MD"]),
        ]
        for k in ensemble_order:
            y62_pie_specs.append((f"pie_y62_{k}.png", display_names[k], y62_pop_map[display_names[k]]))

        for fname, title, probs in y62_pie_specs:
            plot_standalone_pie(
                probs=probs,
                title=title,
                state_keys=Y62_STATE_KEYS,
                state_labels=Y62_STATE_LABELS,
                state_colors=Y62_STATE_COLORS,
                text_colors=Y62_TEXT_COLORS,
                out_path=args.fig_dir / fname,
            )

        plot_standalone_legend(
            state_keys=Y62_STATE_KEYS,
            state_desc=Y62_STATE_DESC,
            state_colors=Y62_STATE_COLORS,
            title=r"GlyT1 Y62 Side-Chain Rotamer Definitions ($\chi_1$ Dihedral Angle)",
            out_path=args.fig_dir / "pie_y62_legend.png",
        )

        y62_summary_pies = [("MD MSM", y62_pop_map["MD MSM"])] + [
            (display_names[k], y62_pop_map[display_names[k]]) for k in ensemble_order
        ]
        if len(y62_summary_pies) == 5:
            plot_multipanel_pie(
                ensembles=y62_summary_pies,
                state_keys=Y62_STATE_KEYS,
                state_labels=Y62_STATE_LABELS,
                state_desc_compact=Y62_STATE_DESC_COMPACT,
                state_colors=Y62_STATE_COLORS,
                text_colors=Y62_TEXT_COLORS,
                suptitle=r"Human GlyT1 — Y62 Side-Chain Flipping Populations ($\chi_1$ Rotamers)",
                legend_title=r"Y62 $\chi_1$ Rotamer States",
                legend_note="MD MSM weighted by reversible distance-MSM\nstationary distribution (k = 200, lag = 25 ns).",
                out_path=args.fig_dir / "pie_y62_summary.png",
            )

    # Optional mirror to working folder
    if args.mirror_fig_dir is not None:
        args.mirror_fig_dir.mkdir(parents=True, exist_ok=True)
        for p in args.fig_dir.glob("*.png"):
            shutil.copy2(p, args.mirror_fig_dir / p.name)
        print(f"   Mirrored {len(list(args.fig_dir.glob('*.png')))} PNGs to {args.mirror_fig_dir}")

    print("\n=== GlyT1 Distance-MSM State Populations (%) ===")
    print(df_pop.to_string(index=False))
    if df_y62 is not None:
        print("\n=== GlyT1 Y62 chi1 Rotamer Populations (%) ===")
        print(df_y62.to_string(index=False))
    print("\n=== GlyT1 Lag-Time Convergence (k=200) ===")
    print(df_lag.to_string(index=False))
    print("\n=== GlyT1 Ensemble Gate Statistics ===")
    print(df_stats.to_string(index=False))
    print(f"\nDone! Figures -> {args.fig_dir}\nResults -> {args.results_dir}")


if __name__ == "__main__":
    main()
