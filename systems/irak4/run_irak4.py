#!/usr/bin/env python3
"""Reproducible Human IRAK4 Kinase analysis pipeline (msmneo / MSMBuilder Neo + deeptime + MDTraj).

Compares AI-augmented MD-MSM free energy landscapes (80 adaptive MD trajectories = 800,080 frames,
or 110 trajectories if PCCA1/PCCA2/PCCA4 subfolders are present; reversible ML-MSM at k = 100,
lag = 1000 frames = 10 ns on DFG-Phe330 sin/cos(chi1, chi2)) against AF2 subsampling (n = 80),
BioEmu-2 (n = 200), Gibbs 300 K (n = 100), and Gibbs 310 K (n = 100) along:
  1. DFG-Phe330 chi1 vs. chi2 (radians)
  2. DFG-Phe330 chi1 vs. Lys213 (NZ) -- Glu233 (CD) salt-bridge distance (nm)
  3. Combined 6-state DI x LG macrostate populations & 3-state DI populations

Residue numbering offset (+163 vs. local 1-based; verified on 296-residue PDB & mmCIFs):
  - Lys213 -> LYS 50  (0-based MDTraj resid 49)
  - Glu233 -> GLU 70  (0-based MDTraj resid 69)
  - Phe330 -> PHE 167 (0-based MDTraj resid 166)

Usage (in msmneo environment):
    python systems/irak4/run_irak4.py
    python systems/irak4/run_irak4.py --use-cached-features
"""

from __future__ import annotations

import argparse
import pickle
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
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
    plot_multipanel_pie,
    plot_standalone_legend,
    plot_standalone_pie,
)
from msmneo_bench.plotting import configure_mpl  # noqa: E402

# -----------------------------------------------------------------------------
# IRAK4 Residue Mapping (canonical = local 1-based + 163; 0-based = canonical - 164)
#   Lys213 -> LYS 50  (resid 49)
#   Glu233 -> GLU 70  (resid 69)
#   Phe330 -> PHE 167 (resid 166)
# -----------------------------------------------------------------------------
RESID_LYS213 = 49
RESID_GLU233 = 69
RESID_PHE330 = 166
SALT_BRIDGE_CUTOFF_NM = 0.45

ENSEMBLE_CIFS = {
    "bioemu2":  "irak4-bioemu2-n200.cif",
    "gibbs300": "irak4-gibbs-n100-t300.cif",
    "gibbs310": "irak4-gibbs-n100-t310.cif",
}

# 6-state DI x LG definitions
DI_LG_KEYS = [
    "DI_N_LG_L",
    "DI_N_LG_U",
    "DI_F1_LG_L",
    "DI_F1_LG_U",
    "DI_F2_LG_L",
    "DI_F2_LG_U",
]

DI_LG_LABELS = {
    "DI_N_LG_L":  r"$\mathrm{DI}_{N}\mathrm{LG}_{L}$",
    "DI_N_LG_U":  r"$\mathrm{DI}_{N}\mathrm{LG}_{U}$",
    "DI_F1_LG_L": r"$\mathrm{DI}_{F1}\mathrm{LG}_{L}$",
    "DI_F1_LG_U": r"$\mathrm{DI}_{F1}\mathrm{LG}_{U}$",
    "DI_F2_LG_L": r"$\mathrm{DI}_{F2}\mathrm{LG}_{L}$",
    "DI_F2_LG_U": r"$\mathrm{DI}_{F2}\mathrm{LG}_{U}$",
}

DI_LG_DESC_FULL = {
    "DI_N_LG_L":  r"$\mathrm{DI}_{N}\mathrm{LG}_{L}$:  Active Phe330 ($-2 < \chi_1 < 0$ rad),  Lys213–Glu233 formed ($d < 0.45$ nm)",
    "DI_N_LG_U":  r"$\mathrm{DI}_{N}\mathrm{LG}_{U}$:  Active Phe330 ($-2 < \chi_1 < 0$ rad),  Lys213–Glu233 broken ($d \geq 0.45$ nm)",
    "DI_F1_LG_L": r"$\mathrm{DI}_{F1}\mathrm{LG}_{L}$:  Flip-1 Phe330 ($0 \leq \chi_1 < 2$ rad),  Lys213–Glu233 formed ($d < 0.45$ nm)",
    "DI_F1_LG_U": r"$\mathrm{DI}_{F1}\mathrm{LG}_{U}$:  Flip-1 Phe330 ($0 \leq \chi_1 < 2$ rad),  Lys213–Glu233 broken ($d \geq 0.45$ nm)",
    "DI_F2_LG_L": r"$\mathrm{DI}_{F2}\mathrm{LG}_{L}$:  Flip-2 Phe330 ($|\chi_1| \geq 2$ rad),  Lys213–Glu233 formed ($d < 0.45$ nm)",
    "DI_F2_LG_U": r"$\mathrm{DI}_{F2}\mathrm{LG}_{U}$:  Flip-2 Phe330 ($|\chi_1| \geq 2$ rad),  Lys213–Glu233 broken ($d \geq 0.45$ nm)",
}

DI_LG_DESC_COMPACT = {
    "DI_N_LG_L":  r"$\mathrm{DI}_{N}\mathrm{LG}_{L}$: Active ($-2 < \chi_1 < 0$), Formed ($d < 0.45$ nm)",
    "DI_N_LG_U":  r"$\mathrm{DI}_{N}\mathrm{LG}_{U}$: Active ($-2 < \chi_1 < 0$), Broken ($d \geq 0.45$ nm)",
    "DI_F1_LG_L": r"$\mathrm{DI}_{F1}\mathrm{LG}_{L}$: Flip-1 ($0 \leq \chi_1 < 2$), Formed ($d < 0.45$ nm)",
    "DI_F1_LG_U": r"$\mathrm{DI}_{F1}\mathrm{LG}_{U}$: Flip-1 ($0 \leq \chi_1 < 2$), Broken ($d \geq 0.45$ nm)",
    "DI_F2_LG_L": r"$\mathrm{DI}_{F2}\mathrm{LG}_{L}$: Flip-2 ($|\chi_1| \geq 2$), Formed ($d < 0.45$ nm)",
    "DI_F2_LG_U": r"$\mathrm{DI}_{F2}\mathrm{LG}_{U}$: Flip-2 ($|\chi_1| \geq 2$), Broken ($d \geq 0.45$ nm)",
}

DI_LG_COLORS = {
    "DI_N_LG_L":  "#0173B2",
    "DI_N_LG_U":  "#DE8F05",
    "DI_F1_LG_L": "#029E73",
    "DI_F1_LG_U": "#D55E00",
    "DI_F2_LG_L": "#CC78BC",
    "DI_F2_LG_U": "#56B4E9",
}

DI_LG_TEXT_COLORS = {
    "DI_N_LG_L":  "white",
    "DI_N_LG_U":  "#111111",
    "DI_F1_LG_L": "white",
    "DI_F1_LG_U": "white",
    "DI_F2_LG_L": "#111111",
    "DI_F2_LG_U": "#111111",
}

# 3-state DI definitions
DI_KEYS = ["DI_N", "DI_F1", "DI_F2"]

DI_LABELS = {
    "DI_N":  r"$\mathrm{DI}_{N}$",
    "DI_F1": r"$\mathrm{DI}_{F1}$",
    "DI_F2": r"$\mathrm{DI}_{F2}$",
}

DI_DESC_FULL = {
    "DI_N":  r"$\mathrm{DI}_{N}$: Active Phe330 ($-2 < \chi_1 < 0$ rad)",
    "DI_F1": r"$\mathrm{DI}_{F1}$: Flip-1 Phe330 ($0 \leq \chi_1 < 2$ rad)",
    "DI_F2": r"$\mathrm{DI}_{F2}$: Flip-2 Phe330 ($\chi_1 \leq -2$ or $\chi_1 \geq 2$ rad)",
}

DI_DESC_COMPACT = {
    "DI_N":  r"$\mathrm{DI}_{N}$ ($-2 < \chi_1 < 0$ rad)",
    "DI_F1": r"$\mathrm{DI}_{F1}$ ($0 \leq \chi_1 < 2$ rad)",
    "DI_F2": r"$\mathrm{DI}_{F2}$ ($|\chi_1| \geq 2$ rad)",
}

DI_COLORS = {
    "DI_N":  "#0173B2",
    "DI_F1": "#DE8F05",
    "DI_F2": "#029E73",
}

DI_TEXT_COLORS = {
    "DI_N":  "white",
    "DI_F1": "#111111",
    "DI_F2": "white",
}


def make_scatter_style(key: str, n: int) -> dict:
    """Consistent scatter styling across IRAK4 FES overlays."""
    base = {
        "af2":      dict(color="#1A1A1A", marker="o", s=46, edgecolor="white", linewidth=0.65, alpha=0.88, zorder=7),
        "bioemu2":  dict(color="#E6194B", marker="D", s=40, edgecolor="black", linewidth=0.50, alpha=0.82, zorder=6),
        "gibbs300": dict(color="#FF8C00", marker="s", s=40, edgecolor="black", linewidth=0.50, alpha=0.82, zorder=5),
        "gibbs310": dict(color="#00CED1", marker="v", s=46, edgecolor="black", linewidth=0.50, alpha=0.82, zorder=5),
    }[key]
    names = {
        "af2":      f"AF2 subsampling (n={n})",
        "bioemu2":  f"BioEmu-2 (n={n})",
        "gibbs300": f"Gibbs 300 K (n={n})",
        "gibbs310": f"Gibbs 310 K (n={n})",
    }
    return {**base, "label": names[key]}


def extract_irak4_cif_features(cif_path: Path) -> dict[str, np.ndarray]:
    """Extract Phe330 (chi1, chi2) and Lys213(NZ)--Glu233(CD) distance from an IRAK4 mmCIF."""
    traj = md.load(str(cif_path))
    top = traj.topology

    expected = {RESID_LYS213: "LYS", RESID_GLU233: "GLU", RESID_PHE330: "PHE"}
    for r0, rname in expected.items():
        actual = top.residue(r0).name
        if actual != rname:
            raise ValueError(f"Expected {rname} at resid {r0} in {cif_path.name}, found {actual}")

    phe_atoms = {
        nm: int(top.select(f"resid {RESID_PHE330} and name {nm}")[0])
        for nm in ("N", "CA", "CB", "CG", "CD1")
    }
    chi_quads = np.array([
        [phe_atoms["N"], phe_atoms["CA"], phe_atoms["CB"], phe_atoms["CG"]],
        [phe_atoms["CA"], phe_atoms["CB"], phe_atoms["CG"], phe_atoms["CD1"]],
    ])
    chis = md.compute_dihedrals(traj, chi_quads, periodic=False)

    nz = int(top.select(f"resid {RESID_LYS213} and name NZ")[0])
    cd = int(top.select(f"resid {RESID_GLU233} and name CD")[0])
    dist = md.compute_distances(traj, np.array([[nz, cd]]), periodic=False)[:, 0]

    return {
        "chi1": chis[:, 0].astype(np.float64),
        "chi2": chis[:, 1].astype(np.float64),
        "lys_glu": dist.astype(np.float64),
    }


def _save_ensemble_table(data_dir: Path, key: str, feats: dict[str, np.ndarray]) -> None:
    df = pd.DataFrame({
        "frame": np.arange(len(feats["chi1"])),
        "phe330_chi1_rad": feats["chi1"],
        "phe330_chi2_rad": feats["chi2"],
        "lys213_glu233_nm": feats["lys_glu"],
    })
    df.to_csv(data_dir / f"featurized_{key}.csv", index=False)
    with open(data_dir / f"featurized_{key}.pkl", "wb") as f:
        pickle.dump(feats, f)


def featurize_and_save_ensembles(data_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    """Load AF2 subsampling pickles and featurize BioEmu-2 + Gibbs 300 K / 310 K mmCIFs."""
    ensembles: dict[str, dict[str, np.ndarray]] = {}

    with open(data_dir / "af2_raw_features_phe.pkl", "rb") as f:
        af_raw = np.concatenate(pickle.load(f), axis=0)
    with open(data_dir / "af2_distance_lys.pkl", "rb") as f:
        af_dist = np.concatenate(pickle.load(f), axis=0)[:, 0]
    ensembles["af2"] = {
        "chi1": af_raw[:, 0].astype(np.float64),
        "chi2": af_raw[:, 1].astype(np.float64),
        "lys_glu": af_dist.astype(np.float64),
    }
    _save_ensemble_table(data_dir, "af2", ensembles["af2"])

    for key, fname in ENSEMBLE_CIFS.items():
        print(f"   Featurizing {key}: {fname} ...")
        feats = extract_irak4_cif_features(data_dir / fname)
        ensembles[key] = feats
        _save_ensemble_table(data_dir, key, feats)

    return ensembles


def compute_di_lg_populations(
    chi1: np.ndarray,
    lys_glu: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute normalized 6-state DI x LG and 3-state DI populations."""
    if weights is None:
        w = np.ones(len(chi1), dtype=np.float64) / len(chi1)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum()

    di_n = (chi1 > -2.0) & (chi1 < 0.0)
    di_f1 = (chi1 >= 0.0) & (chi1 < 2.0)
    di_f2 = (chi1 <= -2.0) | (chi1 >= 2.0)
    lg_l = lys_glu < SALT_BRIDGE_CUTOFF_NM
    lg_u = lys_glu >= SALT_BRIDGE_CUTOFF_NM

    di_lg_raw = {
        "DI_N_LG_L":  float(w[di_n & lg_l].sum()),
        "DI_N_LG_U":  float(w[di_n & lg_u].sum()),
        "DI_F1_LG_L": float(w[di_f1 & lg_l].sum()),
        "DI_F1_LG_U": float(w[di_f1 & lg_u].sum()),
        "DI_F2_LG_L": float(w[di_f2 & lg_l].sum()),
        "DI_F2_LG_U": float(w[di_f2 & lg_u].sum()),
    }
    s1 = sum(di_lg_raw.values())
    di_lg = {k: v / s1 for k, v in di_lg_raw.items()}

    di_raw = {
        "DI_N":  float(w[di_n].sum()),
        "DI_F1": float(w[di_f1].sum()),
        "DI_F2": float(w[di_f2].sum()),
    }
    s2 = sum(di_raw.values())
    di = {k: v / s2 for k, v in di_raw.items()}
    return di_lg, di


def plot_single_fes(
    xc: np.ndarray,
    yc: np.ndarray,
    fes: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    style: dict,
    xlabel: str,
    ylabel: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    out_path: Path,
    *,
    equal_aspect: bool = False,
    vlines: tuple[float, ...] = (),
    hlines: tuple[float, ...] = (),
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
    if equal_aspect:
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


def plot_combined_fes(
    xc: np.ndarray,
    yc: np.ndarray,
    fes: np.ndarray,
    series: list[tuple[np.ndarray, np.ndarray, dict]],
    xlabel: str,
    ylabel: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    out_path: Path,
    *,
    equal_aspect: bool = False,
    vlines: tuple[float, ...] = (),
    hlines: tuple[float, ...] = (),
    dpi: int = 400,
) -> Path:
    """Clean combined 4-ensemble FES overlay with balanced 2x2 legend above."""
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
    if equal_aspect:
        ax.set_aspect("equal")
    ax.tick_params(axis="both", labelsize=19)

    cbar = fig.colorbar(cf, ax=ax, pad=0.03, fraction=0.046)
    cbar.set_label("free energy / kT", fontsize=19, labelpad=10)
    cbar.locator = MultipleLocator(2)
    cbar.update_ticks()
    cbar.ax.tick_params(labelsize=15)

    leg = ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=2,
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


def plot_2x2_fes_panels(
    xc: np.ndarray,
    yc: np.ndarray,
    fes: np.ndarray,
    panel_specs: list[dict],
    xlabel: str,
    ylabel: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    out_path: Path,
    *,
    equal_aspect: bool = False,
    vlines: tuple[float, ...] = (),
    hlines: tuple[float, ...] = (),
    dpi: int = 400,
) -> Path:
    """Clean 2x2 FES comparison grid for AF2, BioEmu-2, Gibbs 300 K, Gibbs 310 K."""
    configure_mpl(dpi=dpi)
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 12.2), sharex=True, sharey=True)
    cf_ref = None

    for idx, (ax, spec) in enumerate(zip(axes.flat, panel_specs)):
        cf_ref = plot_fes_background(ax, xc, yc, fes, alpha=0.50)
        for xv in vlines:
            ax.axvline(xv, color="black", linestyle="--", linewidth=1.8, zorder=3)
        for yv in hlines:
            ax.axhline(yv, color="black", linestyle="--", linewidth=1.8, zorder=3)
        ax.scatter(spec["x"], spec["y"], **spec["style"])
        ax.set_title(spec["title"], fontsize=17.0, fontweight="bold", pad=10)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        if equal_aspect:
            ax.set_aspect("equal")
        ax.tick_params(axis="both", labelsize=14.5)
        if idx >= 2:
            ax.set_xlabel(xlabel, fontsize=18.0)
        if idx % 2 == 0:
            ax.set_ylabel(ylabel, fontsize=18.0)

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


def load_md_pickles(data_dir: Path) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Load Round 1 (80 trajs) and any optional PCCA1/PCCA2/PCCA4 adaptive pickles."""
    feat_list = []
    raw_list = []
    dist_list = []

    sources = [data_dir] + [
        data_dir / sub for sub in ("PCCA1", "PCCA2", "PCCA4")
        if (data_dir / sub / "features_phe.pkl").exists()
    ]
    for src in sources:
        with open(src / "features_phe.pkl", "rb") as f:
            feat_list.extend(pickle.load(f))
        with open(src / "raw_features_phe.pkl", "rb") as f:
            raw_list.extend(pickle.load(f))
        with open(src / "distance-lys.pkl", "rb") as f:
            dist_list.extend(pickle.load(f))

    feat_trajs = [np.asarray(x, dtype=np.float64) for x in feat_list]
    raw_cat = np.concatenate([np.asarray(x, dtype=np.float64) for x in raw_list], axis=0)
    dist_cat = np.concatenate([np.asarray(x, dtype=np.float64) for x in dist_list], axis=0)[:, 0]
    return feat_trajs, raw_cat, dist_cat


def main() -> None:
    parser = argparse.ArgumentParser(description="Human IRAK4 generative AI vs. MD-MSM benchmark")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--fig-dir", type=Path, default=Path(__file__).resolve().parent / "figures")
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--mirror-fig-dir", type=Path, default=None)
    parser.add_argument("--featurize-only", action="store_true")
    parser.add_argument("--use-cached-features", action="store_true")
    parser.add_argument("--n-clusters", type=int, default=100)
    parser.add_argument("--lagtime", type=int, default=1000)
    parser.add_argument("--max-iter", type=int, default=75)
    args = parser.parse_args()

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    if args.use_cached_features:
        print("1. Loading cached IRAK4 featurized ensembles from data/featurized_*.pkl...")
        ensembles = {}
        for key in ("af2", "bioemu2", "gibbs300", "gibbs310"):
            with open(args.data_dir / f"featurized_{key}.pkl", "rb") as f:
                ensembles[key] = pickle.load(f)
    else:
        print("1. Featurizing IRAK4 ensembles (AF2 subsampling, BioEmu-2, Gibbs 300 K, Gibbs 310 K)...")
        ensembles = featurize_and_save_ensembles(args.data_dir)
    if args.featurize_only:
        print("Featurization complete (--featurize-only).")
        return

    print(
        f"2. Loading IRAK4 MD pickles and fitting reversible MSM "
        f"(k={args.n_clusters}, lag={args.lagtime} frames = {args.lagtime * 0.01:.1f} ns)..."
    )
    feat_trajs, raw_cat, dist_cat = load_md_pickles(args.data_dir)
    print(f"   Trajectories: {len(feat_trajs)} ({len(raw_cat):,} frames)")

    msm_res = build_reversible_msm(
        feat_trajs,
        n_clusters=args.n_clusters,
        lagtime=args.lagtime,
        max_iter=args.max_iter,
        fixed_seed=1,
        n_jobs=4,
    )
    print(f"   Active states: {msm_res.n_active_states}/{msm_res.n_clusters}, total frames: {len(msm_res.weights):,}")

    chi1_md = raw_cat[:, 0]
    chi2_md = raw_cat[:, 1]
    lys_md = dist_cat
    weights = msm_res.weights

    # 3. Lag-time convergence diagnostics
    print("3. Computing IRAK4 MSM lag-time convergence (0.1 to 10 ns)...")
    from deeptime.markov.msm import MaximumLikelihoodMSM  # noqa: E402

    lag_rows = []
    for lag in (10, 100, 500, 1000):
        m_lag = MaximumLikelihoodMSM(reversible=True, lagtime=lag).fit(msm_res.dtrajs).fetch_model()
        w_lag = np.concatenate(m_lag.compute_trajectory_weights(msm_res.dtrajs))
        w_lag = w_lag / w_lag.sum()
        p_dilg, p_di = compute_di_lg_populations(chi1_md, lys_md, weights=w_lag)
        lag_rows.append({
            "lag_frames": lag,
            "lag_ns": lag * 0.01,
            "active_states": m_lag.n_states,
            **{f"{k}_pct": round(p_dilg[k] * 100.0, 2) for k in DI_LG_KEYS},
            **{f"{k}_pct": round(p_di[k] * 100.0, 2) for k in DI_KEYS},
            "LG_L_pct": round((p_dilg["DI_N_LG_L"] + p_dilg["DI_F1_LG_L"] + p_dilg["DI_F2_LG_L"]) * 100.0, 2),
        })
    df_lag = pd.DataFrame(lag_rows)
    df_lag.to_csv(args.results_dir / "irak4_msm_lag_convergence.csv", index=False)

    # 4. Quantitative population tables
    print("4. Computing 6-state DI x LG and 3-state DI populations...")
    ensemble_order = ["af2", "bioemu2", "gibbs300", "gibbs310"]
    display_names = {
        "af2":      f"AF2 subsampling (n = {len(ensembles['af2']['chi1'])})",
        "bioemu2":  f"BioEmu-2 (n = {len(ensembles['bioemu2']['chi1'])})",
        "gibbs300": f"Gibbs 300 K (n = {len(ensembles['gibbs300']['chi1'])})",
        "gibbs310": f"Gibbs 310 K (n = {len(ensembles['gibbs310']['chi1'])})",
    }

    pop_di_lg: dict[str, dict[str, float]] = {}
    pop_di: dict[str, dict[str, float]] = {}
    pop_rows = []
    for name, c1, lg, w in [
        ("MD MSM", chi1_md, lys_md, weights),
        ("Unweighted MD", chi1_md, lys_md, None),
        *[(display_names[k], ensembles[k]["chi1"], ensembles[k]["lys_glu"], None) for k in ensemble_order],
    ]:
        p_dilg, p_di = compute_di_lg_populations(c1, lg, weights=w)
        pop_di_lg[name] = p_dilg
        pop_di[name] = p_di
        pop_rows.append({
            "Ensemble": name,
            "n_samples": len(c1),
            **{f"{k}_pct": round(p_dilg[k] * 100.0, 2) for k in DI_LG_KEYS},
            **{f"{k}_pct": round(p_di[k] * 100.0, 2) for k in DI_KEYS},
            "LG_L_pct": round((p_dilg["DI_N_LG_L"] + p_dilg["DI_F1_LG_L"] + p_dilg["DI_F2_LG_L"]) * 100.0, 2),
            "lys_glu_min_nm": round(float(np.min(lg)), 3),
            "lys_glu_max_nm": round(float(np.max(lg)), 3),
        })
    df_pop = pd.DataFrame(pop_rows)
    df_pop.to_csv(args.results_dir / "irak4_state_populations.csv", index=False)

    # 5. FES 1: Phe330 chi1 vs chi2
    print("5. Computing MSM-reweighted Phe330 (chi1, chi2) & Lys213-Glu233 FES figures...")
    styles = {k: make_scatter_style(k, len(ensembles[k]["chi1"])) for k in ensemble_order}
    panel_tags = ["(A)", "(B)", "(C)", "(D)"]

    xc1, yc1, fes1 = compute_fes_2d(chi1_md, chi2_md, weights=weights, nbins=100)
    phe_xlim = (-np.pi, np.pi)
    phe_ylim = (-np.pi, np.pi)
    phe_xlabel = r"Phe330 $\chi_1$ (radian)"
    phe_ylabel = r"Phe330 $\chi_2$ (radian)"

    plot_combined_fes(
        xc1, yc1, fes1,
        series=[(ensembles[k]["chi1"], ensembles[k]["chi2"], styles[k]) for k in ensemble_order],
        xlabel=phe_xlabel, ylabel=phe_ylabel, xlim=phe_xlim, ylim=phe_ylim,
        out_path=args.fig_dir / "irak4_phe330_fes_combined.png",
        equal_aspect=True, vlines=(0.0,),
    )
    plot_2x2_fes_panels(
        xc1, yc1, fes1,
        panel_specs=[
            {
                "x": ensembles[k]["chi1"],
                "y": ensembles[k]["chi2"],
                "style": {mk: mv for mk, mv in styles[k].items() if mk != "label"},
                "title": f"{tag}  {display_names[k]}",
            }
            for tag, k in zip(panel_tags, ensemble_order)
        ],
        xlabel=phe_xlabel, ylabel=phe_ylabel, xlim=phe_xlim, ylim=phe_ylim,
        out_path=args.fig_dir / "irak4_phe330_fes_panels.png",
        equal_aspect=True, vlines=(0.0,),
    )
    for k in ensemble_order:
        plot_single_fes(
            xc1, yc1, fes1,
            ensembles[k]["chi1"], ensembles[k]["chi2"], styles[k],
            phe_xlabel, phe_ylabel, phe_xlim, phe_ylim,
            args.fig_dir / f"irak4_phe330_fes_{k}.png",
            equal_aspect=True, vlines=(0.0,),
        )

    # FES 2: Phe330 chi1 vs Lys213--Glu233 (NZ--CD)
    xc2, yc2, fes2 = compute_fes_2d(chi1_md, lys_md, weights=weights, nbins=100)
    sb_xlim = (-np.pi, np.pi)
    sb_ylim = (0.25, 2.00)
    sb_ylabel = "Lys213–Glu233 (nm)"

    plot_combined_fes(
        xc2, yc2, fes2,
        series=[(ensembles[k]["chi1"], ensembles[k]["lys_glu"], styles[k]) for k in ensemble_order],
        xlabel=phe_xlabel, ylabel=sb_ylabel, xlim=sb_xlim, ylim=sb_ylim,
        out_path=args.fig_dir / "irak4_saltbridge_fes_combined.png",
        equal_aspect=False, vlines=(0.0,), hlines=(SALT_BRIDGE_CUTOFF_NM,),
    )
    plot_2x2_fes_panels(
        xc2, yc2, fes2,
        panel_specs=[
            {
                "x": ensembles[k]["chi1"],
                "y": ensembles[k]["lys_glu"],
                "style": {mk: mv for mk, mv in styles[k].items() if mk != "label"},
                "title": f"{tag}  {display_names[k]}",
            }
            for tag, k in zip(panel_tags, ensemble_order)
        ],
        xlabel=phe_xlabel, ylabel=sb_ylabel, xlim=sb_xlim, ylim=sb_ylim,
        out_path=args.fig_dir / "irak4_saltbridge_fes_panels.png",
        equal_aspect=False, vlines=(0.0,), hlines=(SALT_BRIDGE_CUTOFF_NM,),
    )
    for k in ensemble_order:
        plot_single_fes(
            xc2, yc2, fes2,
            ensembles[k]["chi1"], ensembles[k]["lys_glu"], styles[k],
            phe_xlabel, sb_ylabel, sb_xlim, sb_ylim,
            args.fig_dir / f"irak4_saltbridge_fes_{k}.png",
            equal_aspect=False, vlines=(0.0,), hlines=(SALT_BRIDGE_CUTOFF_NM,),
        )

    # 6. Pie charts: 6-state DI x LG and 3-state DI (independent + summary + SI unweighted MD)
    print("6. Generating DI x LG (6-state) and DI (3-state) pie charts...")
    pie_order = [
        ("md_msm", "MD MSM"),
        ("md_unweighted", "Unweighted MD"),
        *[(k, display_names[k]) for k in ensemble_order],
    ]
    for slug, title in pie_order:
        plot_standalone_pie(
            title=title,
            probs=pop_di_lg[title],
            state_keys=DI_LG_KEYS,
            state_labels=DI_LG_LABELS,
            state_colors=DI_LG_COLORS,
            text_colors=DI_LG_TEXT_COLORS,
            out_path=args.fig_dir / f"pie_di_lg_{slug}.png",
        )
        plot_standalone_pie(
            title=title,
            probs=pop_di[title],
            state_keys=DI_KEYS,
            state_labels=DI_LABELS,
            state_colors=DI_COLORS,
            text_colors=DI_TEXT_COLORS,
            out_path=args.fig_dir / f"pie_di_{slug}.png",
        )

    plot_standalone_legend(
        state_keys=DI_LG_KEYS,
        state_desc=DI_LG_DESC_FULL,
        state_colors=DI_LG_COLORS,
        title=r"IRAK4 Coupled Macrostate Definitions (Phe330 $\chi_1$ & Lys213–Glu233 Salt Bridge)",
        out_path=args.fig_dir / "pie_di_lg_legend.png",
    )
    plot_standalone_legend(
        state_keys=DI_KEYS,
        state_desc=DI_DESC_FULL,
        state_colors=DI_COLORS,
        title=r"IRAK4 DFG-Phe330 Macrostate Definitions ($\chi_1$ Dihedral Angle)",
        out_path=args.fig_dir / "pie_di_legend.png",
    )

    summary_names = ["MD MSM"] + [display_names[k] for k in ensemble_order]
    plot_multipanel_pie(
        ensembles=[(t, pop_di_lg[t]) for t in summary_names],
        state_keys=DI_LG_KEYS,
        state_labels=DI_LG_LABELS,
        state_desc_compact=DI_LG_DESC_COMPACT,
        state_colors=DI_LG_COLORS,
        text_colors=DI_LG_TEXT_COLORS,
        suptitle=r"Human IRAK4 — Coupled DFG-Phe330 & Salt-Bridge Populations ($\mathrm{DI}\times\mathrm{LG}$)",
        legend_title=r"$\mathrm{DI}\times\mathrm{LG}$ State Definitions",
        legend_note=f"MD MSM weighted by reversible MSM stationary\ndistribution (k = {args.n_clusters}, lag = {args.lagtime * 0.01:.0f} ns).",
        out_path=args.fig_dir / "pie_di_lg_summary.png",
    )
    plot_multipanel_pie(
        ensembles=[(t, pop_di[t]) for t in summary_names],
        state_keys=DI_KEYS,
        state_labels=DI_LABELS,
        state_desc_compact=DI_DESC_COMPACT,
        state_colors=DI_COLORS,
        text_colors=DI_TEXT_COLORS,
        suptitle=r"Human IRAK4 — DFG-Phe330 Rotamer Populations ($\mathrm{DI}_N, \mathrm{DI}_{F1}, \mathrm{DI}_{F2}$)",
        legend_title=r"Phe330 $\chi_1$ Macrostates",
        legend_note=f"MD MSM weighted by reversible MSM stationary\ndistribution (k = {args.n_clusters}, lag = {args.lagtime * 0.01:.0f} ns).",
        out_path=args.fig_dir / "pie_di_summary.png",
    )

    if args.mirror_fig_dir is not None:
        args.mirror_fig_dir.mkdir(parents=True, exist_ok=True)
        for p in args.fig_dir.glob("*.png"):
            shutil.copy2(p, args.mirror_fig_dir / p.name)
        print(f"   Mirrored {len(list(args.fig_dir.glob('*.png')))} PNGs to {args.mirror_fig_dir}")

    print("\n=== IRAK4 State Populations (%) ===")
    print(df_pop.to_string(index=False))
    print("\n=== IRAK4 Lag-Time Convergence (k=100) ===")
    print(df_lag.to_string(index=False))
    print(f"\nDone! Figures -> {args.fig_dir}\nResults -> {args.results_dir}")


if __name__ == "__main__":
    main()
