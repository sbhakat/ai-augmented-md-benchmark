#!/usr/bin/env python3
"""Reproducible BRAF Apo (WT) and BRAF V600E analysis pipeline (msmneo / MSMBuilder Neo + deeptime + MDTraj).

Compares AI-augmented MD-MSM (80 trajectories x 10,001 frames = 800,080 frames;
Phe595 sin/cos chi1, chi2; k=100, lag=1000 frames = 10 ns) against AF2 subsampling (n=80),
BioEmu-2 (n=200), and Gibbs (300 K & 310 K, n=100 each) for BOTH BRAF WT (Apo) and the
oncogenic BRAF V600E mutant across three conformational landscapes:
  1. DFG-Phe595 side-chain flipping: Phe595 chi1 vs. Phe595 chi2 (radian)
  2. Salt-bridge coupling: Phe595 chi1 vs. Lys483 (NZ) -- Glu501 (CD) (nm, cutoff 0.45 nm)
  3. Activation-loop coupling: Phe595 chi1 vs. Asp594 (CA) -- Ser602 (CA) (nm, cutoff 1.65 nm)

Residue numbering (offset +442 from local 1-based to canonical BRAF):
  - Lys483 -> LYS 41  (0-based resid 40)
  - Glu501 -> GLU 59  (0-based resid 58)
  - Asp594 -> ASP 152 (0-based resid 151)
  - Phe595 -> PHE 153 (0-based resid 152)
  - Val600/Glu600 -> VAL/GLU 158 (0-based resid 157)
  - Ser602 -> SER 160 (0-based resid 159)

Usage (in msmneo environment):
    python systems/braf/run_braf.py
    python systems/braf/run_braf.py --featurize-only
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
    plot_fes_overlay,
    plot_multipanel_pie,
    plot_standalone_legend,
    plot_standalone_pie,
)
from msmneo_bench.plotting import configure_mpl  # noqa: E402

# 0-based MDTraj residue indices (verified identical across prot-masses.pdb, AF2, and all 6 .cif files)
RESID_LYS483 = 40
RESID_GLU501 = 58
RESID_ASP594 = 151
RESID_PHE595 = 152
RESID_POS600 = 157
RESID_SER602 = 159

LG_CUTOFF_NM = 0.45   # Lys483 (NZ) -- Glu501 (CD) salt bridge cutoff
AC_CUTOFF_NM = 1.65   # Asp594 (CA) -- Ser602 (CA) activation-loop cutoff

VARIANTS = {
    "apo": {
        "title": "BRAF WT (Apo)",
        "res600": "VAL",
        "cifs": {
            "bioemu2":  "braf-apo-bioemu2-n200.cif",
            "gibbs300": "braf-apo-gibbs-t300-n100.cif",
            "gibbs310": "braf-apo-t310-n100-gibbs.cif",
        },
    },
    "v600e": {
        "title": "BRAF V600E",
        "res600": "GLU",
        "cifs": {
            "bioemu2":  "braf-apo-v600e-bioemu2-n200.cif",
            "gibbs300": "braf-apo-v600e-t300-n100.cif",
            "gibbs310": "braf-v600e-t310-n100-gibbs.cif",
        },
    },
}

DISPLAY_NAMES = {
    "af2":      "AF2 Subsampling (n = 80)",
    "bioemu2":  "BioEmu-2 (n = 200)",
    "gibbs300": "Gibbs 300 K (n = 100)",
    "gibbs310": "Gibbs 310 K (n = 100)",
}

SCATTER_STYLES = {
    "af2":      dict(color="#111111", marker="o", s=44, edgecolor="white", linewidth=0.55, alpha=0.86, label="AF2 subsampling (n=80)", zorder=5),
    "bioemu2":  dict(color="#E6194B", marker="D", s=42, edgecolor="black", linewidth=0.50, alpha=0.82, label="BioEmu-2 (n=200)", zorder=6),
    "gibbs300": dict(color="#FF8C00", marker="s", s=42, edgecolor="black", linewidth=0.50, alpha=0.82, label="Gibbs 300 K (n=100)", zorder=6),
    "gibbs310": dict(color="#00CED1", marker="v", s=48, edgecolor="black", linewidth=0.50, alpha=0.82, label="Gibbs 310 K (n=100)", zorder=6),
}

# 6-state DI x LG definitions (matching RIPK2 & BRAF msm-pheflipping.ipynb)
LG_KEYS = ["DI_N_LGL", "DI_N_LGU", "DI_F1_LGL", "DI_F1_LGU", "DI_F2_LGL", "DI_F2_LGU"]
LG_LABELS = {
    "DI_N_LGL":  r"$\mathrm{DI}_N\,\mathrm{LG}_L$",
    "DI_N_LGU":  r"$\mathrm{DI}_N\,\mathrm{LG}_U$",
    "DI_F1_LGL": r"$\mathrm{DI}_{F1}\,\mathrm{LG}_L$",
    "DI_F1_LGU": r"$\mathrm{DI}_{F1}\,\mathrm{LG}_U$",
    "DI_F2_LGL": r"$\mathrm{DI}_{F2}\,\mathrm{LG}_L$",
    "DI_F2_LGU": r"$\mathrm{DI}_{F2}\,\mathrm{LG}_U$",
}
LG_DESC = {
    "DI_N_LGL":  r"$\mathrm{DI}_N\,\mathrm{LG}_L$: Active Phe595 ($-2 < \chi_1 < 0$ rad) + Salt bridge formed ($d < 0.45$ nm)",
    "DI_N_LGU":  r"$\mathrm{DI}_N\,\mathrm{LG}_U$: Active Phe595 ($-2 < \chi_1 < 0$ rad) + Salt bridge broken ($d \geq 0.45$ nm)",
    "DI_F1_LGL": r"$\mathrm{DI}_{F1}\,\mathrm{LG}_L$: Flip-1 Phe595 ($0 < \chi_1 < 2$ rad) + Salt bridge formed ($d < 0.45$ nm)",
    "DI_F1_LGU": r"$\mathrm{DI}_{F1}\,\mathrm{LG}_U$: Flip-1 Phe595 ($0 < \chi_1 < 2$ rad) + Salt bridge broken ($d \geq 0.45$ nm)",
    "DI_F2_LGL": r"$\mathrm{DI}_{F2}\,\mathrm{LG}_L$: Flip-2 Phe595 ($|\chi_1| \geq 2$ rad) + Salt bridge formed ($d < 0.45$ nm)",
    "DI_F2_LGU": r"$\mathrm{DI}_{F2}\,\mathrm{LG}_U$: Flip-2 Phe595 ($|\chi_1| \geq 2$ rad) + Salt bridge broken ($d \geq 0.45$ nm)",
}
LG_DESC_COMPACT = {
    "DI_N_LGL":  r"$\mathrm{DI}_N\,\mathrm{LG}_L$ ($-2<\chi_1<0,\ d<0.45$)",
    "DI_N_LGU":  r"$\mathrm{DI}_N\,\mathrm{LG}_U$ ($-2<\chi_1<0,\ d\geq 0.45$)",
    "DI_F1_LGL": r"$\mathrm{DI}_{F1}\,\mathrm{LG}_L$ ($0<\chi_1<2,\ d<0.45$)",
    "DI_F1_LGU": r"$\mathrm{DI}_{F1}\,\mathrm{LG}_U$ ($0<\chi_1<2,\ d\geq 0.45$)",
    "DI_F2_LGL": r"$\mathrm{DI}_{F2}\,\mathrm{LG}_L$ ($|\chi_1|\geq 2,\ d<0.45$)",
    "DI_F2_LGU": r"$\mathrm{DI}_{F2}\,\mathrm{LG}_U$ ($|\chi_1|\geq 2,\ d\geq 0.45$)",
}

# 6-state DI x AC definitions (Asp594 CA -- Ser602 CA activation-loop cutoff 1.65 nm)
AC_KEYS = ["DI_N_ACin", "DI_N_ACout", "DI_F1_ACin", "DI_F1_ACout", "DI_F2_ACin", "DI_F2_ACout"]
AC_LABELS = {
    "DI_N_ACin":   r"$\mathrm{DI}_N\,\mathrm{AC}_{\mathrm{in}}$",
    "DI_N_ACout":  r"$\mathrm{DI}_N\,\mathrm{AC}_{\mathrm{out}}$",
    "DI_F1_ACin":  r"$\mathrm{DI}_{F1}\,\mathrm{AC}_{\mathrm{in}}$",
    "DI_F1_ACout": r"$\mathrm{DI}_{F1}\,\mathrm{AC}_{\mathrm{out}}$",
    "DI_F2_ACin":  r"$\mathrm{DI}_{F2}\,\mathrm{AC}_{\mathrm{in}}$",
    "DI_F2_ACout": r"$\mathrm{DI}_{F2}\,\mathrm{AC}_{\mathrm{out}}$",
}
AC_DESC = {
    "DI_N_ACin":   r"$\mathrm{DI}_N\,\mathrm{AC}_{\mathrm{in}}$: Active Phe595 ($-2 < \chi_1 < 0$ rad) + A-loop in ($d_{\mathrm{AC}} < 1.65$ nm)",
    "DI_N_ACout":  r"$\mathrm{DI}_N\,\mathrm{AC}_{\mathrm{out}}$: Active Phe595 ($-2 < \chi_1 < 0$ rad) + A-loop out ($d_{\mathrm{AC}} \geq 1.65$ nm)",
    "DI_F1_ACin":  r"$\mathrm{DI}_{F1}\,\mathrm{AC}_{\mathrm{in}}$: Flip-1 Phe595 ($0 < \chi_1 < 2$ rad) + A-loop in ($d_{\mathrm{AC}} < 1.65$ nm)",
    "DI_F1_ACout": r"$\mathrm{DI}_{F1}\,\mathrm{AC}_{\mathrm{out}}$: Flip-1 Phe595 ($0 < \chi_1 < 2$ rad) + A-loop out ($d_{\mathrm{AC}} \geq 1.65$ nm)",
    "DI_F2_ACin":  r"$\mathrm{DI}_{F2}\,\mathrm{AC}_{\mathrm{in}}$: Flip-2 Phe595 ($|\chi_1| \geq 2$ rad) + A-loop in ($d_{\mathrm{AC}} < 1.65$ nm)",
    "DI_F2_ACout": r"$\mathrm{DI}_{F2}\,\mathrm{AC}_{\mathrm{out}}$: Flip-2 Phe595 ($|\chi_1| \geq 2$ rad) + A-loop out ($d_{\mathrm{AC}} \geq 1.65$ nm)",
}
AC_DESC_COMPACT = {
    "DI_N_ACin":   r"$\mathrm{DI}_N\,\mathrm{AC}_{\mathrm{in}}$ ($-2<\chi_1<0,\ d_{\mathrm{AC}}<1.65$)",
    "DI_N_ACout":  r"$\mathrm{DI}_N\,\mathrm{AC}_{\mathrm{out}}$ ($-2<\chi_1<0,\ d_{\mathrm{AC}}\geq 1.65$)",
    "DI_F1_ACin":  r"$\mathrm{DI}_{F1}\,\mathrm{AC}_{\mathrm{in}}$ ($0<\chi_1<2,\ d_{\mathrm{AC}}<1.65$)",
    "DI_F1_ACout": r"$\mathrm{DI}_{F1}\,\mathrm{AC}_{\mathrm{out}}$ ($0<\chi_1<2,\ d_{\mathrm{AC}}\geq 1.65$)",
    "DI_F2_ACin":  r"$\mathrm{DI}_{F2}\,\mathrm{AC}_{\mathrm{in}}$ ($|\chi_1|\geq 2,\ d_{\mathrm{AC}}<1.65$)",
    "DI_F2_ACout": r"$\mathrm{DI}_{F2}\,\mathrm{AC}_{\mathrm{out}}$ ($|\chi_1|\geq 2,\ d_{\mathrm{AC}}\geq 1.65$)",
}

# Fixed colorblind-safe Okabe-Ito 6-state palettes
PALETTE_6 = ["#0173B2", "#56B4E9", "#D55E00", "#E69F00", "#029E73", "#CC78BC"]
TEXT_6 = ["white", "#111111", "white", "#111111", "white", "#111111"]

LG_COLORS = dict(zip(LG_KEYS, PALETTE_6))
LG_TEXT_COLORS = dict(zip(LG_KEYS, TEXT_6))
AC_COLORS = dict(zip(AC_KEYS, PALETTE_6))
AC_TEXT_COLORS = dict(zip(AC_KEYS, TEXT_6))


def extract_braf_features(traj: md.Trajectory, expected_res600: str) -> dict[str, np.ndarray]:
    """Extract Phe595 chi1/chi2, Lys483(NZ)-Glu501(CD), and Asp594(CA)-Ser602(CA)."""
    top = traj.topology
    r_lys = top.residue(RESID_LYS483)
    r_glu = top.residue(RESID_GLU501)
    r_asp = top.residue(RESID_ASP594)
    r_phe = top.residue(RESID_PHE595)
    r_600 = top.residue(RESID_POS600)
    r_ser = top.residue(RESID_SER602)

    assert r_lys.name == "LYS" and r_glu.name == "GLU" and r_asp.name == "ASP" and r_phe.name == "PHE" and r_ser.name == "SER", (
        f"Unexpected BRAF residue mapping: {r_lys}, {r_glu}, {r_asp}, {r_phe}, {r_ser}"
    )
    assert r_600.name == expected_res600, f"Expected {expected_res600} at pos 600, got {r_600.name}"

    def aidx(res, name: str) -> int:
        hits = [a.index for a in res.atoms if a.name == name]
        if len(hits) != 1:
            raise ValueError(f"Expected 1 {name} in {res}, got {hits}")
        return hits[0]

    chi1_idx = np.array([[aidx(r_phe, "N"), aidx(r_phe, "CA"), aidx(r_phe, "CB"), aidx(r_phe, "CG")]])
    chi2_idx = np.array([[aidx(r_phe, "CA"), aidx(r_phe, "CB"), aidx(r_phe, "CG"), aidx(r_phe, "CD1")]])
    pairs = np.array([
        [aidx(r_lys, "NZ"), aidx(r_glu, "CD")],
        [aidx(r_asp, "CA"), aidx(r_ser, "CA")],
    ])

    chi1 = md.compute_dihedrals(traj, chi1_idx, periodic=False)[:, 0].astype(np.float64)
    chi2 = md.compute_dihedrals(traj, chi2_idx, periodic=False)[:, 0].astype(np.float64)
    dists = md.compute_distances(traj, pairs, periodic=False)
    return {
        "chi1": chi1,
        "chi2": chi2,
        "d_lg": dists[:, 0].astype(np.float64),
        "d_ac": dists[:, 1].astype(np.float64),
    }


def featurize_variant(var_dir: Path, cfg: dict) -> dict[str, dict[str, np.ndarray]]:
    """Featurize AF2 + BioEmu-2 + Gibbs 300 K + Gibbs 310 K for one BRAF variant."""
    ensembles: dict[str, dict[str, np.ndarray]] = {}

    # AF2 subsampling (80 models from af2_combine.xtc + af2_top.pdb)
    af_traj = md.load(str(var_dir / "af2_combine.xtc"), top=str(var_dir / "af2_top.pdb"))
    ensembles["af2"] = extract_braf_features(af_traj, cfg["res600"])

    for key, fname in cfg["cifs"].items():
        traj = md.load(str(var_dir / fname))
        ensembles[key] = extract_braf_features(traj, cfg["res600"])

    for key, feats in ensembles.items():
        df = pd.DataFrame({
            "frame": np.arange(len(feats["chi1"])),
            "phe595_chi1_rad": feats["chi1"],
            "phe595_chi2_rad": feats["chi2"],
            "lys483_glu501_nm": feats["d_lg"],
            "asp594_ser602_nm": feats["d_ac"],
        })
        df.to_csv(var_dir / f"featurized_{key}.csv", index=False)
        with open(var_dir / f"featurized_{key}.pkl", "wb") as f:
            pickle.dump(feats, f)
    return ensembles


def classify_di_x_dist(
    chi1: np.ndarray,
    dist: np.ndarray,
    cutoff: float,
    keys: list[str],
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute 6-state DI x {formed/in, broken/out} probability distribution (sums to 1.0)."""
    w = np.ones(len(chi1), dtype=np.float64) / len(chi1) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / w.sum()

    di_n = (chi1 > -2.0) & (chi1 < 0.0)
    di_f1 = (chi1 >= 0.0) & (chi1 < 2.0)
    di_f2 = (chi1 <= -2.0) | (chi1 >= 2.0)
    lo = dist < cutoff
    hi = dist >= cutoff

    masks = [di_n & lo, di_n & hi, di_f1 & lo, di_f1 & hi, di_f2 & lo, di_f2 & hi]
    raw = {k: float(w[m].sum()) for k, m in zip(keys, masks)}
    tot = sum(raw.values())
    return {k: v / tot for k, v in raw.items()}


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
    fig, ax = plt.subplots(figsize=(9.5, 7.8))
    cf = plot_fes_background(ax, xc, yc, fes, alpha=0.50)

    for xv in vlines:
        ax.axvline(x=xv, color="black", linestyle="--", linewidth=2.0, zorder=3)
    for yv in hlines:
        ax.axhline(y=yv, color="black", linestyle="--", linewidth=2.0, zorder=3)

    ax.scatter(x, y, **style)
    ax.set_xlabel(xlabel, fontsize=24)
    ax.set_ylabel(ylabel, fontsize=24)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    if equal_aspect:
        ax.set_aspect("equal")
    ax.tick_params(axis="both", labelsize=19)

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


def plot_2x2_fes(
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
    """Clean 2x2 ensemble comparison FES grid (no inset boxes)."""
    configure_mpl(dpi=dpi)
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 12.2), sharex=True, sharey=True)
    cf_ref = None

    for ax, spec in zip(axes.flat, panel_specs):
        cf_ref = plot_fes_background(ax, xc, yc, fes, alpha=0.48)
        for xv in vlines:
            ax.axvline(x=xv, color="black", linestyle="--", linewidth=1.8, zorder=3)
        for yv in hlines:
            ax.axhline(y=yv, color="black", linestyle="--", linewidth=1.8, zorder=3)
        ax.scatter(spec["x"], spec["y"], **spec["style"])
        ax.set_title(spec["title"], fontsize=17.5, fontweight="bold", pad=10)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        if equal_aspect:
            ax.set_aspect("equal")
        ax.tick_params(axis="both", labelsize=15)

    for ax in axes[1, :]:
        ax.set_xlabel(xlabel, fontsize=21)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel, fontsize=21)

    fig.subplots_adjust(left=0.08, right=0.87, top=0.94, bottom=0.08, wspace=0.10, hspace=0.18)
    cbar_ax = fig.add_axes([0.895, 0.14, 0.025, 0.74])
    cbar = fig.colorbar(cf_ref, cax=cbar_ax)
    cbar.set_label("free energy / kT", fontsize=18, labelpad=10)
    cbar.locator = MultipleLocator(2)
    cbar.update_ticks()
    cbar.ax.tick_params(labelsize=14)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_wt_vs_v600e_mutation_shift(df_all: pd.DataFrame, out_path: Path, dpi: int = 400) -> Path:
    """Grouped bar chart showing WT (Apo) vs V600E shift across all methods."""
    configure_mpl(dpi=dpi)
    methods = ["MD MSM", "AF2 Subsampling (n = 80)", "BioEmu-2 (n = 200)", "Gibbs 300 K (n = 100)", "Gibbs 310 K (n = 100)"]
    short_labels = ["MD MSM", "AF2\n(n=80)", "BioEmu-2\n(n=200)", "Gibbs 300 K\n(n=100)", "Gibbs 310 K\n(n=100)"]
    metrics = [
        ("DI_N_pct",       r"Active Phe595 ($\mathrm{DI}_N$, %)"),
        ("DI_N_LGL_pct",   r"Active + Salt Bridge ($\mathrm{DI}_N\,\mathrm{LG}_L$, %)"),
        ("DI_N_ACout_pct", r"Active + A-Loop Out ($\mathrm{DI}_N\,\mathrm{AC}_{\mathrm{out}}$, %)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.8), sharey=True)
    x = np.arange(len(methods))
    width = 0.36

    for ax, (col, title) in zip(axes, metrics):
        wt_vals = [float(df_all[(df_all["Variant"] == "BRAF WT (Apo)") & (df_all["Ensemble"] == m)][col].iloc[0]) for m in methods]
        ve_vals = [float(df_all[(df_all["Variant"] == "BRAF V600E") & (df_all["Ensemble"] == m)][col].iloc[0]) for m in methods]

        b1 = ax.bar(x - width / 2, wt_vals, width, color="#0173B2", edgecolor="black", linewidth=0.8, label="BRAF WT (Apo)")
        b2 = ax.bar(x + width / 2, ve_vals, width, color="#D55E00", edgecolor="black", linewidth=0.8, label="BRAF V600E")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=10.5, fontweight="bold")

        ax.set_title(title, fontsize=14.5, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=12)
        ax.set_ylim(0, 112)
        ax.tick_params(axis="y", labelsize=13)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Population (%)", fontsize=16)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=14, frameon=True, facecolor="white", edgecolor="#CCCCCC")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_single_variant(
    var_key: str,
    cfg: dict,
    data_root: Path,
    fig_root: Path,
    n_clusters: int,
    lagtime: int,
    featurize_only: bool,
) -> list[dict]:
    """Run full MSM + FES + pie chart benchmark for one BRAF variant (apo or v600e)."""
    var_data = data_root / var_key
    var_fig = fig_root / var_key
    var_fig.mkdir(parents=True, exist_ok=True)

    print(f"\n================ {cfg['title']} ({var_key}) ================")
    print("1. Featurizing AF2, BioEmu-2, Gibbs 300 K, Gibbs 310 K...")
    ensembles = featurize_variant(var_data, cfg)
    if featurize_only:
        return []

    print(f"2. Fitting reversible MSM on Phe595 sin/cos(chi1, chi2) (k={n_clusters}, lag={lagtime} = 10 ns)...")
    with open(var_data / "features_phe.pkl", "rb") as f:
        feat_trajs = pickle.load(f)
    with open(var_data / "raw_features_phe.pkl", "rb") as f:
        raw_phe = np.concatenate(pickle.load(f)).astype(np.float64)
    with open(var_data / "distance-lys.pkl", "rb") as f:
        dist_all = np.concatenate(pickle.load(f)).astype(np.float64)

    msm_res = build_reversible_msm(
        feat_trajs,
        n_clusters=n_clusters,
        max_iter=75,
        lagtime=lagtime,
        fixed_seed=1,
        n_jobs=4,
    )
    weights = msm_res.weights
    chi1_md, chi2_md = raw_phe[:, 0], raw_phe[:, 1]
    d_lg_md, d_ac_md = dist_all[:, 0], dist_all[:, 3]
    print(f"   Active states: {msm_res.n_active_states}/{n_clusters}, frames: {len(weights):,}")

    # Quantitative populations
    rows: list[dict] = []
    lg_table: dict[str, dict[str, float]] = {}
    ac_table: dict[str, dict[str, float]] = {}

    for label, c1, dlg, dac, w in [
        ("MD MSM", chi1_md, d_lg_md, d_ac_md, weights),
        ("Unweighted MD", chi1_md, d_lg_md, d_ac_md, None),
        *[(DISPLAY_NAMES[k], ensembles[k]["chi1"], ensembles[k]["d_lg"], ensembles[k]["d_ac"], None)
          for k in ["af2", "bioemu2", "gibbs300", "gibbs310"]],
    ]:
        p_lg = classify_di_x_dist(c1, dlg, LG_CUTOFF_NM, LG_KEYS, weights=w)
        p_ac = classify_di_x_dist(c1, dac, AC_CUTOFF_NM, AC_KEYS, weights=w)
        lg_table[label] = p_lg
        ac_table[label] = p_ac
        rows.append({
            "Variant": cfg["title"],
            "Ensemble": label,
            "N": len(c1),
            "DI_N_pct": round((p_lg["DI_N_LGL"] + p_lg["DI_N_LGU"]) * 100.0, 2),
            "DI_F1_pct": round((p_lg["DI_F1_LGL"] + p_lg["DI_F1_LGU"]) * 100.0, 2),
            "DI_F2_pct": round((p_lg["DI_F2_LGL"] + p_lg["DI_F2_LGU"]) * 100.0, 2),
            **{f"{k}_pct": round(v * 100.0, 2) for k, v in p_lg.items()},
            **{f"{k}_pct": round(v * 100.0, 2) for k, v in p_ac.items()},
        })

    # Compute 2D MSM-reweighted Free Energy Surfaces
    print("3. Computing 2D MSM-reweighted Free Energy Surfaces...")
    xc_p, yc_p, fes_p = compute_fes_2d(chi1_md, chi2_md, weights=weights, nbins=100)
    xc_lg, yc_lg, fes_lg = compute_fes_2d(chi1_md, d_lg_md, weights=weights, nbins=100)
    xc_ac, yc_ac, fes_ac = compute_fes_2d(chi1_md, d_ac_md, weights=weights, nbins=100)

    ens_keys = ["af2", "bioemu2", "gibbs300", "gibbs310"]
    letters = ["(A)", "(B)", "(C)", "(D)"]

    # 4A. Phe595 chi1 vs chi2 FES
    print("4. Generating Phe595 chi1 vs. chi2, Lys483-Glu501, and Asp594-Ser602 FES figures...")
    plot_fes_overlay(
        xc_p, yc_p, fes_p,
        series=[(ensembles[k]["chi1"], ensembles[k]["chi2"], SCATTER_STYLES[k]) for k in ens_keys],
        xlabel=r"Phe595 $\chi_1$ (radian)",
        ylabel=r"Phe595 $\chi_2$ (radian)",
        xlim=(-np.pi, np.pi),
        ylim=(-np.pi, np.pi),
        out_path=var_fig / f"braf_{var_key}_phe595_fes_combined.png",
        equal_aspect=True,
        vlines=(0.0,),
        legend_above=True,
    )
    plot_2x2_fes(
        xc_p, yc_p, fes_p,
        panel_specs=[
            {"x": ensembles[k]["chi1"], "y": ensembles[k]["chi2"], "style": {**SCATTER_STYLES[k], "s": 44}, "title": f"{lt}  {DISPLAY_NAMES[k]}"}
            for lt, k in zip(letters, ens_keys)
        ],
        xlabel=r"Phe595 $\chi_1$ (radian)",
        ylabel=r"Phe595 $\chi_2$ (radian)",
        xlim=(-np.pi, np.pi),
        ylim=(-np.pi, np.pi),
        out_path=var_fig / f"braf_{var_key}_phe595_fes_panels.png",
        equal_aspect=True,
        vlines=(0.0,),
    )
    for k in ens_keys:
        plot_single_fes(
            xc_p, yc_p, fes_p,
            ensembles[k]["chi1"], ensembles[k]["chi2"], {**SCATTER_STYLES[k], "s": 48},
            xlabel=r"Phe595 $\chi_1$ (radian)",
            ylabel=r"Phe595 $\chi_2$ (radian)",
            xlim=(-np.pi, np.pi),
            ylim=(-np.pi, np.pi),
            out_path=var_fig / f"braf_{var_key}_phe595_fes_{k}.png",
            equal_aspect=True,
            vlines=(0.0,),
        )

    # 4B. Phe595 chi1 vs Lys483-Glu501 (nm)
    plot_fes_overlay(
        xc_lg, yc_lg, fes_lg,
        series=[(ensembles[k]["chi1"], ensembles[k]["d_lg"], SCATTER_STYLES[k]) for k in ens_keys],
        xlabel=r"Phe595 $\chi_1$ (radian)",
        ylabel="Lys483–Glu501 (nm)",
        xlim=(-np.pi, np.pi),
        ylim=(0.25, 2.05),
        out_path=var_fig / f"braf_{var_key}_phe_lg_fes_combined.png",
        vlines=(0.0,),
        hlines=(LG_CUTOFF_NM,),
        legend_above=True,
    )
    plot_2x2_fes(
        xc_lg, yc_lg, fes_lg,
        panel_specs=[
            {"x": ensembles[k]["chi1"], "y": ensembles[k]["d_lg"], "style": {**SCATTER_STYLES[k], "s": 44}, "title": f"{lt}  {DISPLAY_NAMES[k]}"}
            for lt, k in zip(letters, ens_keys)
        ],
        xlabel=r"Phe595 $\chi_1$ (radian)",
        ylabel="Lys483–Glu501 (nm)",
        xlim=(-np.pi, np.pi),
        ylim=(0.25, 2.05),
        out_path=var_fig / f"braf_{var_key}_phe_lg_fes_panels.png",
        vlines=(0.0,),
        hlines=(LG_CUTOFF_NM,),
    )
    for k in ens_keys:
        plot_single_fes(
            xc_lg, yc_lg, fes_lg,
            ensembles[k]["chi1"], ensembles[k]["d_lg"], {**SCATTER_STYLES[k], "s": 48},
            xlabel=r"Phe595 $\chi_1$ (radian)",
            ylabel="Lys483–Glu501 (nm)",
            xlim=(-np.pi, np.pi),
            ylim=(0.25, 2.05),
            out_path=var_fig / f"braf_{var_key}_phe_lg_fes_{k}.png",
            vlines=(0.0,),
            hlines=(LG_CUTOFF_NM,),
        )

    # 4C. Phe595 chi1 vs Asp594-Ser602 (nm) (Activation Loop)
    plot_fes_overlay(
        xc_ac, yc_ac, fes_ac,
        series=[(ensembles[k]["chi1"], ensembles[k]["d_ac"], SCATTER_STYLES[k]) for k in ens_keys],
        xlabel=r"Phe595 $\chi_1$ (radian)",
        ylabel="Asp594–Ser602 (nm)",
        xlim=(-np.pi, np.pi),
        ylim=(0.75, 2.60),
        out_path=var_fig / f"braf_{var_key}_phe_ac_fes_combined.png",
        vlines=(0.0,),
        hlines=(AC_CUTOFF_NM,),
        legend_above=True,
    )
    plot_2x2_fes(
        xc_ac, yc_ac, fes_ac,
        panel_specs=[
            {"x": ensembles[k]["chi1"], "y": ensembles[k]["d_ac"], "style": {**SCATTER_STYLES[k], "s": 44}, "title": f"{lt}  {DISPLAY_NAMES[k]}"}
            for lt, k in zip(letters, ens_keys)
        ],
        xlabel=r"Phe595 $\chi_1$ (radian)",
        ylabel="Asp594–Ser602 (nm)",
        xlim=(-np.pi, np.pi),
        ylim=(0.75, 2.60),
        out_path=var_fig / f"braf_{var_key}_phe_ac_fes_panels.png",
        vlines=(0.0,),
        hlines=(AC_CUTOFF_NM,),
    )
    for k in ens_keys:
        plot_single_fes(
            xc_ac, yc_ac, fes_ac,
            ensembles[k]["chi1"], ensembles[k]["d_ac"], {**SCATTER_STYLES[k], "s": 48},
            xlabel=r"Phe595 $\chi_1$ (radian)",
            ylabel="Asp594–Ser602 (nm)",
            xlim=(-np.pi, np.pi),
            ylim=(0.75, 2.60),
            out_path=var_fig / f"braf_{var_key}_phe_ac_fes_{k}.png",
            vlines=(0.0,),
            hlines=(AC_CUTOFF_NM,),
        )

    # 5. Pie Charts: DI x LG and DI x AC (Independent + Combined + Explicit Legends)
    print("5. Generating DI x LG and DI x AC pie charts...")
    pie_order = [
        ("MD MSM", "md_msm"),
        (DISPLAY_NAMES["af2"], "af2"),
        (DISPLAY_NAMES["bioemu2"], "bioemu2"),
        (DISPLAY_NAMES["gibbs300"], "gibbs300"),
        (DISPLAY_NAMES["gibbs310"], "gibbs310"),
    ]

    for title, slug in pie_order:
        plot_standalone_pie(
            title=title, probs=lg_table[title],
            state_keys=LG_KEYS, state_labels=LG_LABELS, state_colors=LG_COLORS, text_colors=LG_TEXT_COLORS,
            out_path=var_fig / f"pie_{var_key}_di_lg_{slug}.png",
        )
        plot_standalone_pie(
            title=title, probs=ac_table[title],
            state_keys=AC_KEYS, state_labels=AC_LABELS, state_colors=AC_COLORS, text_colors=AC_TEXT_COLORS,
            out_path=var_fig / f"pie_{var_key}_di_ac_{slug}.png",
        )

    plot_standalone_legend(
        state_keys=LG_KEYS, state_desc=LG_DESC, state_colors=LG_COLORS,
        title=f"{cfg['title']} — DI × LG State Definitions (Phe595 χ₁ & Lys483–Glu501 Salt Bridge)",
        out_path=var_fig / f"pie_{var_key}_di_lg_legend.png",
    )
    plot_standalone_legend(
        state_keys=AC_KEYS, state_desc=AC_DESC, state_colors=AC_COLORS,
        title=f"{cfg['title']} — DI × AC State Definitions (Phe595 χ₁ & Asp594–Ser602 Activation Loop)",
        out_path=var_fig / f"pie_{var_key}_di_ac_legend.png",
    )

    plot_multipanel_pie(
        ensembles=[(t, lg_table[t]) for t, _ in pie_order],
        state_keys=LG_KEYS, state_labels=LG_LABELS, state_desc_compact=LG_DESC_COMPACT,
        state_colors=LG_COLORS, text_colors=LG_TEXT_COLORS,
        suptitle=f"{cfg['title']} — DI × LG Conformational State Populations",
        legend_title="DI × LG States",
        legend_note="MD MSM: reversible ML-MSM (k=100, lag=10 ns)\nLys483(NZ)–Glu501(CD) cutoff = 0.45 nm",
        out_path=var_fig / f"braf_{var_key}_di_lg_pies_combined.png",
    )
    plot_multipanel_pie(
        ensembles=[(t, ac_table[t]) for t, _ in pie_order],
        state_keys=AC_KEYS, state_labels=AC_LABELS, state_desc_compact=AC_DESC_COMPACT,
        state_colors=AC_COLORS, text_colors=AC_TEXT_COLORS,
        suptitle=f"{cfg['title']} — DI × AC Conformational State Populations",
        legend_title="DI × AC States",
        legend_note="MD MSM: reversible ML-MSM (k=100, lag=10 ns)\nAsp594(CA)–Ser602(CA) cutoff = 1.65 nm",
        out_path=var_fig / f"braf_{var_key}_di_ac_pies_combined.png",
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="BRAF WT (Apo) and V600E generative AI vs. MD-MSM benchmark")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--fig-dir", type=Path, default=Path(__file__).resolve().parent / "figures")
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--mirror-fig-dir", type=Path, default=None)
    parser.add_argument("--featurize-only", action="store_true")
    parser.add_argument("--n-clusters", type=int, default=100)
    parser.add_argument("--lagtime", type=int, default=1000)
    args = parser.parse_args()

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    for var_key, cfg in VARIANTS.items():
        all_rows.extend(
            run_single_variant(
                var_key, cfg, args.data_dir, args.fig_dir,
                n_clusters=args.n_clusters, lagtime=args.lagtime,
                featurize_only=args.featurize_only,
            )
        )

    if args.featurize_only:
        print("Featurization complete (--featurize-only).")
        return

    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(args.results_dir / "braf_wt_and_v600e_populations.csv", index=False)
    print("\n=== BRAF WT (Apo) vs. V600E Population Summary ===")
    cols = ["Variant", "Ensemble", "N", "DI_N_pct", "DI_F1_pct", "DI_N_LGL_pct", "DI_F1_LGU_pct", "DI_N_ACout_pct", "DI_F1_ACin_pct"]
    print(df_all[cols].to_string(index=False))

    plot_wt_vs_v600e_mutation_shift(df_all, args.fig_dir / "braf_wt_vs_v600e_mutation_shift.png")

    if args.mirror_fig_dir is not None:
        args.mirror_fig_dir.mkdir(parents=True, exist_ok=True)
        for p in args.fig_dir.rglob("*.png"):
            rel = p.relative_to(args.fig_dir)
            dest = args.mirror_fig_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
        print(f"Mirrored all figures to {args.mirror_fig_dir}")

    print(f"\nDone! Figures saved to {args.fig_dir}")


if __name__ == "__main__":
    main()
