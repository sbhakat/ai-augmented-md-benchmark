#!/usr/bin/env python3
"""Reproducible T4 Lysozyme (T4L) analysis pipeline (msmneo / MSMBuilder Neo + deeptime + MDTraj).

Combines Round 1 (234 trajs) + Round 2 New (159 trajs) = 393 adaptive MD trajectories
(stride=5 -> 1,572,393 frames at 50 ps/frame; reversible ML-MSM at k=100, lag=100 frames = 5 ns
on joint (d1, d2, p) features) and projects BioEmu-2 (n=200), Gibbs 300 K (n=100), and
Gibbs 310 K (n=100) onto two reweighted Free Energy Surfaces:
  1. d1 (Ser44-CA -- Ile150-CA, nm) vs. d2 (Glu22-CA -- Gln141-CA, nm)
  2. d1 (nm) vs. Locking co-ordinate p = (d_{60,67} . d_{67,4}) / |d_{60,67}|^2

Also quantifies the four quadrant states defined by d1 = 2.5 nm and p = 0.0:
  - Exposed / Closed: p > 0,  d1 < 2.5 nm
  - Exposed / Open:   p > 0,  d1 >= 2.5 nm
  - Buried / Closed:  p <= 0, d1 < 2.5 nm
  - Buried / Open:    p <= 0, d1 >= 2.5 nm

Usage (in msmneo environment):
    python systems/t4l/run_t4l.py
    python systems/t4l/run_t4l.py --featurize-only
"""

from __future__ import annotations

import argparse
import pickle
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
    plot_standalone_legend,
    plot_standalone_pie,
)
from msmneo_bench.plotting import _render_pie_on_axis, configure_mpl  # noqa: E402

# -----------------------------------------------------------------------------
# T4L Residue Definitions (1-based resSeq == MDTraj 0-based resid + 1; zero offset)
#   d1: Ser44 (CA) -- Ile150 (CA)
#   d2: Glu22 (CA) -- Gln141 (CA)
#   p:  Lys60 (CA), Phe67 (CA), Phe4 phenyl ring COM (CG, CD1, CD2, CE1, CE2, CZ)
# -----------------------------------------------------------------------------
ENSEMBLE_CIFS = {
    "bioemu2":  "t4l-bioemu2-n200.cif",
    "gibbs300": "Gibbs T4L 300-1.cif",
    "gibbs310": "Gibbs T4L 310-1.cif",
}

D1_CUTOFF_NM = 2.5
LOCK_CUTOFF = 0.0

STATE_KEYS = ["Buried_Open", "Exposed_Open", "Buried_Closed", "Exposed_Closed"]

STATE_LABELS = {
    "Buried_Open":    "Buried/\nOpen",
    "Exposed_Open":   "Exposed/\nOpen",
    "Buried_Closed":  "Buried / Closed",
    "Exposed_Closed": "Exposed / Closed",
}

STATE_DESC = {
    "Buried_Open":    r"Buried / Open: $p \leq 0$, $d_1 \geq 2.5\ \mathrm{nm}$",
    "Exposed_Open":   r"Exposed / Open: $p > 0$, $d_1 \geq 2.5\ \mathrm{nm}$",
    "Buried_Closed":  r"Buried / Closed: $p \leq 0$, $d_1 < 2.5\ \mathrm{nm}$",
    "Exposed_Closed": r"Exposed / Closed: $p > 0$, $d_1 < 2.5\ \mathrm{nm}$",
}

STATE_DESC_COMPACT = {
    "Buried_Open":    r"Buried / Open ($p \leq 0,\ d_1 \geq 2.5$)",
    "Exposed_Open":   r"Exposed / Open ($p > 0,\ d_1 \geq 2.5$)",
    "Buried_Closed":  r"Buried / Closed ($p \leq 0,\ d_1 < 2.5$)",
    "Exposed_Closed": r"Exposed / Closed ($p > 0,\ d_1 < 2.5$)",
}

# Okabe-Ito colorblind-safe palette
STATE_COLORS = {
    "Buried_Open":    "#0173B2",  # rich blue (dominant equilibrium state)
    "Exposed_Open":   "#D55E00",  # vermilion
    "Buried_Closed":  "#029E73",  # bluish green
    "Exposed_Closed": "#CC78BC",  # soft magenta
}

TEXT_COLORS = {
    "Buried_Open":    "white",
    "Exposed_Open":   "white",
    "Buried_Closed":  "white",
    "Exposed_Closed": "#111111",
}

SCATTER_STYLES = {
    "bioemu2":  dict(color="#E6194B", marker="D", s=40, edgecolor="black", linewidth=0.50, alpha=0.82, label="BioEmu-2 (n=200)", zorder=6),
    "gibbs300": dict(color="#FF8C00", marker="s", s=40, edgecolor="black", linewidth=0.50, alpha=0.82, label="Gibbs 300 K (n=100)", zorder=6),
    "gibbs310": dict(color="#00CED1", marker="v", s=46, edgecolor="black", linewidth=0.50, alpha=0.82, label="Gibbs 310 K (n=100)", zorder=6),
}


def extract_t4l_features(cif_path: Path) -> dict[str, np.ndarray]:
    """Extract d1 (Ser44-Ile150 CA), d2 (Glu22-Gln141 CA), and locking coordinate p."""
    traj = md.load(str(cif_path))
    top = traj.topology
    # Verify residue identities (1-based = 0-based + 1)
    expected = {4: "PHE", 22: "GLU", 44: "SER", 60: "LYS", 67: "PHE", 141: "GLN", 150: "ILE"}
    for r1, rname in expected.items():
        actual = top.residue(r1 - 1).name
        if actual != rname:
            raise ValueError(f"Expected {rname} at residue {r1} in {cif_path.name}, found {actual}")

    def ca_idx(r1: int) -> int:
        sel = top.select(f"resid {r1 - 1} and name CA")
        if len(sel) != 1:
            raise ValueError(f"Expected 1 CA at residue {r1}, got {sel}")
        return int(sel[0])

    pairs = np.array([[ca_idx(44), ca_idx(150)], [ca_idx(22), ca_idx(141)]])
    dists = md.compute_distances(traj, pairs, periodic=False)

    idx60 = ca_idx(60)
    idx67 = ca_idx(67)
    phe4_ring = top.select(
        "resid 3 and (name CG or name CD1 or name CD2 or name CE1 or name CE2 or name CZ)"
    )
    if len(phe4_ring) != 6:
        raise ValueError(f"Expected 6 phenyl ring carbons for Phe4, found {len(phe4_ring)}")

    c60 = traj.xyz[:, idx60, :]
    c67 = traj.xyz[:, idx67, :]
    com4 = traj.xyz[:, phe4_ring, :].mean(axis=1)
    d_60_67 = c67 - c60
    d_67_4 = com4 - c67
    p = np.sum(d_60_67 * d_67_4, axis=1) / np.sum(d_60_67 ** 2, axis=1)

    return {
        "d1": dists[:, 0].astype(np.float64),
        "d2": dists[:, 1].astype(np.float64),
        "p": p.astype(np.float64),
    }


def featurize_and_save_ensembles(data_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    """Featurize generative mmCIF ensembles and export .csv and .pkl files."""
    ensembles: dict[str, dict[str, np.ndarray]] = {}
    for key, fname in ENSEMBLE_CIFS.items():
        feats = extract_t4l_features(data_dir / fname)
        ensembles[key] = feats
        df = pd.DataFrame({
            "frame": np.arange(len(feats["d1"])),
            "d1_ser44_ile150_nm": feats["d1"],
            "d2_glu22_gln141_nm": feats["d2"],
            "locking_coordinate_p": feats["p"],
        })
        df.to_csv(data_dir / f"featurized_{key}.csv", index=False)
        with open(data_dir / f"featurized_{key}.pkl", "wb") as f:
            pickle.dump(feats, f)
    return ensembles


def compute_quadrant_populations(
    d1: np.ndarray,
    p: np.ndarray,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute normalized 4-state quadrant populations (fractions summing to 1.0)."""
    if weights is None:
        w = np.ones(len(d1), dtype=np.float64) / len(d1)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum()
    masks = {
        "Buried_Open":    (p <= LOCK_CUTOFF) & (d1 >= D1_CUTOFF_NM),
        "Exposed_Open":   (p >  LOCK_CUTOFF) & (d1 >= D1_CUTOFF_NM),
        "Buried_Closed":  (p <= LOCK_CUTOFF) & (d1 <  D1_CUTOFF_NM),
        "Exposed_Closed": (p >  LOCK_CUTOFF) & (d1 <  D1_CUTOFF_NM),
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
    xlabel: str,
    ylabel: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    out_path: Path,
    *,
    vlines: tuple[float, ...] = (),
    hlines: tuple[float, ...] = (),
    dpi: int = 400,
) -> Path:
    """Clean standalone single-ensemble FES projection (no header, no inset box)."""
    configure_mpl(dpi=dpi)
    fig, ax = plt.subplots(figsize=(9.5, 7.8))
    cf = plot_fes_background(ax, xc, yc, fes, alpha=0.52)

    for xv in vlines:
        ax.axvline(x=xv, color="black", linestyle="--", linewidth=2.0, zorder=3)
    for yv in hlines:
        ax.axhline(y=yv, color="black", linestyle="--", linewidth=2.0, zorder=3)

    ax.scatter(x, y, **style)
    ax.set_xlabel(xlabel, fontsize=24)
    ax.set_ylabel(ylabel, fontsize=24)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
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


def plot_1x3_panels(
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
    vlines: tuple[float, ...] = (),
    hlines: tuple[float, ...] = (),
    dpi: int = 400,
) -> Path:
    """Clean 1x3 horizontal FES comparison grid for BioEmu-2, Gibbs 300 K, Gibbs 310 K."""
    configure_mpl(dpi=dpi)
    fig, axes = plt.subplots(1, 3, figsize=(19.2, 6.4), sharex=True, sharey=True)
    cf_ref = None

    for ax, spec in zip(axes, panel_specs):
        cf_ref = plot_fes_background(ax, xc, yc, fes, alpha=0.50)
        for xv in vlines:
            ax.axvline(x=xv, color="black", linestyle="--", linewidth=1.8, zorder=3)
        for yv in hlines:
            ax.axhline(y=yv, color="black", linestyle="--", linewidth=1.8, zorder=3)
        ax.scatter(spec["x"], spec["y"], **spec["style"])
        ax.set_title(spec["title"], fontsize=17.5, fontweight="bold", pad=10)
        ax.set_xlabel(xlabel, fontsize=20)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.tick_params(axis="both", labelsize=15)

    axes[0].set_ylabel(ylabel, fontsize=20)
    fig.subplots_adjust(left=0.06, right=0.90, top=0.88, bottom=0.14, wspace=0.08)
    cbar_ax = fig.add_axes([0.92, 0.16, 0.018, 0.70])
    cbar = fig.colorbar(cf_ref, cax=cbar_ax)
    cbar.set_label("free energy / kT", fontsize=17, labelpad=10)
    cbar.locator = MultipleLocator(2)
    cbar.update_ticks()
    cbar.ax.tick_params(labelsize=14)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_2x2_pie_summary(
    ensembles_pies: list[tuple[str, dict[str, float]]],
    out_path: Path,
    dpi: int = 500,
) -> Path:
    """2x2 pie chart grid (MD MSM, BioEmu-2, Gibbs 300 K, Gibbs 310 K) + bottom shared legend."""
    configure_mpl(dpi=dpi)
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 10.8))
    tags = ["(A)", "(B)", "(C)", "(D)"]

    for tag, ax, (title, probs) in zip(tags, axes.flat, ensembles_pies):
        _render_pie_on_axis(
            ax, probs, STATE_KEYS, STATE_LABELS, STATE_COLORS, TEXT_COLORS, font_scale=0.88
        )
        ax.set_title(f"{tag}  {title}", fontsize=16.5, fontweight="bold", pad=12)
        ax.set_xlim(-2.05, 1.55)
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
        title="T4L Conformational States (d1 = Ser44–Ile150 Cα, p = Phe4 Locking Coordinate)",
        title_fontsize=12.8,
        columnspacing=1.8,
        labelspacing=0.65,
        borderpad=0.75,
    )
    fig.suptitle("T4 Lysozyme — Conformational State Populations", fontsize=19.5, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.90, bottom=0.16, wspace=0.06, hspace=0.22)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="T4L generative AI vs. MD-MSM benchmark")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--fig-dir", type=Path, default=Path(__file__).resolve().parent / "figures")
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--mirror-fig-dir", type=Path, default=None)
    parser.add_argument("--featurize-only", action="store_true")
    parser.add_argument("--n-clusters", type=int, default=100)
    parser.add_argument("--lagtime", type=int, default=100)
    parser.add_argument("--max-iter", type=int, default=75)
    args = parser.parse_args()

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    print("1. Featurizing T4L generative mmCIF ensembles (BioEmu-2, Gibbs 300 K, Gibbs 310 K)...")
    ensembles = featurize_and_save_ensembles(args.data_dir)
    if args.featurize_only:
        print("Featurization complete (--featurize-only).")
        return

    print(f"2. Loading combined Round 1 + Round 2 MD dataset and fitting reversible MSM (k={args.n_clusters}, lag={args.lagtime} = 5 ns)...")
    md_npz = np.load(args.data_dir / "t4l_md_r1_r2_stride5.npz")
    d1_trajs = md_npz["d1"]
    d2_trajs = md_npz["d2"]
    p_trajs = md_npz["p"]

    feat_trajs = [
        np.column_stack([a, b, c]).astype(np.float64)
        for a, b, c in zip(d1_trajs, d2_trajs, p_trajs)
    ]
    msm_res = build_reversible_msm(
        feat_trajs,
        n_clusters=args.n_clusters,
        lagtime=args.lagtime,
        max_iter=args.max_iter,
        fixed_seed=1,
        n_jobs=4,
    )
    print(f"   Active states: {msm_res.n_active_states}/{msm_res.n_clusters}, total frames: {len(msm_res.weights):,}")

    d1_flat = d1_trajs.ravel().astype(np.float64)
    d2_flat = d2_trajs.ravel().astype(np.float64)
    p_flat = p_trajs.ravel().astype(np.float64)
    weights = msm_res.weights

    # Save cached MSM weights so Colab/re-plots can inspect directly if desired
    display_names = {
        "bioemu2":  "BioEmu-2 (n = 200)",
        "gibbs300": "Gibbs 300 K (n = 100)",
        "gibbs310": "Gibbs 310 K (n = 100)",
    }

    pop_md = compute_quadrant_populations(d1_flat, p_flat, weights=weights)
    pop_unw = compute_quadrant_populations(d1_flat, p_flat, weights=None)
    pop_table = {"MD MSM": pop_md, "Unweighted MD": pop_unw}
    summary_rows = []
    for name, n_frames, pops, d1_arr, d2_arr, p_arr in [
        ("MD MSM", len(weights), pop_md, d1_flat, d2_flat, p_flat),
        ("Unweighted MD", len(weights), pop_unw, d1_flat, d2_flat, p_flat),
    ]:
        summary_rows.append({
            "Ensemble": name,
            "N": n_frames,
            "Buried_Open_pct": round(pops["Buried_Open"] * 100.0, 2),
            "Exposed_Open_pct": round(pops["Exposed_Open"] * 100.0, 2),
            "Buried_Closed_pct": round(pops["Buried_Closed"] * 100.0, 2),
            "Exposed_Closed_pct": round(pops["Exposed_Closed"] * 100.0, 2),
            "Closed_Total_pct": round((pops["Buried_Closed"] + pops["Exposed_Closed"]) * 100.0, 2),
            "Buried_Total_pct": round((pops["Buried_Open"] + pops["Buried_Closed"]) * 100.0, 2),
            "d1_min_nm": round(float(d1_arr.min()), 3),
            "d1_max_nm": round(float(d1_arr.max()), 3),
            "d2_min_nm": round(float(d2_arr.min()), 3),
            "d2_max_nm": round(float(d2_arr.max()), 3),
            "p_min": round(float(p_arr.min()), 3),
            "p_max": round(float(p_arr.max()), 3),
        })

    for key in ["bioemu2", "gibbs300", "gibbs310"]:
        ens = ensembles[key]
        pops = compute_quadrant_populations(ens["d1"], ens["p"])
        dname = display_names[key]
        pop_table[dname] = pops
        summary_rows.append({
            "Ensemble": dname,
            "N": len(ens["d1"]),
            "Buried_Open_pct": round(pops["Buried_Open"] * 100.0, 2),
            "Exposed_Open_pct": round(pops["Exposed_Open"] * 100.0, 2),
            "Buried_Closed_pct": round(pops["Buried_Closed"] * 100.0, 2),
            "Exposed_Closed_pct": round(pops["Exposed_Closed"] * 100.0, 2),
            "Closed_Total_pct": round((pops["Buried_Closed"] + pops["Exposed_Closed"]) * 100.0, 2),
            "Buried_Total_pct": round((pops["Buried_Open"] + pops["Buried_Closed"]) * 100.0, 2),
            "d1_min_nm": round(float(ens["d1"].min()), 3),
            "d1_max_nm": round(float(ens["d1"].max()), 3),
            "d2_min_nm": round(float(ens["d2"].min()), 3),
            "d2_max_nm": round(float(ens["d2"].max()), 3),
            "p_min": round(float(ens["p"].min()), 3),
            "p_max": round(float(ens["p"].max()), 3),
        })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(args.results_dir / "t4l_state_populations.csv", index=False)
    print("\n=== T4L Conformational State Population Summary ===")
    print(df_summary.to_string(index=False))

    # -------------------------------------------------------------------------
    # 3. Compute 2D MSM-reweighted Free Energy Surfaces
    # -------------------------------------------------------------------------
    print("\n3. Computing 2D MSM-reweighted Free Energy Surfaces...")
    xc_d12, yc_d12, fes_d12 = compute_fes_2d(d1_flat, d2_flat, weights=weights, nbins=100)
    xc_d1p, yc_d1p, fes_d1p = compute_fes_2d(d1_flat, p_flat, weights=weights, nbins=100)

    # -------------------------------------------------------------------------
    # 4A. d1 (nm) vs. d2 (nm) FES
    # -------------------------------------------------------------------------
    print("4. Generating d1 vs. d2 FES figures...")
    series_d12 = [
        (ensembles[k]["d1"], ensembles[k]["d2"], SCATTER_STYLES[k])
        for k in ["bioemu2", "gibbs300", "gibbs310"]
    ]
    plot_fes_overlay(
        xc_d12, yc_d12, fes_d12,
        series=series_d12,
        xlabel="d1 (nm)",
        ylabel="d2 (nm)",
        xlim=(1.5, 5.8),
        ylim=(0.4, 5.4),
        out_path=args.fig_dir / "t4l_d1_d2_fes_combined.png",
        vlines=(D1_CUTOFF_NM,),
        legend_above=True,
    )

    d12_panels = []
    for letter, key in zip(["(A)", "(B)", "(C)"], ["bioemu2", "gibbs300", "gibbs310"]):
        d12_panels.append({
            "x": ensembles[key]["d1"],
            "y": ensembles[key]["d2"],
            "style": {**SCATTER_STYLES[key], "s": 44},
            "title": f"{letter}  {display_names[key]}",
        })
        plot_single_fes(
            xc_d12, yc_d12, fes_d12,
            ensembles[key]["d1"], ensembles[key]["d2"],
            {**SCATTER_STYLES[key], "s": 48},
            xlabel="d1 (nm)",
            ylabel="d2 (nm)",
            xlim=(1.5, 5.8),
            ylim=(0.4, 5.4),
            out_path=args.fig_dir / f"t4l_d1_d2_fes_{key}.png",
            vlines=(D1_CUTOFF_NM,),
        )

    plot_1x3_panels(
        xc_d12, yc_d12, fes_d12,
        panel_specs=d12_panels,
        xlabel="d1 (nm)",
        ylabel="d2 (nm)",
        xlim=(1.5, 5.8),
        ylim=(0.4, 5.4),
        out_path=args.fig_dir / "t4l_d1_d2_fes_panels.png",
        vlines=(D1_CUTOFF_NM,),
    )

    # -------------------------------------------------------------------------
    # 4B. d1 (nm) vs. Locking co-ordinate (p) FES
    # -------------------------------------------------------------------------
    print("5. Generating d1 vs. Locking co-ordinate (p) FES figures...")
    series_d1p = [
        (ensembles[k]["d1"], ensembles[k]["p"], SCATTER_STYLES[k])
        for k in ["bioemu2", "gibbs300", "gibbs310"]
    ]
    plot_fes_overlay(
        xc_d1p, yc_d1p, fes_d1p,
        series=series_d1p,
        xlabel="d1 (nm)",
        ylabel="Locking co-ordinate (p)",
        xlim=(1.5, 5.8),
        ylim=(-5.0, 5.0),
        out_path=args.fig_dir / "t4l_d1_lock_fes_combined.png",
        vlines=(D1_CUTOFF_NM,),
        hlines=(LOCK_CUTOFF,),
        legend_above=True,
    )

    d1p_panels = []
    for letter, key in zip(["(A)", "(B)", "(C)"], ["bioemu2", "gibbs300", "gibbs310"]):
        d1p_panels.append({
            "x": ensembles[key]["d1"],
            "y": ensembles[key]["p"],
            "style": {**SCATTER_STYLES[key], "s": 44},
            "title": f"{letter}  {display_names[key]}",
        })
        plot_single_fes(
            xc_d1p, yc_d1p, fes_d1p,
            ensembles[key]["d1"], ensembles[key]["p"],
            {**SCATTER_STYLES[key], "s": 48},
            xlabel="d1 (nm)",
            ylabel="Locking co-ordinate (p)",
            xlim=(1.5, 5.8),
            ylim=(-5.0, 5.0),
            out_path=args.fig_dir / f"t4l_d1_lock_fes_{key}.png",
            vlines=(D1_CUTOFF_NM,),
            hlines=(LOCK_CUTOFF,),
        )

    plot_1x3_panels(
        xc_d1p, yc_d1p, fes_d1p,
        panel_specs=d1p_panels,
        xlabel="d1 (nm)",
        ylabel="Locking co-ordinate (p)",
        xlim=(1.5, 5.8),
        ylim=(-5.0, 5.0),
        out_path=args.fig_dir / "t4l_d1_lock_fes_panels.png",
        vlines=(D1_CUTOFF_NM,),
        hlines=(LOCK_CUTOFF,),
    )

    # -------------------------------------------------------------------------
    # 5. 4-State Quadrant Population Pie Charts (Independent + Combined + Legend)
    # -------------------------------------------------------------------------
    print("6. Generating T4L 4-state quadrant pie charts...")
    pie_specs = [
        ("MD MSM", "pie_md_msm.png", pop_table["MD MSM"]),
        ("BioEmu-2 (n = 200)", "pie_bioemu2.png", pop_table["BioEmu-2 (n = 200)"]),
        ("Gibbs 300 K (n = 100)", "pie_gibbs_300K.png", pop_table["Gibbs 300 K (n = 100)"]),
        ("Gibbs 310 K (n = 100)", "pie_gibbs_310K.png", pop_table["Gibbs 310 K (n = 100)"]),
    ]
    for title, fname, probs in pie_specs:
        plot_standalone_pie(
            title=title,
            probs=probs,
            state_keys=STATE_KEYS,
            state_labels=STATE_LABELS,
            state_colors=STATE_COLORS,
            text_colors=TEXT_COLORS,
            out_path=args.fig_dir / fname,
        )

    # Supplementary unweighted MD pie chart
    plot_standalone_pie(
        title="Unweighted MD",
        probs=pop_table["Unweighted MD"],
        state_keys=STATE_KEYS,
        state_labels=STATE_LABELS,
        state_colors=STATE_COLORS,
        text_colors=TEXT_COLORS,
        out_path=args.fig_dir / "pie_md_unweighted.png",
    )

    plot_standalone_legend(
        state_keys=STATE_KEYS,
        state_desc=STATE_DESC,
        state_colors=STATE_COLORS,
        title="T4 Lysozyme Conformational States (d1 = Ser44–Ile150 Cα, p = Phe4 Locking Coordinate)",
        out_path=args.fig_dir / "pie_legend.png",
    )

    plot_2x2_pie_summary(
        ensembles_pies=[(t, p) for t, _, p in pie_specs],
        out_path=args.fig_dir / "t4l_state_pies_combined.png",
    )

    if args.mirror_fig_dir is not None:
        import shutil
        args.mirror_fig_dir.mkdir(parents=True, exist_ok=True)
        for png in args.fig_dir.glob("*.png"):
            shutil.copy2(png, args.mirror_fig_dir / png.name)
        print(f"Mirrored figures to {args.mirror_fig_dir}")

    print(f"Done! Figures saved to {args.fig_dir}")


if __name__ == "__main__":
    main()
