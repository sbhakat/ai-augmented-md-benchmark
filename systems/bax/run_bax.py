#!/usr/bin/env python3
"""Reproducible Human BAX alpha-9 helix dislodgement pipeline (msmneo / deeptime / MDTraj).

Builds a reversible 3D Markov State Model on all 32 explicit-solvent MD trajectories
(32 x 5,000 frames = 160,000 frames at dt = 100 ps = 16.0 us aggregate; K-means++ k = 100,
reversible ML-MSM lag = 50 frames = 5.0 ns) on the joint alpha-9 dislodgement coordinates:
  1. Core-aligned alpha-9 C-alpha RMSD (residues 170-191 aligned on alpha1-alpha8 core 16-165, nm)
  2. alpha5-alpha9 hydrophobic groove COM distance (residues 108-127 <-> 170-191, nm)
  3. Regulatory Asp98-Ser184 (alpha4-alpha9) C-alpha latch distance (nm)

Projects AF2 MSA subsampling (n = 32), BioEmu-2 (n = 200), Gibbs 300 K (n = 100),
and Gibbs 310 K (n = 100) onto three MSM-reweighted 2D Free Energy Surfaces:
  - FES 1: Core-aligned alpha-9 RMSD (nm) vs. alpha5-alpha9 Groove COM Distance (nm)
  - FES 2: Core-aligned alpha-9 RMSD (nm) vs. Asp98-Ser184 Regulatory Latch Distance (nm)
  - FES 3: Core-aligned alpha-9 RMSD (nm) vs. alpha-9 Secondary Structure Helicity (%)

Quantifies both 3-state alpha-9 dislodgement populations (free-energy barrier cutoffs
at 0.55 nm and 1.00 nm) and 2-state Asp98-Ser184 regulatory latch populations (0.85 nm cutoff).

Usage (in msmneo environment):
    python systems/bax/run_bax.py
    python systems/bax/run_bax.py --use-cached-features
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
# Human BAX Residue Definitions (full-length 192 residues; zero offset)
#   Core alpha1-alpha8: residues 16-165  (0-based resid 15..164)
#   Core alpha5 helix:  residues 108-127 (0-based resid 107..126)
#   Regulatory latch:   Asp98 (resid 97) -- Ser184 (resid 183)
#   C-terminal alpha9:  residues 170-191 (0-based resid 169..190)
# -----------------------------------------------------------------------------
CUTOFF_CLOSED_NM = 0.55       # Core-aligned a9 RMSD barrier 1 (Closed vs. Partially Displaced)
CUTOFF_DISLODGED_NM = 1.00    # Core-aligned a9 RMSD barrier 2 (Partially Displaced vs. Dislodged)
CUTOFF_LATCH_NM = 0.85        # Asp98--Ser184 CA regulatory latch cutoff

ENSEMBLE_CIFS = {
    "bioemu2":  "bax-bioemu2-n200.cif",
    "gibbs300": "bax-gibbs-n100-t300.cif",
    "gibbs310": "bax-gibbs-t310-n100.cif",
}

STATE_KEYS = ["Closed", "Partially_Displaced", "Dislodged"]

STATE_LABELS = {
    "Closed":              "Closed",
    "Partially_Displaced": "Partially\nDisplaced",
    "Dislodged":           "Dislodged",
}

STATE_DESC_FULL = {
    "Closed":              r"Closed (groove-seated): $\mathrm{RMSD}_{\alpha 9,\mathrm{core}} < 0.55\ \mathrm{nm}$",
    "Partially_Displaced": r"Partially Displaced (unlatched): $0.55 \leq \mathrm{RMSD}_{\alpha 9,\mathrm{core}} < 1.00\ \mathrm{nm}$",
    "Dislodged":           r"Dislodged (groove-released): $\mathrm{RMSD}_{\alpha 9,\mathrm{core}} \geq 1.00\ \mathrm{nm}$",
}

STATE_DESC_COMPACT = {
    "Closed":              r"Closed ($\mathrm{RMSD}_{\alpha 9} < 0.55\ \mathrm{nm}$)",
    "Partially_Displaced": r"Partially Displaced ($0.55\text{–}1.00\ \mathrm{nm}$)",
    "Dislodged":           r"Dislodged ($\mathrm{RMSD}_{\alpha 9} \geq 1.00\ \mathrm{nm}$)",
}

STATE_COLORS = {
    "Closed":              "#0173B2",
    "Partially_Displaced": "#DE8F05",
    "Dislodged":           "#029E73",
}

TEXT_COLORS = {
    "Closed":              "white",
    "Partially_Displaced": "#111111",
    "Dislodged":           "white",
}

LATCH_KEYS = ["Latched", "Unlatched"]

LATCH_LABELS = {
    "Latched":   "Latched",
    "Unlatched": "Unlatched",
}

LATCH_DESC_FULL = {
    "Latched":   r"Latched (Asp98–Ser184 intact): $d(\mathrm{Asp98\ C}\alpha\text{–}\mathrm{Ser184\ C}\alpha) < 0.85\ \mathrm{nm}$",
    "Unlatched": r"Unlatched (Asp98–Ser184 broken): $d(\mathrm{Asp98\ C}\alpha\text{–}\mathrm{Ser184\ C}\alpha) \geq 0.85\ \mathrm{nm}$",
}

LATCH_DESC_COMPACT = {
    "Latched":   r"Latched ($d_{\mathrm{D98\text{–}S184}} < 0.85\ \mathrm{nm}$)",
    "Unlatched": r"Unlatched ($d_{\mathrm{D98\text{–}S184}} \geq 0.85\ \mathrm{nm}$)",
}

LATCH_COLORS = {
    "Latched":   "#0173B2",
    "Unlatched": "#D55E00",
}

LATCH_TEXT_COLORS = {
    "Latched":   "white",
    "Unlatched": "white",
}


def make_style(key: str, n: int) -> dict:
    """Consistent scatter styling across BAX FES overlays."""
    base = {
        "af2":      dict(color="#1A1A1A", marker="o", s=50, edgecolor="white", linewidth=0.65, alpha=0.90, zorder=7),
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


def extract_bax_features(traj: md.Trajectory, ref_frame: md.Trajectory) -> dict[str, np.ndarray]:
    """Compute core-aligned a9 RMSD, all-BB a9 RMSD, a5-a9 groove COM, Asp98-Ser184 latch, and a9 helicity."""
    top = traj.topology
    rtop = ref_frame.topology
    if traj.n_residues != 192:
        raise ValueError(f"Expected 192-residue full-length human BAX, got {traj.n_residues}")
    assert top.residue(97).name == "ASP" and top.residue(183).name == "SER"

    core_ca = top.select("name CA and resid 15 to 164")
    ref_core_ca = rtop.select("name CA and resid 15 to 164")
    all_bb = top.select("backbone")
    ref_all_bb = rtop.select("backbone")
    a9_ca = top.select("name CA and resid 169 to 190")
    ref_a9_ca = rtop.select("name CA and resid 169 to 190")
    a9_bb = top.select("backbone and resid 169 to 190")
    ref_a9_bb = rtop.select("backbone and resid 169 to 190")
    a5_ca = top.select("name CA and resid 107 to 126")

    al_core = traj.slice(slice(None), copy=True).superpose(
        ref_frame, atom_indices=core_ca, ref_atom_indices=ref_core_ca
    )
    rmsd_core = np.sqrt(np.mean(np.sum((al_core.xyz[:, a9_ca, :] - ref_frame.xyz[0, ref_a9_ca, :]) ** 2, axis=2), axis=1))

    al_all = traj.slice(slice(None), copy=True).superpose(
        ref_frame, atom_indices=all_bb, ref_atom_indices=ref_all_bb
    )
    rmsd_allbb = np.sqrt(np.mean(np.sum((al_all.xyz[:, a9_bb, :] - ref_frame.xyz[0, ref_a9_bb, :]) ** 2, axis=2), axis=1))

    c_a5 = traj.xyz[:, a5_ca, :].mean(axis=1)
    c_a9 = traj.xyz[:, a9_ca, :].mean(axis=1)
    groove_dist = np.linalg.norm(c_a9 - c_a5, axis=1)

    pairs = np.array([
        [int(top.select("resid 97 and name CA")[0]),  int(top.select("resid 183 and name CA")[0])],
        [int(top.select("resid 106 and name CA")[0]), int(top.select("resid 171 and name CA")[0])],
        [int(top.select("resid 90 and name CA")[0]),  int(top.select("resid 187 and name CA")[0])],
    ])
    pdist = md.compute_distances(traj, pairs, periodic=False)
    dssp = md.compute_dssp(traj, simplified=True)[:, 169:191]
    helicity = (dssp == "H").mean(axis=1)

    return {
        "rmsd_a9_core": rmsd_core.astype(np.float64),
        "rmsd_a9_allbb": rmsd_allbb.astype(np.float64),
        "groove_dist": groove_dist.astype(np.float64),
        "d_asp98_ser184": pdist[:, 0].astype(np.float64),
        "d_trp107_thr172": pdist[:, 1].astype(np.float64),
        "d_val91_trp188": pdist[:, 2].astype(np.float64),
        "helicity": helicity.astype(np.float64),
    }


def _save_ensemble_table(data_dir: Path, key: str, feats: dict[str, np.ndarray]) -> None:
    df = pd.DataFrame({
        "frame": np.arange(len(feats["rmsd_a9_core"])),
        "rmsd_a9_core_ca_nm": feats["rmsd_a9_core"],
        "rmsd_a9_allbb_nm": feats["rmsd_a9_allbb"],
        "a5_a9_com_nm": feats["groove_dist"],
        "d_asp98_ser184_nm": feats["d_asp98_ser184"],
        "d_trp107_thr172_nm": feats["d_trp107_thr172"],
        "d_val91_trp188_nm": feats["d_val91_trp188"],
        "a9_helicity_frac": feats["helicity"],
    })
    df.to_csv(data_dir / f"featurized_{key}.csv", index=False)
    with open(data_dir / f"featurized_{key}.pkl", "wb") as f:
        pickle.dump(feats, f)


def featurize_and_save_ensembles(data_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    """Featurize AF2 MSA subsampling (n=32), BioEmu-2 (n=200), and Gibbs 300/310 K (n=100 each)."""
    af_dir = data_dir / "MSA-subsampling"
    af_files = sorted(af_dir.glob("prot*.pdb"), key=lambda p: int(p.stem.replace("prot", "")))
    af_traj = md.join([md.load(str(p)) for p in af_files])
    ref_frame = af_traj[0]

    ensembles: dict[str, dict[str, np.ndarray]] = {}
    print(f"   Featurizing af2: {len(af_files)} PDBs in MSA-subsampling/ ...")
    ensembles["af2"] = extract_bax_features(af_traj, ref_frame)
    _save_ensemble_table(data_dir, "af2", ensembles["af2"])

    for key, fname in ENSEMBLE_CIFS.items():
        print(f"   Featurizing {key}: {fname} ...")
        traj = md.load(str(data_dir / fname))
        ensembles[key] = extract_bax_features(traj, ref_frame)
        _save_ensemble_table(data_dir, key, ensembles[key])

    return ensembles


def compute_bax_populations(
    rmsd_core: np.ndarray,
    d_latch: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute normalized 3-state alpha-9 dislodgement and 2-state Asp98-Ser184 latch populations."""
    if weights is None:
        w = np.ones(len(rmsd_core), dtype=np.float64) / len(rmsd_core)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum()

    s_raw = {
        "Closed":              float(w[rmsd_core < CUTOFF_CLOSED_NM].sum()),
        "Partially_Displaced": float(w[(rmsd_core >= CUTOFF_CLOSED_NM) & (rmsd_core < CUTOFF_DISLODGED_NM)].sum()),
        "Dislodged":           float(w[rmsd_core >= CUTOFF_DISLODGED_NM].sum()),
    }
    s_tot = sum(s_raw.values())
    s_pops = {k: v / s_tot for k, v in s_raw.items()}

    l_raw = {
        "Latched":   float(w[d_latch < CUTOFF_LATCH_NM].sum()),
        "Unlatched": float(w[d_latch >= CUTOFF_LATCH_NM].sum()),
    }
    l_tot = sum(l_raw.values())
    l_pops = {k: v / l_tot for k, v in l_raw.items()}
    return s_pops, l_pops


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
    """Clean standalone single-ensemble 2D FES projection (no header, no inset box)."""
    configure_mpl(dpi=dpi)
    fig, ax = plt.subplots(figsize=(9.2, 7.6))
    cf = plot_fes_background(ax, xc, yc, fes, alpha=0.52)

    for xv in vlines:
        ax.axvline(xv, color="black", linestyle="--", linewidth=1.9, zorder=3)
    for yv in hlines:
        ax.axhline(yv, color="black", linestyle="--", linewidth=1.9, zorder=3)
    ax.scatter(x, y, **style)

    ax.set_xlabel(xlabel, fontsize=22)
    ax.set_ylabel(ylabel, fontsize=22)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.tick_params(axis="both", labelsize=17.5)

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
    vlines: tuple[float, ...] = (),
    hlines: tuple[float, ...] = (),
    dpi: int = 400,
) -> Path:
    """Clean combined 4-ensemble 2D FES overlay with balanced 2x2 legend above."""
    configure_mpl(dpi=dpi)
    fig, ax = plt.subplots(figsize=(10.2, 8.0))
    cf = plot_fes_background(ax, xc, yc, fes, alpha=0.50)

    for xv in vlines:
        ax.axvline(xv, color="black", linestyle="--", linewidth=1.9, zorder=3)
    for yv in hlines:
        ax.axhline(yv, color="black", linestyle="--", linewidth=1.9, zorder=3)
    for x, y, style in series:
        ax.scatter(x, y, **style)

    ax.set_xlabel(xlabel, fontsize=23)
    ax.set_ylabel(ylabel, fontsize=23)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.tick_params(axis="both", labelsize=18.5)

    cbar = fig.colorbar(cf, ax=ax, pad=0.03, fraction=0.046)
    cbar.set_label("free energy / kT", fontsize=18.5, labelpad=10)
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
    vlines: tuple[float, ...] = (),
    hlines: tuple[float, ...] = (),
    dpi: int = 400,
) -> Path:
    """Clean 2x2 2D FES comparison grid for AF2, BioEmu-2, Gibbs 300 K, Gibbs 310 K."""
    configure_mpl(dpi=dpi)
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 11.4), sharex=True, sharey=True)
    cf_ref = None

    for idx, (ax, spec) in enumerate(zip(axes.flat, panel_specs)):
        cf_ref = plot_fes_background(ax, xc, yc, fes, alpha=0.50)
        for xv in vlines:
            ax.axvline(xv, color="black", linestyle="--", linewidth=1.8, zorder=3)
        for yv in hlines:
            ax.axhline(yv, color="black", linestyle="--", linewidth=1.8, zorder=3)
        ax.scatter(spec["x"], spec["y"], **spec["style"])
        ax.set_title(spec["title"], fontsize=16.5, fontweight="bold", pad=10)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.tick_params(axis="both", labelsize=14.5)
        if idx >= 2:
            ax.set_xlabel(xlabel, fontsize=17.5)
        if idx % 2 == 0:
            ax.set_ylabel(ylabel, fontsize=17.5)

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


def plot_1d_fes_combined(
    rmsd_md: np.ndarray,
    weights: np.ndarray,
    ensembles: dict[str, dict[str, np.ndarray]],
    styles: dict[str, dict],
    ensemble_order: list[str],
    out_path: Path,
    dpi: int = 400,
) -> Path:
    """Combined 1D MSM-reweighted FES F(RMSD_a9,core) with ensemble strip projections."""
    configure_mpl(dpi=dpi)
    bins = np.linspace(0.10, 4.50, 140)
    hist, edges = np.histogram(rmsd_md, bins=bins, weights=weights)
    xc = 0.5 * (edges[:-1] + edges[1:])
    fes = np.full_like(xc, np.nan)
    mask = hist > 0
    pi = hist[mask] / hist[mask].sum()
    fes[mask] = -np.log(pi)
    fes[mask] -= np.nanmin(fes[mask])

    fig, ax = plt.subplots(figsize=(10.4, 6.0))
    xlim = (0.0, 4.55)
    ylim = (-1.6, 10.2)

    ax.axvspan(xlim[0], CUTOFF_CLOSED_NM, color=STATE_COLORS["Closed"], alpha=0.06, zorder=0)
    ax.axvspan(CUTOFF_CLOSED_NM, CUTOFF_DISLODGED_NM, color=STATE_COLORS["Partially_Displaced"], alpha=0.06, zorder=0)
    ax.axvspan(CUTOFF_DISLODGED_NM, xlim[1], color=STATE_COLORS["Dislodged"], alpha=0.06, zorder=0)
    ax.axvline(CUTOFF_CLOSED_NM, color="#333333", linestyle="--", linewidth=1.7, zorder=2)
    ax.axvline(CUTOFF_DISLODGED_NM, color="#333333", linestyle="--", linewidth=1.7, zorder=2)

    valid = np.isfinite(fes)
    ax.plot(xc[valid], fes[valid], color="#1B263B", linewidth=2.6, label="MD MSM FES", zorder=4)
    ax.fill_between(xc[valid], fes[valid], ylim[1], color="#415A77", alpha=0.10, zorder=1)
    ax.axhline(0.0, color="#999999", linewidth=0.9, zorder=1)

    y_tracks = {"af2": -0.35, "bioemu2": -0.68, "gibbs300": -1.01, "gibbs310": -1.34}
    rng = np.random.default_rng(42)
    for k in ensemble_order:
        r = ensembles[k]["rmsd_a9_core"]
        yj = y_tracks[k] + rng.uniform(-0.07, 0.07, size=len(r))
        ax.scatter(r, yj, **styles[k])

    ax.text(0.275, 9.55, "Closed", ha="center", va="top", fontsize=12.0, fontweight="bold", color=STATE_COLORS["Closed"])
    ax.text(0.775, 9.55, "Partially\nDisplaced", ha="center", va="top", fontsize=11.0, fontweight="bold", color="#A66A00")
    ax.text(3.65, 9.55, "Dislodged\n(Groove-Released)", ha="center", va="top", fontsize=12.0, fontweight="bold", color=STATE_COLORS["Dislodged"])

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_yticks([0, 2, 4, 6, 8])
    ax.set_xlabel(r"Core-Aligned $\alpha 9$ C$\alpha$ RMSD (nm)", fontsize=20)
    ax.set_ylabel("Free Energy / kT", fontsize=20)
    ax.grid(True, alpha=0.22, linestyle=":")
    ax.tick_params(axis="both", labelsize=15.5)

    leg = ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        fontsize=12.0,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
    )
    leg.set_zorder(10)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_lag_convergence(df_lag: pd.DataFrame, out_path: Path, dpi: int = 400) -> Path:
    """Plot 3D BAX MSM state population convergence across lag times (0.5-10 ns)."""
    configure_mpl(dpi=dpi)
    fig, ax = plt.subplots(figsize=(8.6, 5.2))

    for state in STATE_KEYS:
        ax.plot(
            df_lag["lag_ns"],
            df_lag[f"{state}_pct"],
            marker="o",
            linewidth=2.4,
            markersize=7.5,
            color=STATE_COLORS[state],
            label=state.replace("_", " "),
        )
    ax.plot(
        df_lag["lag_ns"],
        df_lag["Unlatched_pct"],
        marker="s",
        linewidth=2.2,
        linestyle="--",
        markersize=7.0,
        color=LATCH_COLORS["Unlatched"],
        label="Unlatched (Asp98–Ser184 ≥ 0.85 nm)",
    )

    ax.axvline(5.0, color="#555555", linestyle=":", linewidth=1.7, label="Selected lag (5 ns)")
    ax.set_xlabel("MSM Lag Time (ns)", fontsize=17)
    ax.set_ylabel("Equilibrium Population (%)", fontsize=17)
    ax.set_ylim(0, 74)
    ax.grid(True, alpha=0.28, linestyle="--")
    ax.tick_params(axis="both", labelsize=14)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        fontsize=11.5,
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
    parser = argparse.ArgumentParser(description="Human BAX alpha-9 movement generative AI vs. 3D MD-MSM benchmark")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--fig-dir", type=Path, default=Path(__file__).resolve().parent / "figures")
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--mirror-fig-dir", type=Path, default=None)
    parser.add_argument("--featurize-only", action="store_true")
    parser.add_argument("--use-cached-features", action="store_true")
    parser.add_argument("--n-clusters", type=int, default=100)
    parser.add_argument("--lagtime", type=int, default=50)
    parser.add_argument("--max-iter", type=int, default=100)
    args = parser.parse_args()

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    if args.use_cached_features:
        print("1. Loading cached BAX featurized ensembles from data/featurized_*.pkl...")
        ensembles = {}
        for key in ("af2", "bioemu2", "gibbs300", "gibbs310"):
            with open(args.data_dir / f"featurized_{key}.pkl", "rb") as f:
                ensembles[key] = pickle.load(f)
    else:
        print("1. Featurizing BAX ensembles (AF2 MSA subsampling, BioEmu-2, Gibbs 300 K, Gibbs 310 K)...")
        ensembles = featurize_and_save_ensembles(args.data_dir)
    if args.featurize_only:
        print("Featurization complete (--featurize-only).")
        return

    print(
        f"2. Loading 32-trajectory MD feature bundle and fitting 3D reversible MSM "
        f"(k={args.n_clusters}, lag={args.lagtime} frames = {args.lagtime * 0.1:.1f} ns)..."
    )
    npz = np.load(args.data_dir / "bax_md_32trajs_features.npz")
    feat = npz["features"].astype(np.float64)
    lengths = npz["lengths"]
    splits = np.cumsum(lengths)[:-1]
    trajs_full = np.split(feat, splits)
    # 3D MSM feature space: [rmsd_a9_core_ca_nm, a5_a9_com_nm, d_asp98_ser184_nm]
    trajs_3d = [t[:, [0, 2, 3]] for t in trajs_full]
    print(f"   Trajectories: {len(trajs_3d)} ({len(feat):,} frames, {len(feat) * 0.0001:.1f} us)")

    msm_res = build_reversible_msm(
        trajs_3d,
        n_clusters=args.n_clusters,
        lagtime=args.lagtime,
        max_iter=args.max_iter,
        fixed_seed=1,
        n_jobs=4,
    )
    weights = msm_res.weights
    active_frac = (weights > 0).mean() * 100.0
    print(
        f"   Active states: {msm_res.n_active_states}/{msm_res.n_clusters}, "
        f"connected frames: {active_frac:.1f}% ({len(weights):,} total)"
    )

    rmsd_md = feat[:, 0]
    gcom_md = feat[:, 2]
    latch_md = feat[:, 3]
    hel_md = feat[:, 6] * 100.0

    # 3. Lag-time convergence (0.5 - 10 ns)
    print("3. Computing 3D MSM lag-time convergence (0.5 to 10 ns)...")
    from deeptime.markov.msm import MaximumLikelihoodMSM  # noqa: E402

    lag_rows = []
    for lag in (5, 10, 20, 50, 100):
        m_lag = MaximumLikelihoodMSM(reversible=True, lagtime=lag).fit(msm_res.dtrajs).fetch_model()
        w_lag = np.concatenate(m_lag.compute_trajectory_weights(msm_res.dtrajs))
        w_lag = w_lag / w_lag.sum()
        p_s, p_l = compute_bax_populations(rmsd_md, latch_md, weights=w_lag)
        lag_rows.append({
            "lag_frames": lag,
            "lag_ns": lag * 0.1,
            "active_states": m_lag.n_states,
            **{f"{k}_pct": round(p_s[k] * 100.0, 2) for k in STATE_KEYS},
            "Latched_pct": round(p_l["Latched"] * 100.0, 2),
            "Unlatched_pct": round(p_l["Unlatched"] * 100.0, 2),
        })
    df_lag = pd.DataFrame(lag_rows)
    df_lag.to_csv(args.results_dir / "bax_msm_lag_convergence.csv", index=False)
    plot_lag_convergence(df_lag, args.fig_dir / "bax_lag_convergence.png")

    # 4. Quantitative population tables
    print("4. Computing 3-state alpha-9 dislodgement & 2-state Asp98-Ser184 latch populations...")
    ensemble_order = ["af2", "bioemu2", "gibbs300", "gibbs310"]
    display_names = {
        "af2":      f"AF2 subsampling (n = {len(ensembles['af2']['rmsd_a9_core'])})",
        "bioemu2":  f"BioEmu-2 (n = {len(ensembles['bioemu2']['rmsd_a9_core'])})",
        "gibbs300": f"Gibbs 300 K (n = {len(ensembles['gibbs300']['rmsd_a9_core'])})",
        "gibbs310": f"Gibbs 310 K (n = {len(ensembles['gibbs310']['rmsd_a9_core'])})",
    }

    pop_state: dict[str, dict[str, float]] = {}
    pop_latch: dict[str, dict[str, float]] = {}
    pop_rows = []
    for name, r_arr, g_arr, l_arr, h_arr, w_arr in [
        ("MD MSM", rmsd_md, gcom_md, latch_md, hel_md, weights),
        ("Unweighted MD", rmsd_md, gcom_md, latch_md, hel_md, None),
        *[
            (
                display_names[k],
                ensembles[k]["rmsd_a9_core"],
                ensembles[k]["groove_dist"],
                ensembles[k]["d_asp98_ser184"],
                ensembles[k]["helicity"] * 100.0,
                None,
            )
            for k in ensemble_order
        ],
    ]:
        ps, pl = compute_bax_populations(r_arr, l_arr, weights=w_arr)
        pop_state[name] = ps
        pop_latch[name] = pl
        if w_arr is None:
            h_mean = float(np.mean(h_arr))
        else:
            wn = w_arr / w_arr.sum()
            h_mean = float(np.sum(wn * h_arr))
        pop_rows.append({
            "Ensemble": name,
            "n_samples": len(r_arr),
            **{f"{s}_pct": round(ps[s] * 100.0, 2) for s in STATE_KEYS},
            "Latched_pct": round(pl["Latched"] * 100.0, 2),
            "Unlatched_pct": round(pl["Unlatched"] * 100.0, 2),
            "core_rmsd_min_nm": round(float(np.min(r_arr)), 3),
            "core_rmsd_max_nm": round(float(np.max(r_arr)), 3),
            "groove_com_min_nm": round(float(np.min(g_arr)), 3),
            "groove_com_max_nm": round(float(np.max(g_arr)), 3),
            "latch_min_nm": round(float(np.min(l_arr)), 3),
            "latch_max_nm": round(float(np.max(l_arr)), 3),
            "a9_helicity_mean_pct": round(h_mean, 1),
            "a9_helicity_min_pct": round(float(np.min(h_arr)), 1),
        })
    df_pop = pd.DataFrame(pop_rows)
    df_pop.to_csv(args.results_dir / "bax_state_populations.csv", index=False)

    # 5. Render all three MSM-reweighted 2D Free Energy Surfaces + 1D FES
    print("5. Computing MSM-reweighted 2D Free Energy Surfaces (Groove COM, Asp98-Ser184 Latch, Helicity)...")
    styles = {k: make_style(k, len(ensembles[k]["rmsd_a9_core"])) for k in ensemble_order}
    panel_tags = ["(A)", "(B)", "(C)", "(D)"]
    x_label = r"Core-Aligned $\alpha 9$ C$\alpha$ RMSD (nm)"
    x_lim = (0.0, 1.80)

    def _compute_fes_binned(x_arr: np.ndarray, y_arr: np.ndarray, w_arr: np.ndarray, xbins: np.ndarray, ybins: np.ndarray):
        hist, xe, ye = np.histogram2d(x_arr, y_arr, bins=[xbins, ybins], weights=w_arr)
        xc_l = 0.5 * (xe[:-1] + xe[1:])
        yc_l = 0.5 * (ye[:-1] + ye[1:])
        hist = hist.T
        pi = hist / hist.sum()
        f = np.full_like(pi, np.nan, dtype=np.float64)
        m = pi > 0
        f[m] = -np.log(pi[m])
        f[m] -= np.nanmin(f[m])
        return xc_l, yc_l, f

    # Keep only connected equilibrium frames (w > 0) for crisp 2D FES binning
    act = weights > 0
    rmsd_act, gcom_act, latch_act, hel_act, w_act = (
        rmsd_md[act], gcom_md[act], latch_md[act], hel_md[act], weights[act]
    )

    landscapes = [
        (
            "groove",
            gcom_act,
            "groove_dist",
            1.0,
            r"$\alpha 5$–$\alpha 9$ Groove COM Distance (nm)",
            (1.05, 2.45),
            (CUTOFF_CLOSED_NM, CUTOFF_DISLODGED_NM),
            (),
            np.linspace(0.05, 1.65, 80),
            np.linspace(1.10, 2.35, 80),
        ),
        (
            "latch",
            latch_act,
            "d_asp98_ser184",
            1.0,
            r"Asp98–Ser184 C$\alpha$ Latch Distance (nm)",
            (0.35, 2.25),
            (CUTOFF_CLOSED_NM, CUTOFF_DISLODGED_NM),
            (CUTOFF_LATCH_NM,),
            np.linspace(0.05, 1.65, 80),
            np.linspace(0.40, 2.15, 80),
        ),
        (
            "helicity",
            hel_act,
            "helicity",
            100.0,
            r"$\alpha 9$ Secondary Structure Helicity (%)",
            (25.0, 105.0),
            (CUTOFF_CLOSED_NM, CUTOFF_DISLODGED_NM),
            (),
            np.linspace(0.05, 1.65, 65),
            np.linspace(22.0, 102.5, 17),  # Matches discrete 22-residue DSSP steps without NaN striping
        ),
    ]

    for slug, y_md, y_key, y_scale, y_label, y_lim, vlines, hlines, xbins, ybins in landscapes:
        xc, yc, fes = _compute_fes_binned(rmsd_act, y_md, w_act, xbins, ybins)
        plot_combined_fes(
            xc, yc, fes,
            series=[(ensembles[k]["rmsd_a9_core"], ensembles[k][y_key] * y_scale, styles[k]) for k in ensemble_order],
            xlabel=x_label, ylabel=y_label, xlim=x_lim, ylim=y_lim,
            out_path=args.fig_dir / f"bax_a9_{slug}_fes_combined.png",
            vlines=vlines, hlines=hlines,
        )
        plot_2x2_fes_panels(
            xc, yc, fes,
            panel_specs=[
                {
                    "x": ensembles[k]["rmsd_a9_core"],
                    "y": ensembles[k][y_key] * y_scale,
                    "style": {mk: mv for mk, mv in styles[k].items() if mk != "label"},
                    "title": f"{tag}  {display_names[k]}",
                }
                for tag, k in zip(panel_tags, ensemble_order)
            ],
            xlabel=x_label, ylabel=y_label, xlim=x_lim, ylim=y_lim,
            out_path=args.fig_dir / f"bax_a9_{slug}_fes_panels.png",
            vlines=vlines, hlines=hlines,
        )
        for k in ensemble_order:
            plot_single_fes(
                xc, yc, fes,
                ensembles[k]["rmsd_a9_core"], ensembles[k][y_key] * y_scale, styles[k],
                x_label, y_label, x_lim, y_lim,
                args.fig_dir / f"bax_a9_{slug}_fes_{k}.png",
                vlines=vlines, hlines=hlines,
            )

    # Also keep updated 1D FES on core-aligned RMSD
    plot_1d_fes_combined(rmsd_md, weights, ensembles, styles, ensemble_order, args.fig_dir / "bax_a9_fes_1d_combined.png")

    # 6. Pie charts: 3-state alpha-9 dislodgement & 2-state Asp98-Ser184 latch
    print("6. Generating 3-state alpha-9 dislodgement & 2-state Asp98-Ser184 latch pie charts...")
    pie_order = [
        ("md_msm", "MD MSM"),
        ("md_unweighted", "Unweighted MD"),
        *[(k, display_names[k]) for k in ensemble_order],
    ]
    for slug, title in pie_order:
        plot_standalone_pie(
            title=title,
            probs=pop_state[title],
            state_keys=STATE_KEYS,
            state_labels=STATE_LABELS,
            state_colors=STATE_COLORS,
            text_colors=TEXT_COLORS,
            out_path=args.fig_dir / f"pie_bax_{slug}.png",
        )
        plot_standalone_pie(
            title=title,
            probs=pop_latch[title],
            state_keys=LATCH_KEYS,
            state_labels=LATCH_LABELS,
            state_colors=LATCH_COLORS,
            text_colors=LATCH_TEXT_COLORS,
            out_path=args.fig_dir / f"pie_bax_latch_{slug}.png",
        )

    plot_standalone_legend(
        state_keys=STATE_KEYS,
        state_desc=STATE_DESC_FULL,
        state_colors=STATE_COLORS,
        title=r"Human BAX $\alpha 9$-Helix Conformational States (Core-Aligned C$\alpha$ RMSD, Residues 170–191)",
        out_path=args.fig_dir / "pie_bax_legend.png",
    )
    plot_standalone_legend(
        state_keys=LATCH_KEYS,
        state_desc=LATCH_DESC_FULL,
        state_colors=LATCH_COLORS,
        title=r"Human BAX Regulatory Latch States (Asp98–Ser184 C$\alpha$ Distance)",
        out_path=args.fig_dir / "pie_bax_latch_legend.png",
    )

    summary_names = ["MD MSM"] + [display_names[k] for k in ensemble_order]
    plot_multipanel_pie(
        ensembles=[(t, pop_state[t]) for t in summary_names],
        state_keys=STATE_KEYS,
        state_labels=STATE_LABELS,
        state_desc_compact=STATE_DESC_COMPACT,
        state_colors=STATE_COLORS,
        text_colors=TEXT_COLORS,
        suptitle=r"Human BAX — $\alpha 9$-Helix Dislodgement State Populations (3D MD-MSM)",
        legend_title=r"BAX $\alpha 9$ State Definitions",
        legend_note=f"MD MSM weighted by reversible 3D MSM stationary\ndistribution (k = {args.n_clusters}, lag = {args.lagtime * 0.1:.0f} ns, 32 trajs).",
        out_path=args.fig_dir / "pie_bax_summary.png",
    )
    plot_multipanel_pie(
        ensembles=[(t, pop_latch[t]) for t in summary_names],
        state_keys=LATCH_KEYS,
        state_labels=LATCH_LABELS,
        state_desc_compact=LATCH_DESC_COMPACT,
        state_colors=LATCH_COLORS,
        text_colors=LATCH_TEXT_COLORS,
        suptitle=r"Human BAX — Regulatory Asp98–Ser184 Latch Populations (3D MD-MSM)",
        legend_title=r"Asp98–Ser184 Latch States",
        legend_note=f"MD MSM weighted by reversible 3D MSM stationary\ndistribution (k = {args.n_clusters}, lag = {args.lagtime * 0.1:.0f} ns, 32 trajs).",
        out_path=args.fig_dir / "pie_bax_latch_summary.png",
    )

    # Remove superseded 1D-only legacy PNGs if present
    for obsolete in (
        "bax_a9_fes_1d_panels.png",
        "bax_a9_fes_af2.png",
        "bax_a9_fes_bioemu2.png",
        "bax_a9_fes_gibbs300.png",
        "bax_a9_fes_gibbs310.png",
        "bax_a9_structural_comparison.png",
    ):
        for target_dir in (args.fig_dir, args.mirror_fig_dir):
            if target_dir is not None and (target_dir / obsolete).exists():
                (target_dir / obsolete).unlink()

    if args.mirror_fig_dir is not None:
        args.mirror_fig_dir.mkdir(parents=True, exist_ok=True)
        for p in args.fig_dir.glob("*.png"):
            shutil.copy2(p, args.mirror_fig_dir / p.name)
        print(f"   Mirrored {len(list(args.fig_dir.glob('*.png')))} PNGs to {args.mirror_fig_dir}")

    print("\n=== Human BAX 32-Traj 3D MSM State Populations (%) ===")
    print(df_pop.to_string(index=False))
    print("\n=== Human BAX 3D MSM Lag-Time Convergence (k=100) ===")
    print(df_lag.to_string(index=False))
    print(f"\nDone! Figures -> {args.fig_dir}\nResults -> {args.results_dir}")


if __name__ == "__main__":
    main()
