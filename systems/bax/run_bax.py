#!/usr/bin/env python3
"""Reproducible Human BAX alpha-9 helix dislodgement pipeline (msmneo / deeptime / MDTraj).

Builds a reversible 1D Markov State Model on 31 AF2-seeded explicit-solvent MD trajectories
(31 x 5,000 frames = 155,000 frames at dt = 100 ps = 15.5 us aggregate; K-means++ k = 50,
reversible ML-MSM lag = 50 frames = 5.0 ns, 50/50 active states) along the C-terminal
alpha-9 helix backbone RMSD (residues 170-191, backbone-aligned to the closed BC-groove
reference `prot1.pdb`, zero residue offset on full-length 192-residue human BAX).

Compares AI-augmented MD-MSM against AF2 MSA subsampling (n = 32), BioEmu-2 (n = 200),
Gibbs 300 K (n = 100), and Gibbs 310 K (n = 100) across:
  1. 1D MSM-reweighted Free Energy Surface F(RMSD_a9) in kT with exact free-energy
     barrier cutoffs:
       - Closed (groove-seated):       RMSD_a9 < 0.48 nm
       - Partially Displaced (tilted): 0.48 nm <= RMSD_a9 < 0.80 nm
       - Dislodged (groove-released):  RMSD_a9 >= 0.80 nm
  2. Structural coupling of alpha-9 RMSD with hydrophobic groove distance
     (alpha-5 core [108-127] COM -- alpha-9 [170-191] COM) and alpha-9 DSSP helicity.
  3. 3-state conformational population pie charts (independent + combined + SI unweighted MD).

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
    plot_multipanel_pie,
    plot_standalone_legend,
    plot_standalone_pie,
)
from msmneo_bench.plotting import configure_mpl  # noqa: E402

# -----------------------------------------------------------------------------
# Human BAX Residue Definitions (full-length 192 residues; zero offset)
#   Core alpha-5 helix:   residues 108-127 (0-based resid 107..126)
#   C-terminal alpha-9:   residues 170-191 (0-based resid 169..190)
# -----------------------------------------------------------------------------
CUTOFF_CLOSED_NM = 0.48
CUTOFF_DISLODGED_NM = 0.80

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
    "Closed":              r"Closed (groove-seated): $\mathrm{RMSD}_{\alpha 9} < 0.48\ \mathrm{nm}$",
    "Partially_Displaced": r"Partially Displaced (rim-tilted): $0.48 \leq \mathrm{RMSD}_{\alpha 9} < 0.80\ \mathrm{nm}$",
    "Dislodged":           r"Dislodged (groove-released): $\mathrm{RMSD}_{\alpha 9} \geq 0.80\ \mathrm{nm}$",
}

STATE_DESC_COMPACT = {
    "Closed":              r"Closed ($\mathrm{RMSD}_{\alpha 9} < 0.48\ \mathrm{nm}$)",
    "Partially_Displaced": r"Partially Displaced ($0.48\text{–}0.80\ \mathrm{nm}$)",
    "Dislodged":           r"Dislodged ($\mathrm{RMSD}_{\alpha 9} \geq 0.80\ \mathrm{nm}$)",
}

STATE_COLORS = {
    "Closed":              "#0173B2",  # rich blue
    "Partially_Displaced": "#DE8F05",  # warm amber
    "Dislodged":           "#029E73",  # bluish green
}

TEXT_COLORS = {
    "Closed":              "white",
    "Partially_Displaced": "#111111",
    "Dislodged":           "white",
}


def make_style(key: str, n: int) -> dict:
    """Consistent scatter / distribution styling across BAX figures."""
    base = {
        "af2":      dict(color="#1A1A1A", marker="o", s=54, edgecolor="white", linewidth=0.70, alpha=0.90, zorder=7),
        "bioemu2":  dict(color="#E6194B", marker="D", s=40, edgecolor="black", linewidth=0.50, alpha=0.80, zorder=6),
        "gibbs300": dict(color="#FF8C00", marker="s", s=40, edgecolor="black", linewidth=0.50, alpha=0.80, zorder=5),
        "gibbs310": dict(color="#00CED1", marker="v", s=46, edgecolor="black", linewidth=0.50, alpha=0.80, zorder=5),
    }[key]
    names = {
        "af2":      f"AF2 subsampling (n={n})",
        "bioemu2":  f"BioEmu-2 (n={n})",
        "gibbs300": f"Gibbs 300 K (n={n})",
        "gibbs310": f"Gibbs 310 K (n={n})",
    }
    return {**base, "label": names[key]}


def extract_bax_features(traj: md.Trajectory, ref_frame: md.Trajectory) -> dict[str, np.ndarray]:
    """Compute alpha-9 backbone RMSD (all-BB aligned & core-aligned), alpha5-alpha9 COM distance, and alpha-9 helicity."""
    top = traj.topology
    rtop = ref_frame.topology
    if traj.n_residues != 192:
        raise ValueError(f"Expected 192-residue full-length human BAX, got {traj.n_residues}")

    all_bb = top.select("backbone")
    ref_all_bb = rtop.select("backbone")
    core_ca = top.select("name CA and resid 15 to 164")
    ref_core_ca = rtop.select("name CA and resid 15 to 164")
    a9_bb = top.select("backbone and resid 169 to 190")
    ref_a9_bb = rtop.select("backbone and resid 169 to 190")
    a9_ca = top.select("name CA and resid 169 to 190")
    ref_a9_ca = rtop.select("name CA and resid 169 to 190")
    a5_ca = top.select("name CA and resid 107 to 126")

    # Verify 1:1 residue/atom correspondence between traj and reference
    assert len(all_bb) == len(ref_all_bb) and len(a9_bb) == len(ref_a9_bb)

    # 1. All-backbone-aligned alpha-9 (170-191) backbone RMSD (matches gmx rms in rms-a9.xvg, r=0.984)
    al_all = traj.slice(slice(None), copy=True).superpose(
        ref_frame, atom_indices=all_bb, ref_atom_indices=ref_all_bb
    )
    diff_all = al_all.xyz[:, a9_bb, :] - ref_frame.xyz[0, ref_a9_bb, :]
    rmsd_a9_bb = np.sqrt(np.mean(np.sum(diff_all ** 2, axis=2), axis=1))

    # 2. Core-aligned (alpha1-alpha8 CA) alpha-9 CA RMSD
    al_core = traj.slice(slice(None), copy=True).superpose(
        ref_frame, atom_indices=core_ca, ref_atom_indices=ref_core_ca
    )
    diff_core = al_core.xyz[:, a9_ca, :] - ref_frame.xyz[0, ref_a9_ca, :]
    rmsd_a9_core = np.sqrt(np.mean(np.sum(diff_core ** 2, axis=2), axis=1))

    # 3. Groove distance: alpha-5 core COM to alpha-9 helix COM (nm)
    c_a5 = traj.xyz[:, a5_ca, :].mean(axis=1)
    c_a9 = traj.xyz[:, a9_ca, :].mean(axis=1)
    groove_dist = np.linalg.norm(c_a9 - c_a5, axis=1)

    # 4. Alpha-9 DSSP helicity fraction (residues 170-191)
    dssp = md.compute_dssp(traj)[:, 169:191]
    helicity = (dssp == "H").mean(axis=1)

    return {
        "rmsd_a9": rmsd_a9_bb.astype(np.float64),
        "rmsd_a9_core": rmsd_a9_core.astype(np.float64),
        "groove_dist": groove_dist.astype(np.float64),
        "helicity": helicity.astype(np.float64),
    }


def _save_ensemble_table(data_dir: Path, key: str, feats: dict[str, np.ndarray]) -> None:
    df = pd.DataFrame({
        "frame": np.arange(len(feats["rmsd_a9"])),
        "rmsd_a9_bb_nm": feats["rmsd_a9"],
        "rmsd_a9_core_ca_nm": feats["rmsd_a9_core"],
        "a5_a9_com_nm": feats["groove_dist"],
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
    ref_frame = af_traj[0]  # prot1.pdb: closed BC-groove reference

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


def load_md_rms_trajs(xvg_path: Path) -> tuple[list[np.ndarray], np.ndarray]:
    """Load rms-a9.xvg and split into 31 individual 500 ns trajectories (5,000 frames each)."""
    arr = np.loadtxt(xvg_path, comments=("#", "@"))
    times, rms = arr[:, 0], arr[:, 1].astype(np.float64)
    resets = np.where(np.diff(times) < 0)[0] + 1
    starts = np.concatenate([[0], resets])
    ends = np.concatenate([resets, [len(times)]])
    trajs = [rms[s:e, None] for s, e in zip(starts, ends)]
    return trajs, rms


def compute_state_populations(
    rmsd: np.ndarray,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute normalized 3-state BAX alpha-9 populations."""
    if weights is None:
        w = np.ones(len(rmsd), dtype=np.float64) / len(rmsd)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum()
    masks = {
        "Closed":              rmsd < CUTOFF_CLOSED_NM,
        "Partially_Displaced": (rmsd >= CUTOFF_CLOSED_NM) & (rmsd < CUTOFF_DISLODGED_NM),
        "Dislodged":           rmsd >= CUTOFF_DISLODGED_NM,
    }
    raw = {k: float(w[m].sum()) for k, m in masks.items()}
    total = sum(raw.values())
    return {k: v / total for k, v in raw.items()}


def compute_fes_1d(
    x: np.ndarray,
    weights: np.ndarray | None = None,
    bins: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 1D free energy profile F(x) = -ln P(x) in kT shifted to min F = 0."""
    if bins is None:
        bins = np.linspace(0.10, 3.20, 125)
    hist, edges = np.histogram(x, bins=bins, weights=weights)
    xc = 0.5 * (edges[:-1] + edges[1:])
    fes = np.full_like(xc, np.nan, dtype=np.float64)
    mask = hist > 0
    pi = hist[mask] / hist[mask].sum()
    fes[mask] = -np.log(pi)
    fes[mask] -= np.nanmin(fes[mask])
    return xc, fes


def _decorate_1d_fes(ax: plt.Axes, xc: np.ndarray, fes: np.ndarray, xlim: tuple[float, float], ylim: tuple[float, float]) -> None:
    """Render shaded conformational regions, barrier cutoffs, and MD-MSM 1D FES curve."""
    ax.axvspan(xlim[0], CUTOFF_CLOSED_NM, color=STATE_COLORS["Closed"], alpha=0.06, zorder=0)
    ax.axvspan(CUTOFF_CLOSED_NM, CUTOFF_DISLODGED_NM, color=STATE_COLORS["Partially_Displaced"], alpha=0.06, zorder=0)
    ax.axvspan(CUTOFF_DISLODGED_NM, xlim[1], color=STATE_COLORS["Dislodged"], alpha=0.06, zorder=0)

    ax.axvline(CUTOFF_CLOSED_NM, color="#333333", linestyle="--", linewidth=1.7, zorder=2)
    ax.axvline(CUTOFF_DISLODGED_NM, color="#333333", linestyle="--", linewidth=1.7, zorder=2)

    valid = np.isfinite(fes)
    ax.plot(xc[valid], fes[valid], color="#1B263B", linewidth=2.6, label="MD MSM FES", zorder=4)
    ax.fill_between(xc[valid], fes[valid], ylim[1], color="#415A77", alpha=0.10, zorder=1)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(True, alpha=0.22, linestyle=":")


def plot_1d_fes_combined(
    xc: np.ndarray,
    fes: np.ndarray,
    ensembles: dict[str, dict[str, np.ndarray]],
    styles: dict[str, dict],
    ensemble_order: list[str],
    out_path: Path,
    dpi: int = 400,
) -> Path:
    """Combined 1D MSM-reweighted FES with ensemble projections (full range 0-3.2 nm)."""
    configure_mpl(dpi=dpi)
    fig, ax = plt.subplots(figsize=(10.4, 6.2))
    xlim = (0.0, 3.25)
    ylim = (-1.6, 9.8)
    _decorate_1d_fes(ax, xc, fes, xlim, ylim)

    # Interpolate F(x) for ensemble points (or place in clean horizontal strip tracks at bottom)
    y_tracks = {"af2": -0.35, "bioemu2": -0.68, "gibbs300": -1.01, "gibbs310": -1.34}
    rng = np.random.default_rng(42)
    for k in ensemble_order:
        r = ensembles[k]["rmsd_a9"]
        yj = y_tracks[k] + rng.uniform(-0.07, 0.07, size=len(r))
        ax.scatter(r, yj, **styles[k])

    ax.axhline(0.0, color="#999999", linewidth=0.9, linestyle="-", zorder=1)
    ax.text(0.24, 9.15, "Closed", ha="center", va="top", fontsize=12.5, fontweight="bold", color=STATE_COLORS["Closed"])
    ax.text(0.64, 9.15, "Partially\nDisplaced", ha="center", va="top", fontsize=11.5, fontweight="bold", color="#A66A00")
    ax.text(2.62, 9.15, "Dislodged\n(Groove-Released)", ha="center", va="top", fontsize=12.5, fontweight="bold", color=STATE_COLORS["Dislodged"])

    ax.set_xlabel(r"$\alpha 9$-Helix Backbone RMSD (nm)", fontsize=20)
    ax.set_ylabel("Free Energy / kT", fontsize=20)
    ax.set_yticks([0, 2, 4, 6, 8])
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
        markerscale=1.05,
    )
    leg.set_zorder(10)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_1d_fes_panels(
    xc: np.ndarray,
    fes: np.ndarray,
    ensembles: dict[str, dict[str, np.ndarray]],
    styles: dict[str, dict],
    display_names: dict[str, str],
    ensemble_order: list[str],
    out_path: Path,
    dpi: int = 400,
) -> Path:
    """2x2 comparison panels: MD-MSM 1D FES (left axis) + ensemble probability histogram (right axis)."""
    configure_mpl(dpi=dpi)
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.4), sharex=True, sharey=True)
    tags = ["(A)", "(B)", "(C)", "(D)"]
    xlim = (0.0, 3.25)
    ylim = (-0.5, 9.8)
    hist_bins = np.linspace(0.0, 3.20, 49)

    for idx, (ax, tag, k) in enumerate(zip(axes.flat, tags, ensemble_order)):
        _decorate_1d_fes(ax, xc, fes, xlim, ylim)
        r = ensembles[k]["rmsd_a9"]
        col = styles[k]["color"]

        ax2 = ax.twinx()
        ax2.hist(
            r,
            bins=hist_bins,
            density=True,
            color=col,
            alpha=0.35,
            edgecolor=col,
            linewidth=1.1,
            zorder=2,
        )
        ax2.set_ylim(0, max(5.5, ax2.get_ylim()[1] * 1.15))
        if idx % 2 == 1:
            ax2.set_ylabel("Ensemble Density (nm⁻¹)", fontsize=14, color="#444444")
        else:
            ax2.set_yticklabels([])
        ax2.tick_params(axis="y", labelsize=12, colors="#555555")

        # Rug strip at y = -0.25 on left axis
        ax.scatter(
            r,
            np.full_like(r, -0.22),
            color=col,
            marker=styles[k]["marker"],
            s=28,
            edgecolor="black" if k != "af2" else "white",
            linewidth=0.45,
            alpha=0.85,
            zorder=6,
        )
        ax.set_title(f"{tag}  {display_names[k]}", fontsize=15.5, fontweight="bold", pad=8)
        ax.set_yticks([0, 2, 4, 6, 8])
        ax.tick_params(axis="both", labelsize=13.5)
        if idx >= 2:
            ax.set_xlabel(r"$\alpha 9$-Helix Backbone RMSD (nm)", fontsize=16.5)
        if idx % 2 == 0:
            ax.set_ylabel("Free Energy / kT", fontsize=16.5)

    fig.tight_layout(w_pad=1.6, h_pad=1.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_single_1d_fes(
    xc: np.ndarray,
    fes: np.ndarray,
    r: np.ndarray,
    style: dict,
    out_path: Path,
    dpi: int = 400,
) -> Path:
    """Clean standalone 1D MD-MSM FES + single-ensemble density & rug overlay (no header/inset)."""
    configure_mpl(dpi=dpi)
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    xlim = (0.0, 3.25)
    ylim = (-0.5, 9.8)
    _decorate_1d_fes(ax, xc, fes, xlim, ylim)

    col = style["color"]
    ax2 = ax.twinx()
    ax2.hist(
        r,
        bins=np.linspace(0.0, 3.20, 49),
        density=True,
        color=col,
        alpha=0.35,
        edgecolor=col,
        linewidth=1.2,
        zorder=2,
    )
    ax2.set_ylim(0, max(5.5, ax2.get_ylim()[1] * 1.15))
    ax2.set_ylabel("Ensemble Density (nm⁻¹)", fontsize=16, color="#444444")
    ax2.tick_params(axis="y", labelsize=14, colors="#555555")

    ax.scatter(
        r,
        np.full_like(r, -0.22),
        color=col,
        marker=style["marker"],
        s=36,
        edgecolor=style["edgecolor"],
        linewidth=style["linewidth"],
        alpha=0.88,
        label=style["label"],
        zorder=6,
    )

    ax.set_xlabel(r"$\alpha 9$-Helix Backbone RMSD (nm)", fontsize=20)
    ax.set_ylabel("Free Energy / kT", fontsize=20)
    ax.set_yticks([0, 2, 4, 6, 8])
    ax.tick_params(axis="both", labelsize=15.5)

    leg = ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        fontsize=13.0,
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


def plot_structural_coupling(
    ensembles: dict[str, dict[str, np.ndarray]],
    styles: dict[str, dict],
    ensemble_order: list[str],
    out_path: Path,
    dpi: int = 400,
) -> Path:
    """2-panel structural comparison: a9 RMSD vs a5-a9 groove COM distance & a9 helicity."""
    configure_mpl(dpi=dpi)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.8))

    for ax in (ax1, ax2):
        ax.axvline(CUTOFF_CLOSED_NM, color="#444444", linestyle="--", linewidth=1.6, zorder=2)
        ax.axvline(CUTOFF_DISLODGED_NM, color="#444444", linestyle="--", linewidth=1.6, zorder=2)
        ax.grid(True, alpha=0.25, linestyle=":")

    for k in ensemble_order:
        ax1.scatter(ensembles[k]["rmsd_a9"], ensembles[k]["groove_dist"], **styles[k])
        ax2.scatter(
            ensembles[k]["rmsd_a9"],
            ensembles[k]["helicity"] * 100.0,
            **{mk: mv for mk, mv in styles[k].items() if mk != "label"},
        )

    ax1.set_xlabel(r"$\alpha 9$-Helix Backbone RMSD (nm)", fontsize=18)
    ax1.set_ylabel(r"$\alpha 5$–$\alpha 9$ Groove COM Distance (nm)", fontsize=18)
    ax1.set_xlim(-0.05, 3.05)
    ax1.set_ylim(1.05, 2.95)
    ax1.set_title("(A) Groove Displacement vs. Helix Release", fontsize=15.5, fontweight="bold", pad=10)
    ax1.tick_params(axis="both", labelsize=14)

    ax2.set_xlabel(r"$\alpha 9$-Helix Backbone RMSD (nm)", fontsize=18)
    ax2.set_ylabel(r"$\alpha 9$ Secondary Structure Helicity (%)", fontsize=18)
    ax2.set_xlim(-0.05, 3.05)
    ax2.set_ylim(35, 105)
    ax2.set_title("(B) Rigid-Body Release vs. Partial Fraying", fontsize=15.5, fontweight="bold", pad=10)
    ax2.tick_params(axis="both", labelsize=14)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.00),
        ncol=4,
        fontsize=12.5,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        markerscale=1.1,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_lag_convergence(df_lag: pd.DataFrame, out_path: Path, dpi: int = 400) -> Path:
    """Plot 1D BAX MSM state population convergence across lag times (0.5-10 ns)."""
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

    ax.axvline(5.0, color="#555555", linestyle=":", linewidth=1.7, label="Selected lag (5 ns)")
    ax.set_xlabel("MSM Lag Time (ns)", fontsize=17)
    ax.set_ylabel("Equilibrium Population (%)", fontsize=17)
    ax.set_ylim(0, 78)
    ax.grid(True, alpha=0.28, linestyle="--")
    ax.tick_params(axis="both", labelsize=14)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        fontsize=12.5,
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
    parser = argparse.ArgumentParser(description="Human BAX alpha-9 movement generative AI vs. MD-MSM benchmark")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--fig-dir", type=Path, default=Path(__file__).resolve().parent / "figures")
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--mirror-fig-dir", type=Path, default=None)
    parser.add_argument("--featurize-only", action="store_true")
    parser.add_argument("--use-cached-features", action="store_true")
    parser.add_argument("--n-clusters", type=int, default=50)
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
        f"2. Loading rms-a9.xvg and fitting reversible 1D MSM "
        f"(k={args.n_clusters}, lag={args.lagtime} frames = {args.lagtime * 0.1:.1f} ns)..."
    )
    trajs, rms_md = load_md_rms_trajs(args.data_dir / "rms-a9.xvg")
    print(f"   Trajectories: {len(trajs)} ({len(rms_md):,} frames, {len(rms_md) * 0.0001:.1f} us)")

    msm_res = build_reversible_msm(
        trajs,
        n_clusters=args.n_clusters,
        lagtime=args.lagtime,
        max_iter=args.max_iter,
        fixed_seed=1,
        n_jobs=4,
    )
    print(f"   Active states: {msm_res.n_active_states}/{msm_res.n_clusters}, total frames: {len(msm_res.weights):,}")
    weights = msm_res.weights

    # 3. Lag-time convergence (0.5 - 10 ns)
    print("3. Computing 1D MSM lag-time convergence (0.5 to 10 ns)...")
    from deeptime.markov.msm import MaximumLikelihoodMSM  # noqa: E402

    lag_rows = []
    for lag in (5, 10, 20, 50, 100):
        m_lag = MaximumLikelihoodMSM(reversible=True, lagtime=lag).fit(msm_res.dtrajs).fetch_model()
        w_lag = np.concatenate(m_lag.compute_trajectory_weights(msm_res.dtrajs))
        w_lag = w_lag / w_lag.sum()
        p_lag = compute_state_populations(rms_md, weights=w_lag)
        lag_rows.append({
            "lag_frames": lag,
            "lag_ns": lag * 0.1,
            "active_states": m_lag.n_states,
            **{f"{k}_pct": round(p_lag[k] * 100.0, 2) for k in STATE_KEYS},
        })
    df_lag = pd.DataFrame(lag_rows)
    df_lag.to_csv(args.results_dir / "bax_msm_lag_convergence.csv", index=False)
    plot_lag_convergence(df_lag, args.fig_dir / "bax_lag_convergence.png")

    # 4. Population & summary tables
    print("4. Computing 3-state alpha-9 populations and structural summary tables...")
    ensemble_order = ["af2", "bioemu2", "gibbs300", "gibbs310"]
    display_names = {
        "af2":      f"AF2 subsampling (n = {len(ensembles['af2']['rmsd_a9'])})",
        "bioemu2":  f"BioEmu-2 (n = {len(ensembles['bioemu2']['rmsd_a9'])})",
        "gibbs300": f"Gibbs 300 K (n = {len(ensembles['gibbs300']['rmsd_a9'])})",
        "gibbs310": f"Gibbs 310 K (n = {len(ensembles['gibbs310']['rmsd_a9'])})",
    }

    pop_map: dict[str, dict[str, float]] = {}
    pop_rows = []
    for name, r_arr, w_arr, g_arr, h_arr in [
        ("MD MSM", rms_md, weights, None, None),
        ("Unweighted MD", rms_md, None, None, None),
        *[
            (
                display_names[k],
                ensembles[k]["rmsd_a9"],
                None,
                ensembles[k]["groove_dist"],
                ensembles[k]["helicity"],
            )
            for k in ensemble_order
        ],
    ]:
        p = compute_state_populations(r_arr, weights=w_arr)
        pop_map[name] = p
        pop_rows.append({
            "Ensemble": name,
            "n_samples": len(r_arr),
            **{f"{s}_pct": round(p[s] * 100.0, 2) for s in STATE_KEYS},
            "rmsd_min_nm": round(float(np.min(r_arr)), 3),
            "rmsd_median_nm": round(float(np.median(r_arr)), 3),
            "rmsd_p90_nm": round(float(np.percentile(r_arr, 90)), 3),
            "rmsd_max_nm": round(float(np.max(r_arr)), 3),
            "groove_com_min_nm": round(float(np.min(g_arr)), 3) if g_arr is not None else np.nan,
            "groove_com_max_nm": round(float(np.max(g_arr)), 3) if g_arr is not None else np.nan,
            "a9_helicity_mean_pct": round(float(np.mean(h_arr) * 100.0), 1) if h_arr is not None else np.nan,
            "a9_helicity_min_pct": round(float(np.min(h_arr) * 100.0), 1) if h_arr is not None else np.nan,
        })
    df_pop = pd.DataFrame(pop_rows)
    df_pop.to_csv(args.results_dir / "bax_state_populations.csv", index=False)

    # 5. 1D FES & structural coupling figures
    print("5. Generating 1D MSM-reweighted FES and alpha-9 structural comparison figures...")
    xc, fes = compute_fes_1d(rms_md, weights=weights)
    styles = {k: make_style(k, len(ensembles[k]["rmsd_a9"])) for k in ensemble_order}

    plot_1d_fes_combined(xc, fes, ensembles, styles, ensemble_order, args.fig_dir / "bax_a9_fes_1d_combined.png")
    plot_1d_fes_panels(xc, fes, ensembles, styles, display_names, ensemble_order, args.fig_dir / "bax_a9_fes_1d_panels.png")
    for k in ensemble_order:
        plot_single_1d_fes(xc, fes, ensembles[k]["rmsd_a9"], styles[k], args.fig_dir / f"bax_a9_fes_{k}.png")

    plot_structural_coupling(ensembles, styles, ensemble_order, args.fig_dir / "bax_a9_structural_comparison.png")

    # 6. 3-State Pie Charts (independent + legend + combined summary + SI unweighted MD)
    print("6. Generating 3-state BAX alpha-9 pie charts...")
    pie_order = [
        ("md_msm", "MD MSM"),
        ("md_unweighted", "Unweighted MD"),
        *[(k, display_names[k]) for k in ensemble_order],
    ]
    for slug, title in pie_order:
        plot_standalone_pie(
            title=title,
            probs=pop_map[title],
            state_keys=STATE_KEYS,
            state_labels=STATE_LABELS,
            state_colors=STATE_COLORS,
            text_colors=TEXT_COLORS,
            out_path=args.fig_dir / f"pie_bax_{slug}.png",
        )

    plot_standalone_legend(
        state_keys=STATE_KEYS,
        state_desc=STATE_DESC_FULL,
        state_colors=STATE_COLORS,
        title=r"Human BAX $\alpha 9$-Helix Conformational States (Backbone RMSD, Residues 170–191)",
        out_path=args.fig_dir / "pie_bax_legend.png",
    )

    summary_names = ["MD MSM"] + [display_names[k] for k in ensemble_order]
    plot_multipanel_pie(
        ensembles=[(t, pop_map[t]) for t in summary_names],
        state_keys=STATE_KEYS,
        state_labels=STATE_LABELS,
        state_desc_compact=STATE_DESC_COMPACT,
        state_colors=STATE_COLORS,
        text_colors=TEXT_COLORS,
        suptitle=r"Human BAX — $\alpha 9$-Helix Dislodgement State Populations",
        legend_title=r"BAX $\alpha 9$ State Definitions",
        legend_note=f"MD MSM weighted by reversible 1D MSM stationary\ndistribution (k = {args.n_clusters}, lag = {args.lagtime * 0.1:.0f} ns).",
        out_path=args.fig_dir / "pie_bax_summary.png",
    )

    if args.mirror_fig_dir is not None:
        args.mirror_fig_dir.mkdir(parents=True, exist_ok=True)
        for p in args.fig_dir.glob("*.png"):
            shutil.copy2(p, args.mirror_fig_dir / p.name)
        print(f"   Mirrored {len(list(args.fig_dir.glob('*.png')))} PNGs to {args.mirror_fig_dir}")

    print("\n=== Human BAX alpha-9 State Populations (%) ===")
    print(df_pop.to_string(index=False))
    print("\n=== Human BAX 1D MSM Lag-Time Convergence (k=50) ===")
    print(df_lag.to_string(index=False))
    print(f"\nDone! Figures -> {args.fig_dir}\nResults -> {args.results_dir}")


if __name__ == "__main__":
    main()
