#!/usr/bin/env python3
"""Reproducible Plasmepsin-II analysis pipeline (msmneo / MSMBuilder Neo + deeptime + MDTraj).

Compares AI-augmented MD-MSM (320 adaptive MD trajectories, stride=20 -> 1,600,320 frames;
Trp43 sin/cos chi1, chi2 features; k=100, lag=500 frames = 10 ns, 6-state PCCA+)
against experimental crystal references (1LF4 closed apo, 2BJU open cryptic pocket,
4Z22 holo Flip-2), AF2 subsampling (n=80), BioEmu-2 (n=200), and Gibbs (300 K & 310 K,
n=100 each) across two key conformational landscapes:
  1. Cryptic pocket opening: Trp43 chi1 vs. Trp43 chi2 (radian)
  2. Flap opening & gatekeeper Tyr79: Tyr79 chi1 (radian) vs. DIST2 (Asp36 CA -- Val80 CA, nm)
  3. Cryptic pocket vs. flap coupling: Trp43 chi1 (radian) vs. DIST2 (nm)

Residue numbering note:
  Construct / PDB numbering used in prot.pdb, COLVARs, and mmCIFs is shifted +2 relative
  to mature Plasmepsin-II numbering:
    - Asp36 (construct, 0-based resid 35) = Asp34 (mature)
    - Trp43 (construct, 0-based resid 42) = Trp41 (mature)
    - Tyr79 (construct, 0-based resid 78) = Tyr77 (mature)
    - Val80 (construct, 0-based resid 79) = Val78 (mature)

Usage (in msmneo environment):
    python systems/plasmepsin2/run_plasmepsin2.py
    python systems/plasmepsin2/run_plasmepsin2.py --featurize-only
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.ticker import MultipleLocator
import mdtraj as md
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from msmneo_bench import (  # noqa: E402
    assign_points_to_pcca,
    build_reversible_msm,
    compute_fes_2d,
    compute_pcca,
    plot_fes_background,
    plot_fes_overlay,
    plot_fes_panels,
    plot_multipanel_pie,
    plot_standalone_legend,
    plot_standalone_pie,
)
from msmneo_bench.plotting import configure_mpl  # noqa: E402

# -----------------------------------------------------------------------------
# Construct Residue Indices (0-based in prot.pdb and all generative .cif files)
# -----------------------------------------------------------------------------
RESID_ASP36 = 35
RESID_TRP43 = 42
RESID_TYR79 = 78
RESID_VAL80 = 79

ENSEMBLE_CIFS = {
    "bioemu2": "plm-bioemu2-n200.cif",
    "gibbs300": "plm-gibbs-t300.cif",
    "gibbs310": "plm-n100-t310.cif",
}

FLAP_OPEN_CUTOFF_NM = 1.70

# 3-way cryptic-pocket macrostate grouping of the 6 PCCA+ states (k=50, lag=500):
#   - Closed (S6):       1LF4-like closed pocket (Trp43 chi1 ~ +1.2, chi2 ~ -1.8)
#   - Open   (S5 + S4):  2BJU-like (S5) + 4Z22-like (S4) open cryptic pocket states
#   - Other  (S1–S3):    remaining minor / intermediate Trp43 rotamer states
STATE_KEYS = ["Closed", "Open", "Other"]

STATE_LABELS = {
    "Closed": "Closed",
    "Open":   "Open",
    "Other":  "Other",
}

STATE_DESC = {
    "Closed": r"Closed ($\mathcal{S}_6$, 1LF4-like): Trp43 $\chi_1 \approx +1.2$, $\chi_2 \approx -1.8$ rad",
    "Open":   r"Open ($\mathcal{S}_5$ 2BJU + $\mathcal{S}_4$ 4Z22): cryptic pocket open states",
    "Other":  r"Other ($\mathcal{S}_1$–$\mathcal{S}_3$): intermediate / minor Trp43 rotamers",
}

STATE_DESC_COMPACT = {
    "Closed": r"Closed ($\mathcal{S}_6$: 1LF4)",
    "Open":   r"Open ($\mathcal{S}_5$ 2BJU + $\mathcal{S}_4$ 4Z22)",
    "Other":  r"Other ($\mathcal{S}_1$–$\mathcal{S}_3$)",
}

# Okabe-Ito colorblind-safe palette
STATE_COLORS = {
    "Closed": "#0173B2",  # rich blue
    "Open":   "#D55E00",  # vermilion (cryptic pocket open)
    "Other":  "#029E73",  # bluish green (other states)
}

TEXT_COLORS = {
    "Closed": "white",
    "Open":   "white",
    "Other":  "white",
}

FLAP_KEYS = ["Flap_Closed", "Flap_Open"]

FLAP_LABELS = {
    "Flap_Closed": "Flap Closed",
    "Flap_Open":   "Flap Open",
}

FLAP_DESC = {
    "Flap_Closed": r"Flap Closed: Asp36 C$\alpha$–Val80 C$\alpha$ $< 1.7\ \mathrm{nm}$ (below dashed line)",
    "Flap_Open":   r"Flap Open: Asp36 C$\alpha$–Val80 C$\alpha$ $\geq 1.7\ \mathrm{nm}$ (above dashed line)",
}

FLAP_DESC_COMPACT = {
    "Flap_Closed": r"Flap Closed ($< 1.7$ nm)",
    "Flap_Open":   r"Flap Open ($\geq 1.7$ nm)",
}

FLAP_COLORS = {
    "Flap_Closed": "#0173B2",  # rich blue
    "Flap_Open":   "#D55E00",  # vermilion
}

FLAP_TEXT_COLORS = {
    "Flap_Closed": "white",
    "Flap_Open":   "white",
}

SCATTER_STYLES = {
    "af2":      dict(color="#111111", marker="o", s=42, edgecolor="white", linewidth=0.55, alpha=0.85, label="AF2 subsampling (n=80)", zorder=5),
    "bioemu2":  dict(color="#E6194B", marker="D", s=42, edgecolor="black", linewidth=0.50, alpha=0.82, label="BioEmu-2 (n=200)", zorder=6),
    "gibbs300": dict(color="#FF8C00", marker="s", s=42, edgecolor="black", linewidth=0.50, alpha=0.82, label="Gibbs 300 K (n=100)", zorder=6),
    "gibbs310": dict(color="#00CED1", marker="v", s=48, edgecolor="black", linewidth=0.50, alpha=0.82, label="Gibbs 310 K (n=100)", zorder=6),
    "1LF4":     dict(color="#FFD700", marker="*", s=310, edgecolor="black", linewidth=1.0, alpha=1.0, label="PDB: 1LF4 (Closed)", zorder=10, clip_on=False),
    "2BJU":     dict(color="#0044FF", marker="*", s=310, edgecolor="white", linewidth=0.9, alpha=1.0, label="PDB: 2BJU (Open)", zorder=10, clip_on=False),
    "4Z22":     dict(color="#FF00FF", marker="*", s=310, edgecolor="black", linewidth=0.9, alpha=1.0, label="PDB: 4Z22 (Flip-2)", zorder=10, clip_on=False),
}


def extract_plm2_features(cif_path: Path) -> dict[str, np.ndarray]:
    """Extract exact Plumed-equivalent CVs from a Plasmepsin-II mmCIF/PDB ensemble."""
    traj = md.load(str(cif_path))
    top = traj.topology
    r36 = top.residue(RESID_ASP36)
    r43 = top.residue(RESID_TRP43)
    r79 = top.residue(RESID_TYR79)
    r80 = top.residue(RESID_VAL80)
    assert r36.name == "ASP" and r43.name == "TRP" and r79.name == "TYR" and r80.name == "VAL", (
        f"Unexpected residue mapping: {r36}, {r43}, {r79}, {r80}"
    )

    def aidx(res, name: str) -> int:
        hits = [a.index for a in res.atoms if a.name == name]
        if len(hits) != 1:
            raise ValueError(f"Expected 1 atom {name} in {res}, found {hits}")
        return hits[0]

    d1_pair = np.array([[aidx(r36, "CA"), aidx(r80, "CA")]])
    d3_pair = np.array([[aidx(r43, "NE1"), aidx(r79, "OH")]])
    trp_chi1_idx = np.array([[aidx(r43, "N"), aidx(r43, "CA"), aidx(r43, "CB"), aidx(r43, "CG")]])
    trp_chi2_idx = np.array([[aidx(r43, "CA"), aidx(r43, "CB"), aidx(r43, "CG"), aidx(r43, "CD1")]])
    tyr_chi1_idx = np.array([[aidx(r79, "N"), aidx(r79, "CA"), aidx(r79, "CB"), aidx(r79, "CG")]])
    tyr_chi2_idx = np.array([[aidx(r79, "CA"), aidx(r79, "CB"), aidx(r79, "CG"), aidx(r79, "CD1")]])

    return {
        "dist2": md.compute_distances(traj, d1_pair, periodic=False)[:, 0].astype(np.float64),
        "d3": md.compute_distances(traj, d3_pair, periodic=False)[:, 0].astype(np.float64),
        "trp_chi1": md.compute_dihedrals(traj, trp_chi1_idx, periodic=False)[:, 0].astype(np.float64),
        "trp_chi2": md.compute_dihedrals(traj, trp_chi2_idx, periodic=False)[:, 0].astype(np.float64),
        "tyr_chi1": md.compute_dihedrals(traj, tyr_chi1_idx, periodic=False)[:, 0].astype(np.float64),
        "tyr_chi2": md.compute_dihedrals(traj, tyr_chi2_idx, periodic=False)[:, 0].astype(np.float64),
    }


def load_reference_data(data_dir: Path) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    """Load AF2 subsampling ensemble (n=80) and PDB crystal references (1LF4, 2BJU, 4Z22)."""
    af_raw = np.loadtxt(data_dir / "COLVAR-combined-use-alphafold")
    af2 = {
        "dist2": af_raw[:, 1].astype(np.float64),
        "d3": af_raw[:, 2].astype(np.float64),
        "tyr_chi1": af_raw[:, 5].astype(np.float64),
        "tyr_chi2": af_raw[:, 6].astype(np.float64),
        "trp_chi1": af_raw[:, 8].astype(np.float64),
        "trp_chi2": af_raw[:, 9].astype(np.float64),
    }

    c1lf4 = np.loadtxt(data_dir / "COLVAR-1lf4")
    c2bju = np.loadtxt(data_dir / "COLVAR-2bju")
    c4z22 = np.loadtxt(data_dir / "COLVAR-4z22")
    crystals = {
        "1LF4": {
            "dist2": float(c1lf4[1]), "d3": float(c1lf4[2]),
            "tyr_chi1": float(c1lf4[5]), "tyr_chi2": float(c1lf4[6]),
            "trp_chi1": float(c1lf4[8]), "trp_chi2": float(c1lf4[9]),
        },
        "2BJU": {
            "dist2": float(c2bju[1]), "d3": float(c2bju[2]),
            "tyr_chi1": float(c2bju[5]), "tyr_chi2": float(c2bju[6]),
            "trp_chi1": float(c2bju[8]), "trp_chi2": float(c2bju[9]),
        },
        "4Z22": {
            "dist2": float(c4z22[1]), "d3": float("nan"),
            "tyr_chi1": float(c4z22[2]), "tyr_chi2": float(c4z22[3]),
            "trp_chi1": float(c4z22[4]), "trp_chi2": float(c4z22[5]),
        },
    }
    return af2, crystals


def featurize_and_save_ensembles(data_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    """Featurize generative mmCIF ensembles and export ready-to-use .pkl and .csv files."""
    ensembles: dict[str, dict[str, np.ndarray]] = {}
    for name, fname in ENSEMBLE_CIFS.items():
        cif_path = data_dir / fname
        feats = extract_plm2_features(cif_path)
        ensembles[name] = feats
        df = pd.DataFrame({
            "frame": np.arange(len(feats["dist2"])),
            "trp43_chi1_rad": feats["trp_chi1"],
            "trp43_chi2_rad": feats["trp_chi2"],
            "tyr79_chi1_rad": feats["tyr_chi1"],
            "tyr79_chi2_rad": feats["tyr_chi2"],
            "dist2_asp36_val80_nm": feats["dist2"],
            "d3_trp43_tyr79_nm": feats["d3"],
        })
        df.to_csv(data_dir / f"featurized_{name}.csv", index=False)
        with open(data_dir / f"featurized_{name}.pkl", "wb") as f:
            pickle.dump(feats, f)
    return ensembles


def map_pcca_to_canonical_s1_s6(
    msm_res,
    pcca_res,
) -> tuple[dict[int, int], dict[int, str]]:
    """Deterministically map 6 PCCA+ states to canonical S1..S6 matching the reference state map:
      - S1: top-edge wrap (-3.0, +1.9)   -> Other
      - S2: right/left-low (+2.3, +0.3)  -> Other
      - S3: middle-left (-1.0, 0.0)      -> Other
      - S4: 4Z22 basin (-1.28, -1.50)    -> Open
      - S5: 2BJU basin (-1.04, +1.43)    -> Open
      - S6: 1LF4 basin (+1.22, -1.75)    -> Closed
    """
    canonical_probes = {
        1: (-3.00,  1.90),
        2: ( 2.30,  0.30),
        3: (-1.00,  0.00),
        4: (-1.282, -1.502),
        5: (-1.043,  1.430),
        6: ( 1.217, -1.746),
    }
    probe_pts = np.array([
        [np.sin(a), np.cos(a), np.sin(b), np.cos(b)]
        for a, b in canonical_probes.values()
    ], dtype=np.float64)
    pcca_ids = assign_points_to_pcca(probe_pts, msm_res, pcca_res)
    if len(set(pcca_ids)) != 6:
        raise ValueError(f"Expected 6 distinct PCCA+ basins, got probe IDs: {pcca_ids}")

    raw_to_s = {int(pid): s_num for pid, s_num in zip(pcca_ids, range(1, 7))}
    s_to_group = {1: "Other", 2: "Other", 3: "Other", 4: "Open", 5: "Open", 6: "Closed"}
    raw_to_group = {pid: s_to_group[s_num] for pid, s_num in raw_to_s.items()}
    return raw_to_s, raw_to_group


def plot_pcca6_state_map(
    trp_c1_flat: np.ndarray,
    trp_c2_flat: np.ndarray,
    frame_assignments: np.ndarray,
    weights: np.ndarray,
    raw_to_s: dict[int, int],
    crystals: dict[str, dict[str, float]],
    out_path: Path,
    dpi: int = 400,
) -> Path:
    """Plot the 6-state PCCA+ partition (S1..S6) on Trp43 (chi1, chi2) matching the reference map."""
    configure_mpl(dpi=dpi)
    s_frames = np.array([raw_to_s[int(x)] for x in frame_assignments], dtype=np.int32)
    nbins = 100
    xedges = np.linspace(-np.pi, np.pi, nbins + 1)
    yedges = np.linspace(-np.pi, np.pi, nbins + 1)
    grid = np.full((nbins, nbins), np.nan)
    best_w = np.zeros((nbins, nbins))
    for s_num in range(1, 7):
        m = s_frames == s_num
        h, _, _ = np.histogram2d(trp_c1_flat[m], trp_c2_flat[m], bins=[xedges, yedges], weights=weights[m])
        h = h.T
        upd = h > best_w
        grid[upd] = s_num
        best_w[upd] = h[upd]

    fig, ax = plt.subplots(figsize=(9.5, 7.8))
    cmap = ListedColormap(plt.get_cmap("viridis")(np.linspace(0.0, 1.0, 6)))
    norm = BoundaryNorm(np.arange(0.5, 7.5, 1.0), cmap.N)
    im = ax.pcolormesh(xedges, yedges, grid, cmap=cmap, norm=norm, shading="flat")

    ax.scatter([crystals["2BJU"]["trp_chi1"]], [crystals["2BJU"]["trp_chi2"]],
               color="blue", s=95, zorder=5, label="PDB: 2BJU (Open, $\\mathcal{S}_5$)")
    ax.scatter([crystals["1LF4"]["trp_chi1"]], [crystals["1LF4"]["trp_chi2"]],
               color="red", s=95, zorder=5, label="PDB: 1LF4 (Closed, $\\mathcal{S}_6$)")
    ax.scatter([crystals["4Z22"]["trp_chi1"]], [crystals["4Z22"]["trp_chi2"]],
               color="magenta", s=95, zorder=5, label="PDB: 4Z22 (Open, $\\mathcal{S}_4$)")

    ax.set_xlim(-np.pi, np.pi)
    ax.set_ylim(-np.pi, np.pi)
    ax.set_aspect("equal")
    ax.set_xlabel(r"Trp43 $\chi_1$ (radian)", fontsize=24)
    ax.set_ylabel(r"Trp43 $\chi_2$ (radian)", fontsize=24)
    ax.tick_params(labelsize=18)
    ax.legend(loc="upper right", fontsize=14.5, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.93)

    cbar = fig.colorbar(im, ax=ax, ticks=[1, 2, 3, 4, 5, 6], pad=0.03, fraction=0.046)
    cbar.set_ticklabels([r"$\mathcal{S}_1$", r"$\mathcal{S}_2$", r"$\mathcal{S}_3$",
                         r"$\mathcal{S}_4$", r"$\mathcal{S}_5$", r"$\mathcal{S}_6$"])
    cbar.set_label("state", fontsize=20)
    cbar.ax.tick_params(labelsize=17)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _to_sincos(c1: np.ndarray, c2: np.ndarray) -> np.ndarray:
    return np.column_stack([np.sin(c1), np.cos(c1), np.sin(c2), np.cos(c2)]).astype(np.float64)


def plot_single_fes_panel(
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
    title: str | None = None,
    equal_aspect: bool = False,
    hlines: tuple[float, ...] = (),
    inset_text: str | None = None,
    inset_loc: str = "lower_left",
    dpi: int = 400,
) -> Path:
    """Plot a clean standalone single-ensemble FES projection with crystal references."""
    configure_mpl(dpi=dpi)
    fig, ax = plt.subplots(figsize=(9.8, 8.2))
    cf = plot_fes_background(ax, xc, yc, fes, alpha=0.50)

    for x, y, style in series:
        ax.scatter(x, y, **style)
    for yv in hlines:
        ax.axhline(y=yv, color="black", linestyle="--", linewidth=2.0, zorder=3)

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

    if inset_text:
        loc_map = {
            "lower_left":  (0.03, 0.03, "left", "bottom"),
            "upper_right": (0.97, 0.97, "right", "top"),
            "upper_left":  (0.03, 0.97, "left", "top"),
        }
        ix, iy, iha, iva = loc_map[inset_loc]
        ax.text(
            ix, iy, inset_text,
            transform=ax.transAxes,
            va=iva, ha=iha,
            fontsize=12.5,
            bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#BBBBBB", alpha=0.93),
            zorder=11,
        )

    leg = ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=2,
        fontsize=12.5,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
        columnspacing=1.2,
        handletextpad=0.45,
        markerscale=0.92,
    )
    leg.set_zorder(11)
    if title:
        fig.suptitle(title, fontsize=21, fontweight="bold", y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
    else:
        fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_custom_2x2_panels(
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
    hlines: tuple[float, ...] = (),
    crystal_refs: list[tuple[float, float, dict]] = (),
    inset_loc: str = "upper_right",
    dpi: int = 400,
) -> Path:
    """2x2 panel FES grid with shared colorbar, crystal reference legend above, and per-panel insets."""
    configure_mpl(dpi=dpi)
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 12.2), sharex=True, sharey=True)
    cf_ref = None
    loc_map = {
        "lower_left":  (0.03, 0.03, "left", "bottom"),
        "upper_right": (0.97, 0.97, "right", "top"),
        "upper_left":  (0.03, 0.97, "left", "top"),
    }
    ix, iy, iha, iva = loc_map[inset_loc]

    for ax, spec in zip(axes.flat, panel_specs):
        cf_ref = plot_fes_background(ax, xc, yc, fes, alpha=0.48)
        for yv in hlines:
            ax.axhline(y=yv, color="black", linestyle="--", linewidth=1.8, zorder=3)
        ax.scatter(spec["x"], spec["y"], **spec["style"])
        for cx, cy, cstyle in crystal_refs:
            ax.scatter([cx], [cy], **cstyle)

        ax.set_title(spec["title"], fontsize=17.5, fontweight="bold", pad=10)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        if equal_aspect:
            ax.set_aspect("equal")
        ax.tick_params(axis="both", labelsize=15)

        if spec.get("inset"):
            ax.text(
                ix, iy, spec["inset"],
                transform=ax.transAxes,
                va=iva, ha=iha,
                fontsize=11.5,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#BBBBBB", alpha=0.92),
                zorder=11,
            )

    for ax in axes[1, :]:
        ax.set_xlabel(xlabel, fontsize=21)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel, fontsize=21)

    # Top shared crystal reference legend
    if crystal_refs:
        handles = [
            plt.Line2D(
                [0], [0], marker=st["marker"], color="none",
                markerfacecolor=st["color"], markeredgecolor=st["edgecolor"],
                markeredgewidth=st.get("linewidth", 0.9), markersize=14,
                label=st["label"],
            )
            for _, _, st in crystal_refs
        ]
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.47, 0.995),
            ncol=len(handles),
            fontsize=14,
            frameon=True,
            facecolor="white",
            edgecolor="#CCCCCC",
            framealpha=0.95,
        )

    fig.subplots_adjust(left=0.08, right=0.87, top=0.91, bottom=0.08, wspace=0.10, hspace=0.18)
    cbar_ax = fig.add_axes([0.895, 0.14, 0.025, 0.72])
    cbar = fig.colorbar(cf_ref, cax=cbar_ax)
    cbar.set_label("free energy / kT", fontsize=18, labelpad=10)
    cbar.locator = MultipleLocator(2)
    cbar.update_ticks()
    cbar.ax.tick_params(labelsize=14)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plasmepsin-II generative AI vs. MD-MSM benchmark")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--fig-dir", type=Path, default=Path(__file__).resolve().parent / "figures")
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--mirror-fig-dir", type=Path, default=None, help="Optional extra folder to copy PNGs")
    parser.add_argument("--featurize-only", action="store_true")
    parser.add_argument("--n-clusters", type=int, default=50)
    parser.add_argument("--lagtime", type=int, default=500)
    args = parser.parse_args()

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    print("1. Featurizing generative mmCIF ensembles (BioEmu-2, Gibbs 300 K, Gibbs 310 K)...")
    ensembles = featurize_and_save_ensembles(args.data_dir)
    af2, crystals = load_reference_data(args.data_dir)
    ensembles["af2"] = af2
    if args.featurize_only:
        print("Featurization complete (--featurize-only).")
        return

    print(f"2. Loading MD stride-20 features and building reversible MSM (k={args.n_clusters}, lag={args.lagtime})...")
    md_npz = np.load(args.data_dir / "plm2_md_stride20.npz")
    trp_c1_trajs = md_npz["trp_chi1"]
    trp_c2_trajs = md_npz["trp_chi2"]
    tyr_c1_trajs = md_npz["tyr_chi1"]
    dist2_trajs = md_npz["dist2"]

    sincos_trajs = [_to_sincos(c1, c2) for c1, c2 in zip(trp_c1_trajs, trp_c2_trajs)]
    msm_res = build_reversible_msm(
        sincos_trajs,
        n_clusters=args.n_clusters,
        lagtime=args.lagtime,
        max_iter=200,
        fixed_seed=1,
    )
    print(f"   Active states: {msm_res.n_active_states}/{msm_res.n_clusters}, total frames: {len(msm_res.weights):,}")

    pcca = compute_pcca(msm_res, n_metastable=6)
    trp_c1_flat = trp_c1_trajs.ravel().astype(np.float64)
    trp_c2_flat = trp_c2_trajs.ravel().astype(np.float64)
    tyr_c1_flat = tyr_c1_trajs.ravel().astype(np.float64)
    dist2_flat = dist2_trajs.ravel().astype(np.float64)
    weights = msm_res.weights

    raw_to_s, state_map = map_pcca_to_canonical_s1_s6(msm_res, pcca)

    # Save reproduced 6-state PCCA+ state map (S1..S6)
    plot_pcca6_state_map(
        trp_c1_flat, trp_c2_flat, pcca.frame_assignments, weights, raw_to_s, crystals,
        out_path=args.fig_dir / "plm2_trp43_pcca6_state_map.png",
    )

    # Compute grouped cryptic-pocket populations (S6=Closed, S5+S4=Open, S1-S3=Other)
    pop_table: dict[str, dict[str, float]] = {}
    md_s_pops = {f"S{s_num}": 0.0 for s_num in range(1, 7)}
    md_pops = {k: 0.0 for k in STATE_KEYS}
    md_unw_s_pops = {f"S{s_num}": 0.0 for s_num in range(1, 7)}
    md_unw_pops = {k: 0.0 for k in STATE_KEYS}
    for s_idx, group_name in state_map.items():
        p_pct = float(pcca.metastable_populations[s_idx]) * 100.0
        md_pops[group_name] += p_pct
        md_s_pops[f"S{raw_to_s[s_idx]}"] = p_pct
        u_pct = float((pcca.frame_assignments == s_idx).mean()) * 100.0
        md_unw_pops[group_name] += u_pct
        md_unw_s_pops[f"S{raw_to_s[s_idx]}"] = u_pct
    pop_table["MD MSM"] = md_pops
    pop_table["Unweighted MD"] = md_unw_pops

    display_names = {
        "af2": "AF2 Subsampling (n = 80)",
        "bioemu2": "BioEmu-2 (n = 200)",
        "gibbs300": "Gibbs 300 K (n = 100)",
        "gibbs310": "Gibbs 310 K (n = 100)",
    }

    summary_rows = [
        {
            "Ensemble": "MD MSM",
            "N": len(weights),
            "Closed_S6": round(md_pops["Closed"], 2),
            "Open_S5_S4": round(md_pops["Open"], 2),
            "Other_S1_S3": round(md_pops["Other"], 2),
            **{k: round(v, 3) for k, v in md_s_pops.items()},
            "Flap_Open_ge_1.7nm_pct": round(float(weights[dist2_flat >= FLAP_OPEN_CUTOFF_NM].sum()) * 100.0, 2),
            "Flap_Closed_lt_1.7nm_pct": round(float(weights[dist2_flat < FLAP_OPEN_CUTOFF_NM].sum()) * 100.0, 2),
            "Tyr79_Flipped_abs_chi1_gt_2.0_pct": round(float(weights[np.abs(tyr_c1_flat) > 2.0].sum()) * 100.0, 2),
        },
        {
            "Ensemble": "Unweighted MD",
            "N": len(weights),
            "Closed_S6": round(md_unw_pops["Closed"], 2),
            "Open_S5_S4": round(md_unw_pops["Open"], 2),
            "Other_S1_S3": round(md_unw_pops["Other"], 2),
            **{k: round(v, 3) for k, v in md_unw_s_pops.items()},
            "Flap_Open_ge_1.7nm_pct": round(float((dist2_flat >= FLAP_OPEN_CUTOFF_NM).mean()) * 100.0, 2),
            "Flap_Closed_lt_1.7nm_pct": round(float((dist2_flat < FLAP_OPEN_CUTOFF_NM).mean()) * 100.0, 2),
            "Tyr79_Flipped_abs_chi1_gt_2.0_pct": round(float((np.abs(tyr_c1_flat) > 2.0).mean()) * 100.0, 2),
        },
    ]

    for key in ["af2", "bioemu2", "gibbs300", "gibbs310"]:
        ens = ensembles[key]
        sc = _to_sincos(ens["trp_chi1"], ens["trp_chi2"])
        assigned = assign_points_to_pcca(sc, msm_res, pcca)
        n = len(assigned)
        pops = {k: 0.0 for k in STATE_KEYS}
        s_pops = {f"S{s_num}": 0.0 for s_num in range(1, 7)}
        for s_idx, group_name in state_map.items():
            p_pct = float((assigned == s_idx).sum()) / n * 100.0
            pops[group_name] += p_pct
            s_pops[f"S{raw_to_s[s_idx]}"] = p_pct
        pop_table[display_names[key]] = pops
        flap_open_pct = float((ens["dist2"] >= FLAP_OPEN_CUTOFF_NM).mean()) * 100.0
        summary_rows.append({
            "Ensemble": display_names[key],
            "N": n,
            "Closed_S6": round(pops["Closed"], 2),
            "Open_S5_S4": round(pops["Open"], 2),
            "Other_S1_S3": round(pops["Other"], 2),
            **{k: round(v, 3) for k, v in s_pops.items()},
            "Flap_Open_ge_1.7nm_pct": round(flap_open_pct, 2),
            "Flap_Closed_lt_1.7nm_pct": round(100.0 - flap_open_pct, 2),
            "Tyr79_Flipped_abs_chi1_gt_2.0_pct": round(float((np.abs(ens["tyr_chi1"]) > 2.0).mean()) * 100.0, 2),
        })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(args.results_dir / "plasmepsin2_state_populations.csv", index=False)
    print("\n=== Plasmepsin-II Conformational Population Summary ===")
    print(df_summary.to_string(index=False))

    # -------------------------------------------------------------------------
    # 3. Compute 2D MSM-reweighted Free Energy Surfaces
    # -------------------------------------------------------------------------
    print("\n3. Computing 2D MSM-reweighted Free Energy Surfaces...")
    xc_trp, yc_trp, fes_trp = compute_fes_2d(trp_c1_flat, trp_c2_flat, weights=weights, nbins=100)
    xc_tyr, yc_tyr, fes_tyr = compute_fes_2d(tyr_c1_flat, dist2_flat, weights=weights, nbins=100)
    xc_td, yc_td, fes_td = compute_fes_2d(trp_c1_flat, dist2_flat, weights=weights, nbins=100)

    # Crystal marker tuples for each 2D projection
    crys_trp = [(crystals[k]["trp_chi1"], crystals[k]["trp_chi2"], SCATTER_STYLES[k]) for k in ["1LF4", "2BJU", "4Z22"]]
    crys_tyr = [(crystals[k]["tyr_chi1"], crystals[k]["dist2"], SCATTER_STYLES[k]) for k in ["1LF4", "2BJU", "4Z22"]]
    crys_td = [(crystals[k]["trp_chi1"], crystals[k]["dist2"], SCATTER_STYLES[k]) for k in ["1LF4", "2BJU", "4Z22"]]

    # -------------------------------------------------------------------------
    # 4A. Trp43 chi1 vs. Trp43 chi2 FES (Cryptic Pocket Open vs. Closed)
    # -------------------------------------------------------------------------
    print("4. Generating Trp43 chi1 vs. chi2 FES figures...")
    series_trp_all = [
        (ensembles["af2"]["trp_chi1"], ensembles["af2"]["trp_chi2"], SCATTER_STYLES["af2"]),
        (ensembles["bioemu2"]["trp_chi1"], ensembles["bioemu2"]["trp_chi2"], SCATTER_STYLES["bioemu2"]),
        (ensembles["gibbs300"]["trp_chi1"], ensembles["gibbs300"]["trp_chi2"], SCATTER_STYLES["gibbs300"]),
        (ensembles["gibbs310"]["trp_chi1"], ensembles["gibbs310"]["trp_chi2"], SCATTER_STYLES["gibbs310"]),
        *[(np.array([cx]), np.array([cy]), st) for cx, cy, st in crys_trp],
    ]
    plot_fes_overlay(
        xc_trp, yc_trp, fes_trp,
        series=series_trp_all,
        xlabel=r"Trp43 $\chi_1$ (radian)",
        ylabel=r"Trp43 $\chi_2$ (radian)",
        xlim=(-np.pi, np.pi),
        ylim=(-np.pi, np.pi),
        out_path=args.fig_dir / "plm2_trp43_fes_combined.png",
        equal_aspect=True,
        legend_above=True,
    )

    trp_panels = []
    panel_letters = ["(A)", "(B)", "(C)", "(D)"]
    for letter, key in zip(panel_letters, ["af2", "bioemu2", "gibbs300", "gibbs310"]):
        dname = display_names[key]
        trp_panels.append({
            "x": ensembles[key]["trp_chi1"],
            "y": ensembles[key]["trp_chi2"],
            "style": {**SCATTER_STYLES[key], "s": 46},
            "title": f"{letter}  {dname}",
        })
        # Also save standalone individual Trp43 FES (no top header, no inset box)
        plot_single_fes_panel(
            xc_trp, yc_trp, fes_trp,
            series=[
                (ensembles[key]["trp_chi1"], ensembles[key]["trp_chi2"], {**SCATTER_STYLES[key], "s": 50}),
                *[(np.array([cx]), np.array([cy]), st) for cx, cy, st in crys_trp],
            ],
            xlabel=r"Trp43 $\chi_1$ (radian)",
            ylabel=r"Trp43 $\chi_2$ (radian)",
            xlim=(-np.pi, np.pi),
            ylim=(-np.pi, np.pi),
            out_path=args.fig_dir / f"plm2_trp43_fes_{key}.png",
            equal_aspect=True,
        )

    plot_custom_2x2_panels(
        xc_trp, yc_trp, fes_trp,
        panel_specs=trp_panels,
        xlabel=r"Trp43 $\chi_1$ (radian)",
        ylabel=r"Trp43 $\chi_2$ (radian)",
        xlim=(-np.pi, np.pi),
        ylim=(-np.pi, np.pi),
        out_path=args.fig_dir / "plm2_trp43_fes_panels.png",
        equal_aspect=True,
        crystal_refs=crys_trp,
    )

    # -------------------------------------------------------------------------
    # 4B. Tyr79 chi1 vs. Flap Opening (Asp36 CA -- Val80 CA)
    # -------------------------------------------------------------------------
    print("5. Generating Tyr79 chi1 vs. Flap Opening FES figures...")
    series_tyr_all = [
        (ensembles["af2"]["tyr_chi1"], ensembles["af2"]["dist2"], SCATTER_STYLES["af2"]),
        (ensembles["bioemu2"]["tyr_chi1"], ensembles["bioemu2"]["dist2"], SCATTER_STYLES["bioemu2"]),
        (ensembles["gibbs300"]["tyr_chi1"], ensembles["gibbs300"]["dist2"], SCATTER_STYLES["gibbs300"]),
        (ensembles["gibbs310"]["tyr_chi1"], ensembles["gibbs310"]["dist2"], SCATTER_STYLES["gibbs310"]),
        *[(np.array([cx]), np.array([cy]), st) for cx, cy, st in crys_tyr],
    ]
    plot_fes_overlay(
        xc_tyr, yc_tyr, fes_tyr,
        series=series_tyr_all,
        xlabel=r"Tyr79 $\chi_1$ (radian)",
        ylabel="Flap Opening (nm)",
        xlim=(-np.pi, np.pi),
        ylim=(0.50, 2.60),
        out_path=args.fig_dir / "plm2_tyr79_dist2_fes_combined.png",
        hlines=(FLAP_OPEN_CUTOFF_NM,),
        legend_above=True,
    )

    tyr_panels = []
    for letter, key in zip(panel_letters, ["af2", "bioemu2", "gibbs300", "gibbs310"]):
        dname = display_names[key]
        ens = ensembles[key]
        tyr_panels.append({
            "x": ens["tyr_chi1"],
            "y": ens["dist2"],
            "style": {**SCATTER_STYLES[key], "s": 46},
            "title": f"{letter}  {dname}",
        })
        plot_single_fes_panel(
            xc_tyr, yc_tyr, fes_tyr,
            series=[
                (ens["tyr_chi1"], ens["dist2"], {**SCATTER_STYLES[key], "s": 50}),
                *[(np.array([cx]), np.array([cy]), st) for cx, cy, st in crys_tyr],
            ],
            xlabel=r"Tyr79 $\chi_1$ (radian)",
            ylabel="Flap Opening (nm)",
            xlim=(-np.pi, np.pi),
            ylim=(0.50, 2.60),
            out_path=args.fig_dir / f"plm2_tyr79_dist2_fes_{key}.png",
            hlines=(FLAP_OPEN_CUTOFF_NM,),
        )

    plot_custom_2x2_panels(
        xc_tyr, yc_tyr, fes_tyr,
        panel_specs=tyr_panels,
        xlabel=r"Tyr79 $\chi_1$ (radian)",
        ylabel="Flap Opening (nm)",
        xlim=(-np.pi, np.pi),
        ylim=(0.50, 2.60),
        out_path=args.fig_dir / "plm2_tyr79_dist2_fes_panels.png",
        hlines=(FLAP_OPEN_CUTOFF_NM,),
        crystal_refs=crys_tyr,
    )

    # -------------------------------------------------------------------------
    # 4C. Trp43 chi1 vs. Flap Opening (Cryptic Pocket - Flap Coupling FES)
    # -------------------------------------------------------------------------
    print("6. Generating Trp43 chi1 vs. Flap Opening FES figures...")
    series_td_all = [
        (ensembles["af2"]["trp_chi1"], ensembles["af2"]["dist2"], SCATTER_STYLES["af2"]),
        (ensembles["bioemu2"]["trp_chi1"], ensembles["bioemu2"]["dist2"], SCATTER_STYLES["bioemu2"]),
        (ensembles["gibbs300"]["trp_chi1"], ensembles["gibbs300"]["dist2"], SCATTER_STYLES["gibbs300"]),
        (ensembles["gibbs310"]["trp_chi1"], ensembles["gibbs310"]["dist2"], SCATTER_STYLES["gibbs310"]),
        *[(np.array([cx]), np.array([cy]), st) for cx, cy, st in crys_td],
    ]
    plot_fes_overlay(
        xc_td, yc_td, fes_td,
        series=series_td_all,
        xlabel=r"Trp43 $\chi_1$ (radian)",
        ylabel="Flap Opening (nm)",
        xlim=(-np.pi, np.pi),
        ylim=(0.55, 2.60),
        out_path=args.fig_dir / "plm2_trp43_dist2_fes_combined.png",
        hlines=(FLAP_OPEN_CUTOFF_NM,),
        legend_above=True,
    )

    td_panels = []
    for letter, key in zip(panel_letters, ["af2", "bioemu2", "gibbs300", "gibbs310"]):
        dname = display_names[key]
        ens = ensembles[key]
        td_panels.append({
            "x": ens["trp_chi1"],
            "y": ens["dist2"],
            "style": {**SCATTER_STYLES[key], "s": 46},
            "title": f"{letter}  {dname}",
        })
    plot_custom_2x2_panels(
        xc_td, yc_td, fes_td,
        panel_specs=td_panels,
        xlabel=r"Trp43 $\chi_1$ (radian)",
        ylabel="Flap Opening (nm)",
        xlim=(-np.pi, np.pi),
        ylim=(0.55, 2.60),
        out_path=args.fig_dir / "plm2_trp43_dist2_fes_panels.png",
        hlines=(FLAP_OPEN_CUTOFF_NM,),
        crystal_refs=crys_td,
    )

    # -------------------------------------------------------------------------
    # 5. Cryptic Pocket State Population Pie Charts (Independent + Combined + Legend)
    # -------------------------------------------------------------------------
    print("7. Generating Trp43 cryptic-pocket state pie charts...")
    pie_specs = [
        ("MD MSM", "pie_md_msm.png", {k: v / 100.0 for k, v in pop_table["MD MSM"].items()}),
        ("AF2 Subsampling (n = 80)", "pie_af2_subsampling.png", {k: v / 100.0 for k, v in pop_table["AF2 Subsampling (n = 80)"].items()}),
        ("BioEmu-2 (n = 200)", "pie_bioemu2.png", {k: v / 100.0 for k, v in pop_table["BioEmu-2 (n = 200)"].items()}),
        ("Gibbs 300 K (n = 100)", "pie_gibbs_300K.png", {k: v / 100.0 for k, v in pop_table["Gibbs 300 K (n = 100)"].items()}),
        ("Gibbs 310 K (n = 100)", "pie_gibbs_310K.png", {k: v / 100.0 for k, v in pop_table["Gibbs 310 K (n = 100)"].items()}),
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

    # Supplementary standalone pie chart: Unweighted MD (raw adaptive MD before MSM reweighting)
    plot_standalone_pie(
        title="Unweighted MD",
        probs={k: v / 100.0 for k, v in pop_table["Unweighted MD"].items()},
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
        title="Plasmepsin-II Trp43 Cryptic-Pocket States (6-State PCCA+ MSM, k = 50, lag = 500 frames / 10 ns)",
        out_path=args.fig_dir / "pie_legend.png",
    )
    plot_multipanel_pie(
        ensembles=[(t, p) for t, _, p in pie_specs],
        state_keys=STATE_KEYS,
        state_labels=STATE_LABELS,
        state_desc_compact=STATE_DESC_COMPACT,
        state_colors=STATE_COLORS,
        text_colors=TEXT_COLORS,
        suptitle="Plasmepsin-II — Trp43 Cryptic-Pocket State Populations",
        legend_title="Trp43 Cryptic-Pocket States",
        legend_note="MD MSM: reversible ML-MSM (k=50, lag=10 ns)\nPCCA+ (S₆=Closed, S₅+S₄=Open, S₁–S₃=Other)",
        out_path=args.fig_dir / "plm2_pocket_pies_combined.png",
    )

    # -------------------------------------------------------------------------
    # 6. Flap Opening Population Pie Charts (Dashed Line Cutoff: 1.7 nm)
    # -------------------------------------------------------------------------
    print("8. Generating Flap Opening (1.7 nm cutoff) pie charts...")
    md_open = float(weights[dist2_flat >= FLAP_OPEN_CUTOFF_NM].sum())
    flap_specs = [
        ("MD MSM", "pie_flap_md_msm.png", {"Flap_Closed": 1.0 - md_open, "Flap_Open": md_open}),
    ]
    for key, fname in [
        ("af2", "pie_flap_af2_subsampling.png"),
        ("bioemu2", "pie_flap_bioemu2.png"),
        ("gibbs300", "pie_flap_gibbs_300K.png"),
        ("gibbs310", "pie_flap_gibbs_310K.png"),
    ]:
        p_open = float((ensembles[key]["dist2"] >= FLAP_OPEN_CUTOFF_NM).mean())
        flap_specs.append((display_names[key], fname, {"Flap_Closed": 1.0 - p_open, "Flap_Open": p_open}))

    for title, fname, probs in flap_specs:
        plot_standalone_pie(
            title=title,
            probs=probs,
            state_keys=FLAP_KEYS,
            state_labels=FLAP_LABELS,
            state_colors=FLAP_COLORS,
            text_colors=FLAP_TEXT_COLORS,
            out_path=args.fig_dir / fname,
        )

    plot_standalone_legend(
        state_keys=FLAP_KEYS,
        state_desc=FLAP_DESC,
        state_colors=FLAP_COLORS,
        title="Plasmepsin-II Flap Opening States (Cutoff = 1.7 nm dashed line; MD MSM is MSM-weighted)",
        out_path=args.fig_dir / "pie_flap_legend.png",
    )
    plot_multipanel_pie(
        ensembles=[(t, p) for t, _, p in flap_specs],
        state_keys=FLAP_KEYS,
        state_labels=FLAP_LABELS,
        state_desc_compact=FLAP_DESC_COMPACT,
        state_colors=FLAP_COLORS,
        text_colors=FLAP_TEXT_COLORS,
        suptitle="Plasmepsin-II — Flap Opening Populations",
        legend_title="Flap Opening States",
        legend_note="Dashed line cutoff: Asp36 Cα–Val80 Cα = 1.7 nm\nMD MSM weighted by stationary distribution",
        out_path=args.fig_dir / "plm2_flap_pies_combined.png",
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
