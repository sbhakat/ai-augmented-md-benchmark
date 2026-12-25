#!/usr/bin/env python3
"""Reproducible ABL Kinase analysis pipeline (msmneo / MSMBuilder Neo + deeptime + MDTraj).

Compares AI-augmented MD-MSM (distance-based `msmdfg`, k=100, lag=1000, 4-state PCCA+)
against experimental NMR (6XR6, 6XR7, 6XRG), Imatinib-bound crystal (2HYY),
AF2 subsampling (n=80), BioEmu-2 (n=200), and Gibbs (300 K & 310 K, n=100 each)
along the DFG conformational coordinates:
  - X: Phe401-CZ -- Glu305-CA (nm)  [local PHE 159 CZ -- GLU 63 CA]
  - Y: Lys290-CA -- Phe401-CZ (nm)  [local LYS 48 CA  -- PHE 159 CZ]

Usage (in msmneo environment):
    python systems/abl/run_abl.py
    python systems/abl/run_abl.py --featurize-only
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from msmneo_bench import (  # noqa: E402
    apply_core_threshold,
    assign_points_to_pcca,
    build_reversible_msm,
    compute_fes_2d,
    compute_pcca,
    extract_atom_pair_distance,
    extract_residue_chi1_chi2,
    load_ensemble,
    plot_fes_overlay,
    plot_fes_panels,
    plot_multipanel_pie,
    plot_standalone_legend,
    plot_standalone_pie,
)
from msmneo_bench.plotting import configure_mpl  # noqa: E402

# -----------------------------------------------------------------------------
# ABL1b Residue Mapping (canonical = local 1-based + 242; 0-based = canonical - 243)
#   Lys290 -> LYS 48  (0-based resid 47)
#   Glu305 -> GLU 63  (0-based resid 62)
#   Asp400 -> ASP 158 (0-based resid 157)
#   Phe401 -> PHE 159 (0-based resid 158)
#   Tyr412 -> TYR 170 (0-based resid 169)
# -----------------------------------------------------------------------------
RESID_LYS290 = 47
RESID_GLU305 = 62
RESID_ASP400 = 157
RESID_PHE401 = 158
RESID_TYR412 = 169

ENSEMBLE_CIFS = {
    "bioemu2": "abl-bioemu2-n200.cif",
    "gibbs300": "abl-t300-n100-gibbs.cif",
    "gibbs310": "abl-t310-n100-gibbs.cif",
}

CORE_THRESHOLD = 0.80  # Core-set PCCA+ threshold: max_k chi_k >= 0.80; < 0.80 -> Transition
SALT_BRIDGE_CUTOFF_NM = 0.45  # Lys290 (NZ) -- Glu305 (CD) salt bridge cutoff (nm)

STATE_KEYS = ["DFG_In", "DFG_Out", "DFG_Neo1", "DFG_Neo2", "Transition"]

STATE_LABELS = {
    "DFG_In":     r"$\mathrm{DFG}_{\mathrm{In}}$",
    "DFG_Out":    r"$\mathrm{DFG}_{\mathrm{Out}}$",
    "DFG_Neo1":   r"$\mathrm{DFG}_{\mathrm{Neo1}}$",
    "DFG_Neo2":   r"$\mathrm{DFG}_{\mathrm{Neo2}}$",
    "Transition": "Transition",
}

# Fixed colorblind-safe Okabe-Ito palette + neutral grey for Transition/Barrier ridge
STATE_COLORS = {
    "DFG_In":     "#0173B2",  # rich blue (matches 6XR6 active)
    "DFG_Out":    "#D55E00",  # vermilion (DFG-out / 6XRG / Imatinib)
    "DFG_Neo1":   "#029E73",  # bluish green (lower basin)
    "DFG_Neo2":   "#CC78BC",  # soft magenta (extended right wing)
    "Transition": "#BDBDBD",  # neutral grey (transition / saddle ridge, max chi < 0.80)
}

TEXT_COLORS = {
    "DFG_In":     "white",
    "DFG_Out":    "white",
    "DFG_Neo1":   "white",
    "DFG_Neo2":   "#111111",
    "Transition": "#111111",
}

SCATTER_STYLES = {
    "af2":      dict(color="#555555", marker="o", s=46, edgecolor="white", linewidth=0.6, alpha=0.85, label="AF2 subsampling (n=80)", zorder=5),
    "nmr_6xr6": dict(color="#0033FF", marker="o", s=54, edgecolor="white", linewidth=0.65, alpha=0.92, label="6XR6 (NMR DFG-in)", zorder=7),
    "nmr_6xr7": dict(color="#E60000", marker="o", s=54, edgecolor="white", linewidth=0.65, alpha=0.92, label="6XR7 (NMR I1)", zorder=7),
    "nmr_6xrg": dict(color="#CC00CC", marker="o", s=54, edgecolor="white", linewidth=0.65, alpha=0.92, label="6XRG (NMR DFG-out)", zorder=7),
    "imatinib": dict(color="#111111", marker="*", s=220, edgecolor="white", linewidth=0.9, alpha=1.0, label="2HYY (Imatinib)", zorder=9),
    "bioemu2":  dict(color="#E6194B", marker="D", s=44, edgecolor="black", linewidth=0.55, alpha=0.84, label="BioEmu-2 (n=200)", zorder=6),
    "gibbs300": dict(color="#FF8C00", marker="s", s=42, edgecolor="black", linewidth=0.55, alpha=0.82, label="Gibbs 300 K (n=100)", zorder=6),
    "gibbs310": dict(color="#00CED1", marker="v", s=48, edgecolor="black", linewidth=0.55, alpha=0.82, label="Gibbs 310 K (n=100)", zorder=6),
}


def load_pkl_concat(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        obj = pickle.load(f)
    return np.concatenate(obj).astype(np.float64) if isinstance(obj, list) else np.asarray(obj, dtype=np.float64)


def label_pcca_dfg_states(
    dist_dfg: np.ndarray,
    frame_assignments: np.ndarray,
    weights: np.ndarray,
) -> tuple[dict[int, str], dict[str, tuple[float, float]]]:
    """Deterministically map 4 PCCA+ integer state IDs to DFG_In, DFG_Out, DFG_Neo1, DFG_Neo2.

    Uses weighted centroids in (D1 = Phe401-CZ--Glu305-CA, D2 = Lys290-CA--Phe401-CZ):
      - DFG_Neo1: lowest D2 centroid (~0.53 nm)
      - DFG_Neo2: highest D1 centroid (~1.83 nm)
      - DFG_In:   higher D2 / lower D1 of remaining two (~(0.84, 1.32 nm))
      - DFG_Out:  lower D2 / higher D1 of remaining two (~(1.33, 1.05 nm))
    """
    centroids = {}
    for s in range(4):
        m = frame_assignments == s
        cx = float(np.average(dist_dfg[m, 0], weights=weights[m]))
        cy = float(np.average(dist_dfg[m, 1], weights=weights[m]))
        centroids[s] = (cx, cy)

    neo1_id = min(centroids, key=lambda s: centroids[s][1])
    rem = [s for s in centroids if s != neo1_id]
    neo2_id = max(rem, key=lambda s: centroids[s][0])
    rem = [s for s in rem if s != neo2_id]
    # Between DFG_In and DFG_Out, DFG_In has smaller D1 (Phe401--Glu305) and larger D2
    in_id = min(rem, key=lambda s: centroids[s][0])
    out_id = [s for s in rem if s != in_id][0]

    id_to_name = {
        in_id: "DFG_In",
        out_id: "DFG_Out",
        neo1_id: "DFG_Neo1",
        neo2_id: "DFG_Neo2",
    }
    name_to_centroid = {id_to_name[s]: centroids[s] for s in centroids}
    return id_to_name, name_to_centroid


def featurize_generative_ensembles(
    data_dir: Path,
    featurized_out_dir: Path | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Extract DFG distances, salt-bridge distances, and Phe401 chi1/chi2 from mmCIF ensembles."""
    results: dict[str, dict[str, np.ndarray]] = {}
    if featurized_out_dir is not None:
        featurized_out_dir.mkdir(parents=True, exist_ok=True)

    for key, fn in ENSEMBLE_CIFS.items():
        cif_path = data_dir / "ensembles" / fn
        if not cif_path.exists():
            cif_path = data_dir / fn
        traj = load_ensemble(cif_path)

        d_phe_glu = extract_atom_pair_distance(traj, RESID_GLU305, "CA", RESID_PHE401, "CZ", "GLU", "PHE")
        d_lys_phe = extract_atom_pair_distance(traj, RESID_LYS290, "CA", RESID_PHE401, "CZ", "LYS", "PHE")
        d_lys_glu_cd = extract_atom_pair_distance(traj, RESID_LYS290, "NZ", RESID_GLU305, "CD", "LYS", "GLU")
        d_lys_glu_oe1 = extract_atom_pair_distance(traj, RESID_LYS290, "NZ", RESID_GLU305, "OE1", "LYS", "GLU")
        d_lys_glu_oe2 = extract_atom_pair_distance(traj, RESID_LYS290, "NZ", RESID_GLU305, "OE2", "LYS", "GLU")
        d_tyr_phe = extract_atom_pair_distance(traj, RESID_TYR412, "CA", RESID_PHE401, "CA", "TYR", "PHE")
        phe_c1, phe_c2 = extract_residue_chi1_chi2(traj, RESID_PHE401, expected_resname="PHE")

        feat_dict: dict[str, np.ndarray] = {
            "dist_phe401_cz_glu305_ca_nm": d_phe_glu,
            "dist_lys290_ca_phe401_cz_nm": d_lys_phe,
            "dist_dfg_2d": np.column_stack([d_phe_glu, d_lys_phe]),
            "phe401_chi1_rad": phe_c1,
            "phe401_chi2_rad": phe_c2,
            "phe401_chi1_chi2_sincos": np.column_stack(
                [np.sin(phe_c1), np.cos(phe_c1), np.sin(phe_c2), np.cos(phe_c2)]
            ),
            "dist_lys290_nz_glu305_cd_nm": d_lys_glu_cd,
            "dist_lys290_nz_glu305_oe1_nm": d_lys_glu_oe1,
            "dist_lys290_nz_glu305_oe2_nm": d_lys_glu_oe2,
            "dist_tyr412_ca_phe401_ca_nm": d_tyr_phe,
        }
        results[key] = feat_dict

        if featurized_out_dir is not None:
            pkl_path = featurized_out_dir / f"{key}_angles_distances.pkl"
            with open(pkl_path, "wb") as f:
                pickle.dump(feat_dict, f)
            pd.DataFrame({
                "model_index": np.arange(len(d_phe_glu)),
                "dist_phe401_cz_glu305_ca_nm": np.round(d_phe_glu, 6),
                "dist_lys290_ca_phe401_cz_nm": np.round(d_lys_phe, 6),
                "phe401_chi1_rad": np.round(phe_c1, 6),
                "phe401_chi2_rad": np.round(phe_c2, 6),
                "dist_lys290_nz_glu305_cd_nm": np.round(d_lys_glu_cd, 6),
                "dist_lys290_nz_glu305_oe1_nm": np.round(d_lys_glu_oe1, 6),
                "dist_lys290_nz_glu305_oe2_nm": np.round(d_lys_glu_oe2, 6),
                "dist_tyr412_ca_phe401_ca_nm": np.round(d_tyr_phe, 6),
            }).to_csv(featurized_out_dir / f"{key}_angles_distances.csv", index=False)
            print(f"      Saved featurized {key} ({len(d_phe_glu)} models) -> {pkl_path.name} & .csv")

    return results


def load_or_featurize_generative(data_dir: Path, recompute: bool = False) -> dict[str, dict[str, np.ndarray]]:
    feat_dir = data_dir / "featurized"
    if not recompute and all((feat_dir / f"{k}_angles_distances.pkl").exists() for k in ENSEMBLE_CIFS):
        out = {}
        for k in ENSEMBLE_CIFS:
            with open(feat_dir / f"{k}_angles_distances.pkl", "rb") as f:
                out[k] = pickle.load(f)
        return out
    return featurize_generative_ensembles(data_dir, featurized_out_dir=feat_dir)


def state_probs_from_ids(state_ids: np.ndarray, id_to_name: dict[int, str], weights: np.ndarray | None = None) -> dict[str, float]:
    full_map = {**id_to_name, -1: "Transition"}
    probs = {k: 0.0 for k in STATE_KEYS}
    for sid, name in full_map.items():
        mask = state_ids == sid
        probs[name] = float(np.mean(mask)) if weights is None else float(np.sum(weights[mask]))
    return probs


def plot_pcca_state_map(
    dist_dfg: np.ndarray,
    frame_assign: np.ndarray,
    id_to_name: dict[int, str],
    refs: dict[str, np.ndarray],
    out_path: Path,
    core_threshold: float = CORE_THRESHOLD,
    dpi: int = 400,
) -> Path:
    """Plot the Core-Set PCCA+ partition (chi >= core_threshold + Transition) with landmarks."""
    configure_mpl(dpi=dpi)
    fig, ax = plt.subplots(figsize=(10.2, 8.2))

    full_map = {**id_to_name, -1: "Transition"}
    name_to_ord = {name: i for i, name in enumerate(STATE_KEYS)}
    ord_assign = np.array([name_to_ord[full_map[int(s)]] for s in frame_assign], dtype=np.int64)

    rng = np.random.default_rng(42)
    idx = rng.choice(len(dist_dfg), size=min(120000, len(dist_dfg)), replace=False)
    cmap = ListedColormap([STATE_COLORS[k] for k in STATE_KEYS])
    ax.scatter(
        dist_dfg[idx, 0], dist_dfg[idx, 1],
        c=ord_assign[idx], cmap=cmap, vmin=-0.5, vmax=len(STATE_KEYS) - 0.5,
        s=4, alpha=0.35, rasterized=True,
    )

    ax.scatter(refs["nmr_6xr6"][:, 0], refs["nmr_6xr6"][:, 1], **SCATTER_STYLES["nmr_6xr6"])
    ax.scatter(refs["nmr_6xr7"][:, 0], refs["nmr_6xr7"][:, 1], **SCATTER_STYLES["nmr_6xr7"])
    ax.scatter(refs["nmr_6xrg"][:, 0], refs["nmr_6xrg"][:, 1], **SCATTER_STYLES["nmr_6xrg"])
    ax.scatter(refs["imatinib"][:, 0], refs["imatinib"][:, 1], **SCATTER_STYLES["imatinib"])

    state_handles = [
        Patch(
            facecolor=STATE_COLORS[k], edgecolor="black", linewidth=0.6, alpha=0.88,
            label=(f"{STATE_LABELS[k]} ($\\chi \\geq {core_threshold:.2f}$)" if k != "Transition" else f"Transition ($\\max\\,\\chi < {core_threshold:.2f}$)"),
        )
        for k in STATE_KEYS
    ]
    exp_handles, _ = ax.get_legend_handles_labels()
    leg = ax.legend(
        handles=state_handles + exp_handles,
        loc="upper right",
        fontsize=11.0,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.94,
        ncol=1,
    )
    leg.set_zorder(10)

    ax.set_xlabel("Phe401-CZ--Glu305-CA (nm)", fontsize=24)
    ax.set_ylabel("Lys290-CA--Phe401-CZ (nm)", fontsize=24)
    ax.set_title(f"ABL Kinase — Core-Set PCCA+ DFG Partition ($\\chi \\geq {core_threshold:.2f}$, msmdfg)", fontsize=17.5, fontweight="bold", pad=12)
    ax.set_xlim(0.2, 2.2)
    ax.set_ylim(0.2, 2.2)
    ax.set_aspect("equal")
    ax.tick_params(axis="both", labelsize=20)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_pcca_state_map_generative(
    dist_dfg: np.ndarray,
    frame_assign: np.ndarray,
    id_to_name: dict[int, str],
    bio_dfg: np.ndarray,
    g300_dfg: np.ndarray,
    g310_dfg: np.ndarray,
    imatinib_dfg: np.ndarray,
    out_path: Path,
    core_threshold: float = CORE_THRESHOLD,
    dpi: int = 400,
) -> Path:
    """Plot the Core-Set PCCA+ DFG partition with BioEmu-2 & Gibbs overlaid (no NMR clutter)."""
    configure_mpl(dpi=dpi)
    fig, ax = plt.subplots(figsize=(10.2, 8.2))

    full_map = {**id_to_name, -1: "Transition"}
    name_to_ord = {name: i for i, name in enumerate(STATE_KEYS)}
    ord_assign = np.array([name_to_ord[full_map[int(s)]] for s in frame_assign], dtype=np.int64)

    rng = np.random.default_rng(42)
    idx = rng.choice(len(dist_dfg), size=min(120000, len(dist_dfg)), replace=False)
    cmap = ListedColormap([STATE_COLORS[k] for k in STATE_KEYS])
    ax.scatter(
        dist_dfg[idx, 0], dist_dfg[idx, 1],
        c=ord_assign[idx], cmap=cmap, vmin=-0.5, vmax=len(STATE_KEYS) - 0.5,
        s=4, alpha=0.28, rasterized=True,
    )

    # Crisp generative overlays (no NMR ensembles) + single Imatinib DFG-out star landmark
    ax.scatter(bio_dfg[:, 0], bio_dfg[:, 1], color="#E6194B", marker="D", s=44, edgecolor="black", linewidth=0.6, alpha=0.88, label="BioEmu-2 (n = 200)", zorder=6)
    ax.scatter(g300_dfg[:, 0], g300_dfg[:, 1], color="#FFB000", marker="s", s=44, edgecolor="black", linewidth=0.6, alpha=0.88, label="Gibbs 300 K (n = 100)", zorder=7)
    ax.scatter(g310_dfg[:, 0], g310_dfg[:, 1], color="#00E5FF", marker="v", s=50, edgecolor="black", linewidth=0.6, alpha=0.88, label="Gibbs 310 K (n = 100)", zorder=7)
    ax.scatter(imatinib_dfg[:, 0], imatinib_dfg[:, 1], **SCATTER_STYLES["imatinib"])

    state_handles = [
        Patch(
            facecolor=STATE_COLORS[k], edgecolor="black", linewidth=0.6, alpha=0.85,
            label=(f"{STATE_LABELS[k]} ($\\chi \\geq {core_threshold:.2f}$)" if k != "Transition" else f"Transition ($\\max\\,\\chi < {core_threshold:.2f}$)"),
        )
        for k in STATE_KEYS
    ]
    gen_handles, _ = ax.get_legend_handles_labels()
    leg = ax.legend(
        handles=state_handles + gen_handles,
        loc="upper right",
        fontsize=11.0,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
        ncol=1,
    )
    leg.set_zorder(10)

    ax.set_xlabel("Phe401-CZ--Glu305-CA (nm)", fontsize=24)
    ax.set_ylabel("Lys290-CA--Phe401-CZ (nm)", fontsize=24)
    ax.set_title(f"ABL Kinase — BioEmu-2 & Gibbs on Core-Set PCCA+ ($\\chi \\geq {core_threshold:.2f}$)", fontsize=17.0, fontweight="bold", pad=12)
    ax.set_xlim(0.2, 2.2)
    ax.set_ylim(0.2, 2.2)
    ax.set_aspect("equal")
    ax.tick_params(axis="both", labelsize=20)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_per_dfg_state_phe_lys_fes(
    raw_phe_chi1: np.ndarray,
    dist_lys_glu: np.ndarray,
    frame_core: np.ndarray,
    weights: np.ndarray,
    id_to_name: dict[int, str],
    ens_points: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    fig_dir: Path,
    dpi: int = 400,
) -> tuple[Path, list[Path]]:
    """Plot conditional Phe401 chi1 vs Lys290-Glu305 FES for each of the 4 core DFG states.

    Generates both a combined 2x2 figure and 4 separate standalone figures, projecting
    only the AF2, BioEmu-2, Gibbs 300 K, and Gibbs 310 K structures assigned to each DFG state.
    """
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator
    from msmneo_bench.plotting import plot_fes_background

    configure_mpl(dpi=dpi)
    dfg_states = ["DFG_In", "DFG_Out", "DFG_Neo1", "DFG_Neo2"]
    state_titles = {
        "DFG_In":   r"$\mathrm{DFG}_{\mathrm{In}}$",
        "DFG_Out":  r"$\mathrm{DFG}_{\mathrm{Out}}$",
        "DFG_Neo1": r"$\mathrm{DFG}_{\mathrm{Neo1}}$",
        "DFG_Neo2": r"$\mathrm{DFG}_{\mathrm{Neo2}}$",
    }
    name_to_id = {v: k for k, v in id_to_name.items()}

    overlay_styles = [
        ("bioemu2",  dict(color="#E6194B", marker="D", s=46, edgecolor="black", linewidth=0.55, alpha=0.86, label="BioEmu-2 (n=200)", zorder=6)),
        ("gibbs300", dict(color="#FFB000", marker="s", s=44, edgecolor="black", linewidth=0.55, alpha=0.86, label="Gibbs 300 K (n=100)", zorder=7)),
        ("gibbs310", dict(color="#00E5FF", marker="v", s=50, edgecolor="black", linewidth=0.55, alpha=0.86, label="Gibbs 310 K (n=100)", zorder=7)),
        ("af2",      dict(color="#111111", marker="o", s=54, edgecolor="white", linewidth=0.65, alpha=0.92, label="AF2 subsampling (n=80)", zorder=8)),
    ]

    # Precompute conditional FES grids & stats per DFG state
    state_grids = {}
    vmax_global = 0.0
    for st in dfg_states:
        sid = name_to_id[st]
        mask = frame_core == sid
        w_s = weights[mask]
        w_s = w_s / w_s.sum()
        xc, yc, fes = compute_fes_2d(raw_phe_chi1[mask], dist_lys_glu[mask], weights=w_s, nbins=80)
        sb_md = float(w_s[dist_lys_glu[mask] < SALT_BRIDGE_CUTOFF_NM].sum() * 100.0)
        vmax_global = max(vmax_global, float(np.nanmax(fes)))
        state_grids[st] = (xc, yc, fes, sb_md)

    def _build_note(st: str, sb_md: float) -> str:
        lgu_md = 100.0 - sb_md
        lines = [
            r"$\mathrm{LG}_L$ / $\mathrm{LG}_U$ (%)",
            f"MD: {sb_md:.1f}% / {lgu_md:.1f}%",
        ]
        short = {"bioemu2": "BioEmu-2", "gibbs300": "Gibbs 300K", "gibbs310": "Gibbs 310K", "af2": "AF2"}
        for key, _ in overlay_styles:
            c1_e, lg_e, st_e = ens_points[key]
            m = st_e == st
            n_m = int(m.sum())
            if n_m > 0:
                lgl_e = float((lg_e[m] < SALT_BRIDGE_CUTOFF_NM).mean() * 100.0)
                lgu_e = 100.0 - lgl_e
                lines.append(f"{short[key]} (n={n_m}): {lgl_e:.0f}% / {lgu_e:.0f}%")
            else:
                lines.append(f"{short[key]}: n=0")
        return "\n".join(lines)

    # 1. Combined 2x2 Grid
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 11.4), sharex=True, sharey=True)
    panel_tags = ["A", "B", "C", "D"]
    levels = np.linspace(0.0, vmax_global, 100)
    cf = None

    for idx, (ax, st) in enumerate(zip(axes.flat, dfg_states)):
        xc, yc, fes, sb_md = state_grids[st]
        cf = ax.contourf(xc, yc, fes, levels=levels, cmap="nipy_spectral", alpha=0.52)

        for key, style in overlay_styles:
            c1_e, lg_e, st_e = ens_points[key]
            m = st_e == st
            if np.any(m):
                ax.scatter(c1_e[m], lg_e[m], **style)

        ax.axhline(y=SALT_BRIDGE_CUTOFF_NM, color="black", linestyle="--", linewidth=1.8, zorder=3)
        ax.axvline(x=0.0, color="black", linestyle="--", linewidth=1.8, zorder=3)
        ax.set_xlim(-np.pi, np.pi)
        ax.set_ylim(0.2, 2.2)
        ax.set_title(f"({panel_tags[idx]})  {state_titles[st]}", fontsize=18.5, fontweight="bold", pad=10)
        ax.tick_params(axis="both", labelsize=15.5)

        ax.text(
            0.97, 0.97, _build_note(st, sb_md),
            transform=ax.transAxes, ha="right", va="top", fontsize=10.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#BBBBBB", alpha=0.93),
            zorder=10,
        )

    axes[1, 0].set_xlabel(r"Phe401 $\chi_1$ (radian)", fontsize=20)
    axes[1, 1].set_xlabel(r"Phe401 $\chi_1$ (radian)", fontsize=20)
    axes[0, 0].set_ylabel("Distance Lys290--Glu305 (nm)", fontsize=20)
    axes[1, 0].set_ylabel("Distance Lys290--Glu305 (nm)", fontsize=20)

    # Shared legend cleanly above all 4 panels
    legend_handles = [
        Line2D([0], [0], marker=st["marker"], color="w", label=st["label"],
               markerfacecolor=st["color"], markeredgecolor=st["edgecolor"],
               markeredgewidth=0.9, markersize=9.5)
        for _, st in overlay_styles
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.47, 0.975),
        ncol=4,
        fontsize=12.5,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
    )

    fig.subplots_adjust(top=0.88, right=0.88, wspace=0.08, hspace=0.19)
    cbar_ax = fig.add_axes([0.90, 0.12, 0.024, 0.75])
    cbar = fig.colorbar(cf, cax=cbar_ax)
    cbar.set_label("free energy / kT", fontsize=18, labelpad=10)
    cbar.locator = MultipleLocator(2)
    cbar.update_ticks()
    cbar.ax.tick_params(labelsize=14)

    p_grid = fig_dir / "fes_abl_per_dfg_state_phe_chi1_lys_glu.png"
    fig.savefig(p_grid, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    # 2. Separate standalone figures (one per DFG state)
    standalone_paths = []
    for st in dfg_states:
        xc, yc, fes, sb_md = state_grids[st]
        fig, ax = plt.subplots(figsize=(10.5, 8.2))
        cf_s = plot_fes_background(ax, xc, yc, fes, alpha=0.52)

        for key, style in overlay_styles:
            c1_e, lg_e, st_e = ens_points[key]
            m = st_e == st
            if np.any(m):
                ax.scatter(c1_e[m], lg_e[m], **style)

        ax.axhline(y=SALT_BRIDGE_CUTOFF_NM, color="black", linestyle="--", linewidth=2.0, zorder=3)
        ax.axvline(x=0.0, color="black", linestyle="--", linewidth=2.0, zorder=3)
        ax.set_xlim(-np.pi, np.pi)
        ax.set_ylim(0.2, 2.2)
        ax.set_xlabel(r"Phe401 $\chi_1$ (radian)", fontsize=25)
        ax.set_ylabel("Distance Lys290--Glu305 (nm)", fontsize=25)
        ax.set_title(f"ABL Kinase — {state_titles[st]} (Core-Set PCCA+, $\\chi \\geq 0.80$)", fontsize=19, fontweight="bold", pad=68)
        ax.tick_params(axis="both", labelsize=21)

        ax.text(
            0.97, 0.97, _build_note(st, sb_md),
            transform=ax.transAxes, ha="right", va="top", fontsize=12.5,
            bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#BBBBBB", alpha=0.94),
            zorder=10,
        )

        leg = ax.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.015),
            ncol=2,
            fontsize=12.5,
            frameon=True,
            facecolor="white",
            edgecolor="#CCCCCC",
            framealpha=0.95,
        )
        leg.set_zorder(10)

        cbar = fig.colorbar(cf_s, ax=ax, pad=0.03, fraction=0.046)
        cbar.set_label("free energy / kT", fontsize=20, labelpad=10)
        cbar.locator = MultipleLocator(2)
        cbar.update_ticks()
        cbar.ax.tick_params(labelsize=16)

        fig.tight_layout()
        p_s = fig_dir / f"fes_abl_{st.lower()}_phe_chi1_lys_glu.png"
        fig.savefig(p_s, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        standalone_paths.append(p_s)

    return p_grid, standalone_paths


def run_pipeline(data_dir: Path, out_dir: Path, recompute_cif: bool = False) -> None:
    fig_dir = out_dir / "figures"
    res_dir = out_dir / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Loading ABL MD distance-dfg.pkl from {data_dir}...")
    with open(data_dir / "distance-dfg.pkl", "rb") as f:
        dist_dfg_list = pickle.load(f)
    dist_dfg = np.concatenate(dist_dfg_list).astype(np.float64)
    print(f"      MD frames: {dist_dfg.shape[0]:,} ({len(dist_dfg_list)} trajectories)")

    print(f"[2/4] Building distance MSM (msmdfg: k=100, max_iter=75, lag=1000) & Core-Set PCCA+ (chi >= {CORE_THRESHOLD:.2f})...")
    n_jobs = min(4, os.cpu_count() or 2)
    msm_dfg = build_reversible_msm(dist_dfg_list, n_clusters=100, max_iter=75, lagtime=1000, fixed_seed=1, n_jobs=n_jobs)
    pcca_dfg = compute_pcca(msm_dfg, n_metastable=4)
    id_to_name, centroids = label_pcca_dfg_states(dist_dfg, pcca_dfg.frame_assignments, msm_dfg.weights)
    micro_core = apply_core_threshold(pcca_dfg, CORE_THRESHOLD)
    frame_core = micro_core[np.concatenate(msm_dfg.dtrajs)]
    print(f"      Active states: {msm_dfg.n_active_states}/100")
    md_probs = state_probs_from_ids(frame_core, id_to_name, weights=msm_dfg.weights)
    for k in STATE_KEYS:
        if k in centroids:
            cx, cy = centroids[k]
            print(f"      {k:10s}: {md_probs[k]*100:5.2f}%  | core centroid (D1={cx:.2f} nm, D2={cy:.2f} nm)")
        else:
            print(f"      {k:10s}: {md_probs[k]*100:5.2f}%  | barrier/ridge (max chi < {CORE_THRESHOLD:.2f})")

    print("[3/4] Loading NMR/Imatinib/AF2 references and BioEmu-2/Gibbs features...")
    ref_dir = data_dir / "references"
    refs = {
        "af2":      load_pkl_concat(ref_dir / "af2_dfg.pkl"),
        "af2_phe":  load_pkl_concat(ref_dir / "af2_phe.pkl"),
        "af2_lys":  load_pkl_concat(ref_dir / "af2_lys.pkl"),
        "nmr_6xr6": load_pkl_concat(ref_dir / "nmr_6xr6_dfg.pkl"),
        "nmr_6xr7": load_pkl_concat(ref_dir / "nmr_6xr7_dfg.pkl"),
        "nmr_6xrg": load_pkl_concat(ref_dir / "nmr_6xrg_dfg.pkl"),
        "imatinib": load_pkl_concat(ref_dir / "imatinib_2hyy_dfg.pkl"),
    }
    raw_phe_md = load_pkl_concat(data_dir / "raw_features_phe.pkl")
    dist_lys_md = load_pkl_concat(data_dir / "distance-lys.pkl")
    gen = load_or_featurize_generative(data_dir, recompute=recompute_cif)
    bio_dfg = gen["bioemu2"]["dist_dfg_2d"]
    g300_dfg = gen["gibbs300"]["dist_dfg_2d"]
    g310_dfg = gen["gibbs310"]["dist_dfg_2d"]

    # Assign external ensembles via Core-Set PCCA+ (chi >= 0.80 -> core state; < 0.80 -> Transition)
    af2_ids = assign_points_to_pcca(refs["af2"], msm_dfg, pcca_dfg, core_threshold=CORE_THRESHOLD)
    bio_ids = assign_points_to_pcca(bio_dfg, msm_dfg, pcca_dfg, core_threshold=CORE_THRESHOLD)
    g300_ids = assign_points_to_pcca(g300_dfg, msm_dfg, pcca_dfg, core_threshold=CORE_THRESHOLD)
    g310_ids = assign_points_to_pcca(g310_dfg, msm_dfg, pcca_dfg, core_threshold=CORE_THRESHOLD)

    af2_probs = state_probs_from_ids(af2_ids, id_to_name)
    bio_probs = state_probs_from_ids(bio_ids, id_to_name)
    g300_probs = state_probs_from_ids(g300_ids, id_to_name)
    g310_probs = state_probs_from_ids(g310_ids, id_to_name)

    # Export quantitative CSVs
    pop_rows = []
    for name, n_samples, probs in [
        ("MD MSM", len(dist_dfg), md_probs),
        ("AF2 Subsampling", len(refs["af2"]), af2_probs),
        ("BioEmu-2", len(bio_dfg), bio_probs),
        ("Gibbs 300 K", len(g300_dfg), g300_probs),
        ("Gibbs 310 K", len(g310_dfg), g310_probs),
    ]:
        row = {"ensemble": name, "n_samples": int(n_samples)}
        for k in STATE_KEYS:
            row[f"{k}_pct"] = round(probs[k] * 100.0, 2)
        pop_rows.append(row)
    pd.DataFrame(pop_rows).to_csv(res_dir / "abl_dfg_state_populations.csv", index=False)

    full_map = {**id_to_name, -1: "Transition"}
    cv_frames = []
    for ens_name, pts, sids in [
        ("AF2_subsampling", refs["af2"], af2_ids),
        ("BioEmu2", bio_dfg, bio_ids),
        ("Gibbs_300K", g300_dfg, g300_ids),
        ("Gibbs_310K", g310_dfg, g310_ids),
    ]:
        micro = msm_dfg.clustering_model.transform(pts)
        max_chi = pcca_dfg.memberships[micro].max(axis=1)
        cv_frames.append(pd.DataFrame({
            "ensemble": ens_name,
            "model_index": np.arange(len(pts)),
            "phe401_cz_glu305_ca_nm": np.round(pts[:, 0], 6),
            "lys290_ca_phe401_cz_nm": np.round(pts[:, 1], 6),
            "pcca_max_membership": np.round(max_chi, 4),
            "pcca_core_dfg_state": [full_map[int(s)] for s in sids],
        }))
    pd.concat(cv_frames, ignore_index=True).to_csv(res_dir / "abl_ensemble_cvs.csv", index=False)

    print("[4/4] Computing msmdfg-reweighted 2D FES and rendering combined + separate figures...")
    xc, yc, fes = compute_fes_2d(dist_dfg[:, 0], dist_dfg[:, 1], weights=msm_dfg.weights, nbins=100)

    def _dfg_note(probs: dict[str, float]) -> str:
        return (
            f"$\\mathrm{{DFG}}_{{\\mathrm{{In}}}}$: {probs['DFG_In']*100:.1f}%\n"
            f"$\\mathrm{{DFG}}_{{\\mathrm{{Out}}}}$: {probs['DFG_Out']*100:.1f}%\n"
            f"$\\mathrm{{DFG}}_{{\\mathrm{{Neo1}}}}$: {probs['DFG_Neo1']*100:.1f}%\n"
            f"$\\mathrm{{DFG}}_{{\\mathrm{{Neo2}}}}$: {probs['DFG_Neo2']*100:.1f}%\n"
            f"Transition: {probs['Transition']*100:.1f}%"
        )

    # (1) Combined FES overlay (all ensembles + experimental references)
    plot_fes_overlay(
        xc, yc, fes,
        series=[
            (refs["af2"][:, 0], refs["af2"][:, 1], SCATTER_STYLES["af2"]),
            (bio_dfg[:, 0], bio_dfg[:, 1], SCATTER_STYLES["bioemu2"]),
            (g300_dfg[:, 0], g300_dfg[:, 1], SCATTER_STYLES["gibbs300"]),
            (g310_dfg[:, 0], g310_dfg[:, 1], SCATTER_STYLES["gibbs310"]),
            (refs["nmr_6xr6"][:, 0], refs["nmr_6xr6"][:, 1], SCATTER_STYLES["nmr_6xr6"]),
            (refs["nmr_6xr7"][:, 0], refs["nmr_6xr7"][:, 1], SCATTER_STYLES["nmr_6xr7"]),
            (refs["nmr_6xrg"][:, 0], refs["nmr_6xrg"][:, 1], SCATTER_STYLES["nmr_6xrg"]),
            (refs["imatinib"][:, 0], refs["imatinib"][:, 1], SCATTER_STYLES["imatinib"]),
        ],
        xlabel="Phe401-CZ--Glu305-CA (nm)",
        ylabel="Lys290-CA--Phe401-CZ (nm)",
        xlim=(0.2, 2.2),
        ylim=(0.2, 2.2),
        out_path=fig_dir / "fes_abl_dfg_combined.png",
        equal_aspect=True,
        fes_alpha=0.50,
        legend_above=True,
    )

    # (2) 2x2 Comparison Panels FES
    plot_fes_panels(
        xc, yc, fes,
        panels=[
            {
                "title": "Experimental & AF2 (n = 80)",
                "series": [
                    (refs["af2"][:, 0], refs["af2"][:, 1], SCATTER_STYLES["af2"]),
                    (refs["nmr_6xr6"][:, 0], refs["nmr_6xr6"][:, 1], SCATTER_STYLES["nmr_6xr6"]),
                    (refs["nmr_6xr7"][:, 0], refs["nmr_6xr7"][:, 1], SCATTER_STYLES["nmr_6xr7"]),
                    (refs["nmr_6xrg"][:, 0], refs["nmr_6xrg"][:, 1], SCATTER_STYLES["nmr_6xrg"]),
                    (refs["imatinib"][:, 0], refs["imatinib"][:, 1], SCATTER_STYLES["imatinib"]),
                ],
                "show_legend": True,
            },
            {
                "title": "BioEmu-2 (n = 200)",
                "series": [
                    (bio_dfg[:, 0], bio_dfg[:, 1], {**SCATTER_STYLES["bioemu2"], "s": 48, "alpha": 0.88}),
                    (refs["imatinib"][:, 0], refs["imatinib"][:, 1], SCATTER_STYLES["imatinib"]),
                ],
                "annotation": _dfg_note(bio_probs),
            },
            {
                "title": "Gibbs 300 K (n = 100)",
                "series": [
                    (g300_dfg[:, 0], g300_dfg[:, 1], {**SCATTER_STYLES["gibbs300"], "s": 50, "alpha": 0.88}),
                    (refs["imatinib"][:, 0], refs["imatinib"][:, 1], SCATTER_STYLES["imatinib"]),
                ],
                "annotation": _dfg_note(g300_probs),
            },
            {
                "title": "Gibbs 310 K (n = 100)",
                "series": [
                    (g310_dfg[:, 0], g310_dfg[:, 1], {**SCATTER_STYLES["gibbs310"], "s": 54, "alpha": 0.88}),
                    (refs["imatinib"][:, 0], refs["imatinib"][:, 1], SCATTER_STYLES["imatinib"]),
                ],
                "annotation": _dfg_note(g310_probs),
            },
        ],
        xlabel="Phe401-CZ--Glu305-CA (nm)",
        ylabel="Lys290-CA--Phe401-CZ (nm)",
        xlim=(0.2, 2.2),
        ylim=(0.2, 2.2),
        out_path=fig_dir / "fes_abl_dfg_panels.png",
        equal_aspect=True,
        fes_alpha=0.55,
        figsize=(13.5, 11.5),
    )

    # (3) Separate standalone FES figures (one per ensemble/view)
    standalone_fes_specs = [
        (
            "fes_abl_dfg_exp_af2.png",
            [
                (refs["af2"][:, 0], refs["af2"][:, 1], SCATTER_STYLES["af2"]),
                (refs["nmr_6xr6"][:, 0], refs["nmr_6xr6"][:, 1], SCATTER_STYLES["nmr_6xr6"]),
                (refs["nmr_6xr7"][:, 0], refs["nmr_6xr7"][:, 1], SCATTER_STYLES["nmr_6xr7"]),
                (refs["nmr_6xrg"][:, 0], refs["nmr_6xrg"][:, 1], SCATTER_STYLES["nmr_6xrg"]),
                (refs["imatinib"][:, 0], refs["imatinib"][:, 1], SCATTER_STYLES["imatinib"]),
            ],
        ),
        (
            "fes_abl_dfg_bioemu2.png",
            [
                (bio_dfg[:, 0], bio_dfg[:, 1], {**SCATTER_STYLES["bioemu2"], "s": 52}),
                (refs["nmr_6xr6"][:, 0], refs["nmr_6xr6"][:, 1], {**SCATTER_STYLES["nmr_6xr6"], "alpha": 0.75}),
                (refs["nmr_6xrg"][:, 0], refs["nmr_6xrg"][:, 1], {**SCATTER_STYLES["nmr_6xrg"], "alpha": 0.85}),
                (refs["imatinib"][:, 0], refs["imatinib"][:, 1], SCATTER_STYLES["imatinib"]),
            ],
        ),
        (
            "fes_abl_dfg_gibbs_300K.png",
            [
                (g300_dfg[:, 0], g300_dfg[:, 1], {**SCATTER_STYLES["gibbs300"], "s": 52}),
                (refs["nmr_6xr6"][:, 0], refs["nmr_6xr6"][:, 1], {**SCATTER_STYLES["nmr_6xr6"], "alpha": 0.75}),
                (refs["nmr_6xrg"][:, 0], refs["nmr_6xrg"][:, 1], {**SCATTER_STYLES["nmr_6xrg"], "alpha": 0.85}),
                (refs["imatinib"][:, 0], refs["imatinib"][:, 1], SCATTER_STYLES["imatinib"]),
            ],
        ),
        (
            "fes_abl_dfg_gibbs_310K.png",
            [
                (g310_dfg[:, 0], g310_dfg[:, 1], {**SCATTER_STYLES["gibbs310"], "s": 56}),
                (refs["nmr_6xr6"][:, 0], refs["nmr_6xr6"][:, 1], {**SCATTER_STYLES["nmr_6xr6"], "alpha": 0.75}),
                (refs["nmr_6xrg"][:, 0], refs["nmr_6xrg"][:, 1], {**SCATTER_STYLES["nmr_6xrg"], "alpha": 0.85}),
                (refs["imatinib"][:, 0], refs["imatinib"][:, 1], SCATTER_STYLES["imatinib"]),
            ],
        ),
    ]
    for fn, ser in standalone_fes_specs:
        plot_fes_overlay(
            xc, yc, fes,
            series=ser,
            xlabel="Phe401-CZ--Glu305-CA (nm)",
            ylabel="Lys290-CA--Phe401-CZ (nm)",
            xlim=(0.2, 2.2),
            ylim=(0.2, 2.2),
            out_path=fig_dir / fn,
            equal_aspect=True,
            fes_alpha=0.55,
            legend_above=False,
        )

    # (4) Core-Set PCCA+ partition maps (original NMR/Imatinib + crisp BioEmu-2/Gibbs overlay)
    plot_pcca_state_map(dist_dfg, frame_core, id_to_name, refs, fig_dir / "pcca_abl_dfg_state_map.png", core_threshold=CORE_THRESHOLD)
    plot_pcca_state_map_generative(
        dist_dfg, frame_core, id_to_name,
        bio_dfg, g300_dfg, g310_dfg, refs["imatinib"],
        fig_dir / "pcca_abl_dfg_state_map_generative.png",
        core_threshold=CORE_THRESHOLD,
    )

    # (5) Independent & Combined 2x3 DFG State Pie Charts + Explicit Legend
    state_desc_full = {
        "DFG_In":     f"$\\mathrm{{DFG}}_{{\\mathrm{{In}}}}$ ($\\chi \\geq {CORE_THRESHOLD:.2f}$): Active core ($D_1={centroids['DFG_In'][0]:.2f}$, $D_2={centroids['DFG_In'][1]:.2f}$ nm; NMR 6XR6)",
        "DFG_Out":    f"$\\mathrm{{DFG}}_{{\\mathrm{{Out}}}}$ ($\\chi \\geq {CORE_THRESHOLD:.2f}$): Inactive core ($D_1={centroids['DFG_Out'][0]:.2f}$, $D_2={centroids['DFG_Out'][1]:.2f}$ nm; 6XRG & 2HYY)",
        "DFG_Neo1":   f"$\\mathrm{{DFG}}_{{\\mathrm{{Neo1}}}}$ ($\\chi \\geq {CORE_THRESHOLD:.2f}$): Lower basin ($D_1={centroids['DFG_Neo1'][0]:.2f}$, $D_2={centroids['DFG_Neo1'][1]:.2f}$ nm)",
        "DFG_Neo2":   f"$\\mathrm{{DFG}}_{{\\mathrm{{Neo2}}}}$ ($\\chi \\geq {CORE_THRESHOLD:.2f}$): Extended DFG-out ($D_1={centroids['DFG_Neo2'][0]:.2f}$, $D_2={centroids['DFG_Neo2'][1]:.2f}$ nm)",
        "Transition": f"Transition ($\\max\\,\\chi < {CORE_THRESHOLD:.2f}$): Saddle / barrier ridge between core basins",
    }
    state_desc_compact = {
        "DFG_In":     f"$\\mathrm{{DFG}}_{{\\mathrm{{In}}}}$ ($\\chi \\geq 0.80$; $D_1={centroids['DFG_In'][0]:.2f}$, $D_2={centroids['DFG_In'][1]:.2f}$ nm)",
        "DFG_Out":    f"$\\mathrm{{DFG}}_{{\\mathrm{{Out}}}}$ ($\\chi \\geq 0.80$; $D_1={centroids['DFG_Out'][0]:.2f}$, $D_2={centroids['DFG_Out'][1]:.2f}$ nm)",
        "DFG_Neo1":   f"$\\mathrm{{DFG}}_{{\\mathrm{{Neo1}}}}$ ($\\chi \\geq 0.80$; $D_1={centroids['DFG_Neo1'][0]:.2f}$, $D_2={centroids['DFG_Neo1'][1]:.2f}$ nm)",
        "DFG_Neo2":   f"$\\mathrm{{DFG}}_{{\\mathrm{{Neo2}}}}$ ($\\chi \\geq 0.80$; $D_1={centroids['DFG_Neo2'][0]:.2f}$, $D_2={centroids['DFG_Neo2'][1]:.2f}$ nm)",
        "Transition": r"Transition ($\max\,\chi < 0.80$; barrier ridge)",
    }

    for fn, title, probs in [
        ("pie_dfg_md_msm.png",     "MD MSM",                   md_probs),
        ("pie_dfg_af2.png",        "AF2 Subsampling (n = 80)", af2_probs),
        ("pie_dfg_bioemu2.png",    "BioEmu-2 (n = 200)",       bio_probs),
        ("pie_dfg_gibbs_300K.png", "Gibbs 300 K (n = 100)",    g300_probs),
        ("pie_dfg_gibbs_310K.png", "Gibbs 310 K (n = 100)",    g310_probs),
    ]:
        plot_standalone_pie(title, probs, STATE_KEYS, STATE_LABELS, STATE_COLORS, TEXT_COLORS, fig_dir / fn)

    plot_standalone_legend(
        STATE_KEYS,
        state_desc_full,
        STATE_COLORS,
        title=r"ABL Kinase Core-Set PCCA+ DFG Classification ($\chi \geq 0.80$)   [$D_1$: Phe401-CZ–Glu305-CA;  $D_2$: Lys290-CA–Phe401-CZ]",
        out_path=fig_dir / "pie_dfg_legend.png",
    )

    plot_multipanel_pie(
        ensembles=[
            ("MD MSM",                    md_probs),
            ("AF2 Subsampling\n(n = 80)", af2_probs),
            ("BioEmu-2\n(n = 200)",       bio_probs),
            ("Gibbs 300 K\n(n = 100)",    g300_probs),
            ("Gibbs 310 K\n(n = 100)",    g310_probs),
        ],
        state_keys=STATE_KEYS,
        state_labels=STATE_LABELS,
        state_desc_compact=state_desc_compact,
        state_colors=STATE_COLORS,
        text_colors=TEXT_COLORS,
        suptitle=r"ABL Kinase DFG Conformational State Populations (Core-Set PCCA+, $\chi \geq 0.80$)",
        legend_title="Core-Set PCCA+ DFG States",
        legend_note=r"$D_1$: Phe401-CZ–Glu305-CA   |   $D_2$: Lys290-CA–Phe401-CZ",
        out_path=fig_dir / "dfg_states_pie_combined.png",
    )

    # (6) Per-DFG-state Phe401 chi1 vs Lys290-Glu305 (salt bridge) conditional FES + CSV summary
    ens_points = {
        "af2":      (refs["af2_phe"][:, 0], refs["af2_lys"][:, 0], np.array([full_map[int(s)] for s in af2_ids])),
        "bioemu2":  (gen["bioemu2"]["phe401_chi1_rad"], gen["bioemu2"]["dist_lys290_nz_glu305_cd_nm"], np.array([full_map[int(s)] for s in bio_ids])),
        "gibbs300": (gen["gibbs300"]["phe401_chi1_rad"], gen["gibbs300"]["dist_lys290_nz_glu305_cd_nm"], np.array([full_map[int(s)] for s in g300_ids])),
        "gibbs310": (gen["gibbs310"]["phe401_chi1_rad"], gen["gibbs310"]["dist_lys290_nz_glu305_cd_nm"], np.array([full_map[int(s)] for s in g310_ids])),
    }
    plot_per_dfg_state_phe_lys_fes(
        raw_phe_md[:, 0], dist_lys_md[:, 0], frame_core, msm_dfg.weights, id_to_name, ens_points, fig_dir
    )

    sb_rows = []
    name_to_id_full = {v: k for k, v in full_map.items()}
    for st in STATE_KEYS:
        sid = name_to_id_full[st]
        m_md = frame_core == sid
        w_s = msm_dfg.weights[m_md] / msm_dfg.weights[m_md].sum()
        row = {
            "dfg_state": st,
            "md_frames": int(m_md.sum()),
            "md_salt_bridge_formed_pct": round(float(w_s[dist_lys_md[m_md, 0] < SALT_BRIDGE_CUTOFF_NM].sum() * 100.0), 2),
        }
        for key in ["af2", "bioemu2", "gibbs300", "gibbs310"]:
            _, lg_e, st_e = ens_points[key]
            m_e = st_e == st
            row[f"{key}_n"] = int(m_e.sum())
            row[f"{key}_sb_formed_pct"] = round(float((lg_e[m_e] < SALT_BRIDGE_CUTOFF_NM).mean() * 100.0), 2) if m_e.any() else np.nan
        sb_rows.append(row)
    pd.DataFrame(sb_rows).to_csv(res_dir / "abl_per_dfg_state_saltbridge.csv", index=False)

    print(f"Exported ABL results to {res_dir} and figures to {fig_dir}")


def main() -> None:
    default_data_dir = Path(__file__).resolve().parent / "data"
    parser = argparse.ArgumentParser(description="Run ABL Kinase AI-augmented MD-MSM vs. Generative AI benchmark.")
    parser.add_argument("--data-dir", type=Path, default=default_data_dir, help="Path to ABL data directory (defaults to systems/abl/data).")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent, help="Output directory for figures/ and results/.")
    parser.add_argument("--featurize-only", action="store_true", help="Only extract and save BioEmu-2/Gibbs angle & distance pickles/CSVs.")
    parser.add_argument("--recompute-cif", action="store_true", help="Force re-extraction from mmCIF files even if featurized pickles exist.")
    args = parser.parse_args()

    if args.featurize_only:
        print(f"Extracting ABL generative ensemble features from {args.data_dir}...")
        featurize_generative_ensembles(args.data_dir, featurized_out_dir=args.data_dir / "featurized")
        return

    run_pipeline(args.data_dir, args.out_dir, recompute_cif=args.recompute_cif)


if __name__ == "__main__":
    main()
