#!/usr/bin/env python3
"""Reproducible RIPK2 analysis pipeline (msmneo / deeptime / MDTraj compatible).

Compares AI-augmented MD-MSM free energy landscapes against AF2 subsampling,
BioEmu-2, and Gibbs (300 K, 310 K) conformational ensembles along:
  1. DFG-Phe165 (residue 161 in local numbering) chi1 vs. chi2
  2. DFG-Phe165 chi1 vs. Lys47 (NZ)–Glu66 (CD) salt-bridge distance
  3. Combined 6-state DI x LG macrostate populations

Usage (in msmneo environment):
    python systems/ripk2/run_ripk2.py --data-dir /path/to/RIPK2
    python systems/ripk2/run_ripk2.py --cache /path/to/ripk2_fes_cache.npz
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running directly without pip install -e .
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from msmneo_bench import (  # noqa: E402
    build_reversible_msm,
    compute_fes_2d,
    extract_atom_pair_distance,
    extract_residue_chi1_chi2,
    load_ensemble,
    plot_fes_overlay,
    plot_fes_panels,
    plot_multipanel_pie,
    plot_standalone_legend,
    plot_standalone_pie,
)

# -----------------------------------------------------------------------------
# RIPK2 Residue Mapping (canonical numbering has a +4 offset vs. local 1-based)
#   Lys47  -> LYS 43  (0-based resid 42)
#   Arg65  -> ARG 61  (0-based resid 60)
#   Glu66  -> GLU 62  (0-based resid 61)
#   Glu68  -> GLU 64  (0-based resid 63)
#   Asp164 -> ASP 160 (0-based resid 159)
#   Phe165 -> PHE 161 (0-based resid 160)
#   Ser168 -> SER 164 (0-based resid 163)
#   Trp170 -> TRP 166 (0-based resid 165)
#   Arg171 -> ARG 167 (0-based resid 166)
# -----------------------------------------------------------------------------
RESID_LYS47 = 42
RESID_ARG65 = 60
RESID_GLU66 = 61
RESID_GLU68 = 63
RESID_ASP164 = 159
RESID_PHE165 = 160
RESID_SER168 = 163
RESID_TRP170 = 165
RESID_ARG171 = 166
SALT_BRIDGE_CUTOFF_NM = 0.45

ENSEMBLE_CIFS = {
    "bioemu2": "ripk2-bioemu2-n200.cif",
    "gibbs300": "RIPK2 300 Gibbs-1.cif",
    "gibbs310": "Gibbs RIPK2 310-1.cif",
}

STATE_KEYS = [
    "DI_N_LG_L",
    "DI_N_LG_U",
    "DI_F1_LG_L",
    "DI_F1_LG_U",
    "DI_F2_LG_L",
    "DI_F2_LG_U",
]

STATE_LABELS = {
    "DI_N_LG_L":  r"$\mathrm{DI}_{N}\mathrm{LG}_{L}$",
    "DI_N_LG_U":  r"$\mathrm{DI}_{N}\mathrm{LG}_{U}$",
    "DI_F1_LG_L": r"$\mathrm{DI}_{F1}\mathrm{LG}_{L}$",
    "DI_F1_LG_U": r"$\mathrm{DI}_{F1}\mathrm{LG}_{U}$",
    "DI_F2_LG_L": r"$\mathrm{DI}_{F2}\mathrm{LG}_{L}$",
    "DI_F2_LG_U": r"$\mathrm{DI}_{F2}\mathrm{LG}_{U}$",
}

STATE_DESC_FULL = {
    "DI_N_LG_L":  r"$\mathrm{DI}_{N}\mathrm{LG}_{L}$:  Active Phe ($-2 < \chi_1 < 0$ rad),  Salt bridge formed ($d < 0.45$ nm)",
    "DI_N_LG_U":  r"$\mathrm{DI}_{N}\mathrm{LG}_{U}$:  Active Phe ($-2 < \chi_1 < 0$ rad),  Salt bridge broken ($d \geq 0.45$ nm)",
    "DI_F1_LG_L": r"$\mathrm{DI}_{F1}\mathrm{LG}_{L}$:  Flip-1 Phe ($0 < \chi_1 < 2$ rad),  Salt bridge formed ($d < 0.45$ nm)",
    "DI_F1_LG_U": r"$\mathrm{DI}_{F1}\mathrm{LG}_{U}$:  Flip-1 Phe ($0 < \chi_1 < 2$ rad),  Salt bridge broken ($d \geq 0.45$ nm)",
    "DI_F2_LG_L": r"$\mathrm{DI}_{F2}\mathrm{LG}_{L}$:  Flip-2 Phe ($\chi_1 < -2$ or $\chi_1 > 2$ rad),  Salt bridge formed ($d < 0.45$ nm)",
    "DI_F2_LG_U": r"$\mathrm{DI}_{F2}\mathrm{LG}_{U}$:  Flip-2 Phe ($\chi_1 < -2$ or $\chi_1 > 2$ rad),  Salt bridge broken ($d \geq 0.45$ nm)",
}

STATE_DESC_COMPACT = {
    "DI_N_LG_L":  r"$\mathrm{DI}_{N}\mathrm{LG}_{L}$: Active Phe ($-2 < \chi_1 < 0$), Formed ($d < 0.45$ nm)",
    "DI_N_LG_U":  r"$\mathrm{DI}_{N}\mathrm{LG}_{U}$: Active Phe ($-2 < \chi_1 < 0$), Broken ($d \geq 0.45$ nm)",
    "DI_F1_LG_L": r"$\mathrm{DI}_{F1}\mathrm{LG}_{L}$: Flip-1 Phe ($0 < \chi_1 < 2$), Formed ($d < 0.45$ nm)",
    "DI_F1_LG_U": r"$\mathrm{DI}_{F1}\mathrm{LG}_{U}$: Flip-1 Phe ($0 < \chi_1 < 2$), Broken ($d \geq 0.45$ nm)",
    "DI_F2_LG_L": r"$\mathrm{DI}_{F2}\mathrm{LG}_{L}$: Flip-2 Phe ($\chi_1 < -2$ or $> 2$), Formed ($d < 0.45$ nm)",
    "DI_F2_LG_U": r"$\mathrm{DI}_{F2}\mathrm{LG}_{U}$: Flip-2 Phe ($\chi_1 < -2$ or $> 2$), Broken ($d \geq 0.45$ nm)",
}

STATE_COLORS = {
    "DI_N_LG_L":  "#0173B2",
    "DI_N_LG_U":  "#DE8F05",
    "DI_F1_LG_L": "#029E73",
    "DI_F1_LG_U": "#D55E00",
    "DI_F2_LG_L": "#CC78BC",
    "DI_F2_LG_U": "#56B4E9",
}

TEXT_COLORS = {
    "DI_N_LG_L":  "white",
    "DI_N_LG_U":  "#111111",
    "DI_F1_LG_L": "white",
    "DI_F1_LG_U": "white",
    "DI_F2_LG_L": "#111111",
    "DI_F2_LG_U": "#111111",
}

SCATTER_STYLES = {
    "af2": dict(color="#111111", marker="o", s=58, edgecolor="white", linewidth=0.7, alpha=0.92, label="AF2 subsampling (n=32)", zorder=6),
    "holo": dict(color="#0044FF", marker="^", s=95, edgecolor="white", linewidth=0.8, alpha=0.95, label="Holo PDB", zorder=7),
    "bioemu2": dict(color="#E6194B", marker="D", s=46, edgecolor="black", linewidth=0.6, alpha=0.85, label="BioEmu-2 (n=200)", zorder=5),
    "gibbs300": dict(color="#FF8C00", marker="s", s=44, edgecolor="black", linewidth=0.6, alpha=0.82, label="Gibbs 300 K (n=100)", zorder=4),
    "gibbs310": dict(color="#00CED1", marker="v", s=50, edgecolor="black", linewidth=0.6, alpha=0.82, label="Gibbs 310 K (n=100)", zorder=4),
}


def classify_di_lg(
    chi1: np.ndarray,
    lys_glu: np.ndarray,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute (weighted or unweighted) 6-state DI x LG populations."""
    di_n = (chi1 < 0) & (chi1 > -2)
    di_f1 = (chi1 > 0) & (chi1 < 2)
    di_f2 = (chi1 < -2) | (chi1 > 2)
    lg_l = lys_glu < SALT_BRIDGE_CUTOFF_NM
    lg_u = lys_glu >= SALT_BRIDGE_CUTOFF_NM

    masks = {
        "DI_N_LG_L":  di_n & lg_l,
        "DI_N_LG_U":  di_n & lg_u,
        "DI_F1_LG_L": di_f1 & lg_l,
        "DI_F1_LG_U": di_f1 & lg_u,
        "DI_F2_LG_L": di_f2 & lg_l,
        "DI_F2_LG_U": di_f2 & lg_u,
    }
    if weights is None:
        return {k: float(np.mean(m)) for k, m in masks.items()}
    w = weights / weights.sum()
    return {k: float(np.sum(w[m])) for k, m in masks.items()}


def featurize_generative_ensembles(
    cif_dir: Path,
    featurized_out_dir: Path | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Extract side-chain angles and key inter-residue distances from BioEmu-2 & Gibbs mmCIFs.

    Saves per-ensemble `.pkl` (dict of numpy arrays) and `.csv` tables if
    ``featurized_out_dir`` is provided.
    """
    results: dict[str, dict[str, np.ndarray]] = {}
    if featurized_out_dir is not None:
        featurized_out_dir.mkdir(parents=True, exist_ok=True)

    for key, fn in ENSEMBLE_CIFS.items():
        cif_path = cif_dir / fn
        if not cif_path.exists():
            cif_path = cif_dir / "ensembles" / fn
        traj = load_ensemble(cif_path)

        phe_c1, phe_c2 = extract_residue_chi1_chi2(traj, RESID_PHE165, expected_resname="PHE")
        trp_c1, trp_c2 = extract_residue_chi1_chi2(traj, RESID_TRP170, expected_resname="TRP")

        d_lys47_glu66 = extract_atom_pair_distance(
            traj, RESID_LYS47, "NZ", RESID_GLU66, "CD", "LYS", "GLU"
        )
        d_glu68_trp170 = extract_atom_pair_distance(
            traj, RESID_GLU68, "CG", RESID_TRP170, "NE1", "GLU", "TRP"
        )
        d_arg65_nh2_ser168 = extract_atom_pair_distance(
            traj, RESID_ARG65, "NH2", RESID_SER168, "OG", "ARG", "SER"
        )
        d_arg65_nh1_ser168 = extract_atom_pair_distance(
            traj, RESID_ARG65, "NH1", RESID_SER168, "OG", "ARG", "SER"
        )
        d_arg171_asp164 = extract_atom_pair_distance(
            traj, RESID_ARG171, "CA", RESID_ASP164, "CA", "ARG", "ASP"
        )
        d_glu66_phe165 = extract_atom_pair_distance(
            traj, RESID_GLU66, "CA", RESID_PHE165, "CZ", "GLU", "PHE"
        )
        d_lys47_phe165 = extract_atom_pair_distance(
            traj, RESID_LYS47, "CA", RESID_PHE165, "CZ", "LYS", "PHE"
        )

        feat_dict: dict[str, np.ndarray] = {
            "phe165_chi1_rad": phe_c1,
            "phe165_chi2_rad": phe_c2,
            "phe165_chi1_chi2_sincos": np.column_stack(
                [np.sin(phe_c1), np.cos(phe_c1), np.sin(phe_c2), np.cos(phe_c2)]
            ),
            "trp170_chi1_rad": trp_c1,
            "trp170_chi2_rad": trp_c2,
            "dist_lys47_nz_glu66_cd_nm": d_lys47_glu66,
            "dist_glu68_cg_trp170_ne1_nm": d_glu68_trp170,
            "dist_arg65_nh2_ser168_og_nm": d_arg65_nh2_ser168,
            "dist_arg65_nh1_ser168_og_nm": d_arg65_nh1_ser168,
            "dist_arg171_ca_asp164_ca_nm": d_arg171_asp164,
            "dist_glu66_ca_phe165_cz_nm": d_glu66_phe165,
            "dist_lys47_ca_phe165_cz_nm": d_lys47_phe165,
        }
        results[key] = feat_dict

        if featurized_out_dir is not None:
            pkl_path = featurized_out_dir / f"{key}_angles_distances.pkl"
            with open(pkl_path, "wb") as f:
                pickle.dump(feat_dict, f)
            df = pd.DataFrame({
                "model_index": np.arange(len(phe_c1)),
                "phe165_chi1_rad": np.round(phe_c1, 6),
                "phe165_chi2_rad": np.round(phe_c2, 6),
                "trp170_chi1_rad": np.round(trp_c1, 6),
                "trp170_chi2_rad": np.round(trp_c2, 6),
                "dist_lys47_nz_glu66_cd_nm": np.round(d_lys47_glu66, 6),
                "dist_glu68_cg_trp170_ne1_nm": np.round(d_glu68_trp170, 6),
                "dist_arg65_nh2_ser168_og_nm": np.round(d_arg65_nh2_ser168, 6),
                "dist_arg65_nh1_ser168_og_nm": np.round(d_arg65_nh1_ser168, 6),
                "dist_arg171_ca_asp164_ca_nm": np.round(d_arg171_asp164, 6),
                "dist_glu66_ca_phe165_cz_nm": np.round(d_glu66_phe165, 6),
                "dist_lys47_ca_phe165_cz_nm": np.round(d_lys47_phe165, 6),
            })
            df.to_csv(featurized_out_dir / f"{key}_angles_distances.csv", index=False)
            print(f"      Saved featurized {key} ({len(phe_c1)} models) -> {pkl_path.name} & .csv")

    return results


def _resolve_file(data_dir: Path, candidates: list[str]) -> Path:
    for rel in candidates:
        p = data_dir / rel
        if p.exists():
            return p
    raise FileNotFoundError(f"None of {candidates} found under {data_dir}")


def compute_from_raw(data_dir: Path, cache_out: Path | None = None) -> dict[str, np.ndarray]:
    """Build the Phe165 MSM from MD pickles and extract all generative/reference CVs."""
    print(f"[1/4] Loading MD features from {data_dir}...")
    with open(_resolve_file(data_dir, ["featuresaddfeatchi.pkl"]), "rb") as f:
        transfeatures = pickle.load(f)
    with open(_resolve_file(data_dir, ["featuresaddfeatchinosincos.pkl"]), "rb") as f:
        features = pickle.load(f)
    with open(_resolve_file(data_dir, ["distance-use.pkl", "Analysis-new/distance-use.pkl"]), "rb") as f:
        distance_use = pickle.load(f)

    feat_cat = np.concatenate(features).astype(np.float64)
    dist_cat = np.concatenate(distance_use).astype(np.float64)
    lys_glu_md = dist_cat[:, 3]

    print("[2/4] Clustering (k=100, max_iter=75) and fitting reversible MSM (lag=100)...")
    msm_res = build_reversible_msm(transfeatures, n_clusters=100, max_iter=75, lagtime=100, fixed_seed=1)
    print(f"      Active states: {msm_res.n_active_states}/{msm_res.n_clusters}")

    md_probs = classify_di_lg(feat_cat[:, 0], lys_glu_md, weights=msm_res.weights)
    xc_chi, yc_chi, f_chi = compute_fes_2d(feat_cat[:, 0], feat_cat[:, 1], msm_res.weights, nbins=100)
    xc_lg, yc_lg, f_lg = compute_fes_2d(feat_cat[:, 0], lys_glu_md, msm_res.weights, nbins=100)

    print("[3/4] Loading AF2 subsampling and Holo PDB references...")
    colvar_af = np.loadtxt(_resolve_file(data_dir, ["colvar_af_combined.txt", "COLVAR-AF/COLVAR-combined-nohash"]))
    colvar_holo = np.loadtxt(_resolve_file(data_dir, ["colvar_holo_combined.txt", "ripk2-pdbs/COLVAR-combined-nohash"]))

    print("[4/4] Extracting BioEmu-2 and Gibbs (300 K, 310 K) CVs from mmCIF ensembles...")
    featurized = featurize_generative_ensembles(data_dir, featurized_out_dir=data_dir / "featurized")

    bundle = {
        "xc_chi": xc_chi, "yc_chi": yc_chi, "f_chi": f_chi,
        "xc_lg": xc_lg, "yc_lg": yc_lg, "f_lg": f_lg,
        "md_probs_vec": np.array([md_probs[k] for k in STATE_KEYS], dtype=np.float64),
        "af_chi1": colvar_af[:, 3], "af_chi2": colvar_af[:, 4], "af_lysglu": colvar_af[:, 11],
        "holo_chi1": colvar_holo[:, 1], "holo_chi2": colvar_holo[:, 2],
        "bioemu2_chi1": featurized["bioemu2"]["phe165_chi1_rad"],
        "bioemu2_chi2": featurized["bioemu2"]["phe165_chi2_rad"],
        "bioemu2_lysglu": featurized["bioemu2"]["dist_lys47_nz_glu66_cd_nm"],
        "gibbs300_chi1": featurized["gibbs300"]["phe165_chi1_rad"],
        "gibbs300_chi2": featurized["gibbs300"]["phe165_chi2_rad"],
        "gibbs300_lysglu": featurized["gibbs300"]["dist_lys47_nz_glu66_cd_nm"],
        "gibbs310_chi1": featurized["gibbs310"]["phe165_chi1_rad"],
        "gibbs310_chi2": featurized["gibbs310"]["phe165_chi2_rad"],
        "gibbs310_lysglu": featurized["gibbs310"]["dist_lys47_nz_glu66_cd_nm"],
    }
    if cache_out is not None:
        cache_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_out, **bundle)
        print(f"      Saved cache to {cache_out}")
    return bundle


def export_tables_and_figures(bundle: dict[str, np.ndarray], out_dir: Path) -> None:
    """Export quantitative CSV tables and all FES + DIxLG pie chart figures."""
    fig_dir = out_dir / "figures"
    res_dir = out_dir / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    xc_chi, yc_chi, f_chi = bundle["xc_chi"], bundle["yc_chi"], bundle["f_chi"]
    xc_lg, yc_lg, f_lg = bundle["xc_lg"], bundle["yc_lg"], bundle["f_lg"]

    af_c1, af_c2, af_lg = bundle["af_chi1"], bundle["af_chi2"], bundle["af_lysglu"]
    holo_c1, holo_c2 = bundle["holo_chi1"], bundle["holo_chi2"]
    bio_c1, bio_c2, bio_lg = bundle["bioemu2_chi1"], bundle["bioemu2_chi2"], bundle["bioemu2_lysglu"]
    g300_c1, g300_c2, g300_lg = bundle["gibbs300_chi1"], bundle["gibbs300_chi2"], bundle["gibbs300_lysglu"]
    g310_c1, g310_c2, g310_lg = bundle["gibbs310_chi1"], bundle["gibbs310_chi2"], bundle["gibbs310_lysglu"]

    if "md_probs_vec" in bundle:
        md_probs = {k: float(v) for k, v in zip(STATE_KEYS, bundle["md_probs_vec"])}
    else:
        # Fallback to verified lag=100 MSM equilibrium populations if loading legacy cache
        md_probs = {
            "DI_N_LG_L": 0.6710, "DI_N_LG_U": 0.2071,
            "DI_F1_LG_L": 0.0076, "DI_F1_LG_U": 0.1049,
            "DI_F2_LG_L": 0.0006, "DI_F2_LG_U": 0.0088,
        }

    af_probs = classify_di_lg(af_c1, af_lg)
    bio_probs = classify_di_lg(bio_c1, bio_lg)
    g300_probs = classify_di_lg(g300_c1, g300_lg)
    g310_probs = classify_di_lg(g310_c1, g310_lg)

    # 1. Save quantitative state populations CSV
    rows = []
    for name, n_str, probs in [
        ("MD MSM", "3200000", md_probs),
        ("AF2 Subsampling", str(len(af_c1)), af_probs),
        ("BioEmu-2", str(len(bio_c1)), bio_probs),
        ("Gibbs 300 K", str(len(g300_c1)), g300_probs),
        ("Gibbs 310 K", str(len(g310_c1)), g310_probs),
    ]:
        row = {"ensemble": name, "n_samples": int(n_str)}
        for k in STATE_KEYS:
            row[f"{k}_pct"] = round(probs[k] * 100.0, 2)
        row["DI_N_pct"] = round((probs["DI_N_LG_L"] + probs["DI_N_LG_U"]) * 100.0, 2)
        row["DI_F1_pct"] = round((probs["DI_F1_LG_L"] + probs["DI_F1_LG_U"]) * 100.0, 2)
        row["DI_F2_pct"] = round((probs["DI_F2_LG_L"] + probs["DI_F2_LG_U"]) * 100.0, 2)
        row["LG_L_pct"] = round((probs["DI_N_LG_L"] + probs["DI_F1_LG_L"] + probs["DI_F2_LG_L"]) * 100.0, 2)
        row["LG_U_pct"] = round((probs["DI_N_LG_U"] + probs["DI_F1_LG_U"] + probs["DI_F2_LG_U"]) * 100.0, 2)
        rows.append(row)
    pd.DataFrame(rows).to_csv(res_dir / "ripk2_state_populations.csv", index=False)

    # 2. Save per-structure CVs CSV for all generative & AF2 ensembles
    cv_frames = []
    for ens_name, c1, c2, lg in [
        ("AF2_subsampling", af_c1, af_c2, af_lg),
        ("BioEmu2", bio_c1, bio_c2, bio_lg),
        ("Gibbs_300K", g300_c1, g300_c2, g300_lg),
        ("Gibbs_310K", g310_c1, g310_c2, g310_lg),
    ]:
        cv_frames.append(pd.DataFrame({
            "ensemble": ens_name,
            "model_index": np.arange(len(c1)),
            "phe165_chi1_rad": np.round(c1, 6),
            "phe165_chi2_rad": np.round(c2, 6),
            "lys47_glu66_nz_cd_nm": np.round(lg, 6),
        }))
    pd.concat(cv_frames, ignore_index=True).to_csv(res_dir / "ripk2_ensemble_cvs.csv", index=False)

    # 3. FES Figures: Phe165 chi1 vs chi2
    plot_fes_overlay(
        xc_chi, yc_chi, f_chi,
        series=[
            (bio_c1, bio_c2, SCATTER_STYLES["bioemu2"]),
            (g300_c1, g300_c2, SCATTER_STYLES["gibbs300"]),
            (g310_c1, g310_c2, SCATTER_STYLES["gibbs310"]),
            (af_c1, af_c2, SCATTER_STYLES["af2"]),
            (holo_c1, holo_c2, SCATTER_STYLES["holo"]),
        ],
        xlabel=r"Phe165 $\chi_1$ (radian)",
        ylabel=r"Phe165 $\chi_2$ (radian)",
        xlim=(-np.pi, np.pi),
        ylim=(-np.pi, np.pi),
        out_path=fig_dir / "fes_phe165_chi1_chi2_combined.png",
        equal_aspect=True,
        vlines=(0.0,),
        fes_alpha=0.45,
        legend_above=True,
    )

    def _di_note(c1: np.ndarray) -> str:
        di_n = np.mean((c1 < 0) & (c1 > -2)) * 100
        di_f1 = np.mean((c1 > 0) & (c1 < 2)) * 100
        di_f2 = np.mean((c1 < -2) | (c1 > 2)) * 100
        return f"$\\mathrm{{DI}}_N$: {di_n:.1f}%\n$\\mathrm{{DI}}_{{F1}}$: {di_f1:.1f}%\n$\\mathrm{{DI}}_{{F2}}$: {di_f2:.1f}%"

    plot_fes_panels(
        xc_chi, yc_chi, f_chi,
        panels=[
            {"title": "AF2 Subsampling & Holo PDB", "series": [(af_c1, af_c2, SCATTER_STYLES["af2"]), (holo_c1, holo_c2, SCATTER_STYLES["holo"])], "show_legend": True},
            {"title": "BioEmu-2 (n = 200)", "series": [(bio_c1, bio_c2, {**SCATTER_STYLES["bioemu2"], "s": 50, "alpha": 0.88})], "annotation": _di_note(bio_c1)},
            {"title": "Gibbs 300 K (n = 100)", "series": [(g300_c1, g300_c2, {**SCATTER_STYLES["gibbs300"], "s": 52, "alpha": 0.88})], "annotation": _di_note(g300_c1)},
            {"title": "Gibbs 310 K (n = 100)", "series": [(g310_c1, g310_c2, {**SCATTER_STYLES["gibbs310"], "s": 56, "alpha": 0.88})], "annotation": _di_note(g310_c1)},
        ],
        xlabel=r"Phe165 $\chi_1$ (radian)",
        ylabel=r"Phe165 $\chi_2$ (radian)",
        xlim=(-np.pi, np.pi),
        ylim=(-np.pi, np.pi),
        out_path=fig_dir / "fes_phe165_chi1_chi2_panels.png",
        equal_aspect=True,
        vlines=(0.0,),
        fes_alpha=0.50,
        figsize=(13.5, 11.5),
    )

    # 4. FES Figures: Phe165 chi1 vs Lys47-Glu66 (NZ-CD)
    plot_fes_overlay(
        xc_lg, yc_lg, f_lg,
        series=[
            (bio_c1, bio_lg, SCATTER_STYLES["bioemu2"]),
            (g300_c1, g300_lg, SCATTER_STYLES["gibbs300"]),
            (g310_c1, g310_lg, SCATTER_STYLES["gibbs310"]),
            (af_c1, af_lg, SCATTER_STYLES["af2"]),
        ],
        xlabel=r"Phe165 $\chi_1$ (radian)",
        ylabel="Distance Lys47--Glu66 (nm)",
        xlim=(-np.pi, np.pi),
        ylim=(0.2, 2.4),
        out_path=fig_dir / "fes_phe165_chi1_lys47_glu66_combined.png",
        equal_aspect=False,
        vlines=(0.0,),
        hlines=(SALT_BRIDGE_CUTOFF_NM,),
        fes_alpha=0.50,
        legend_above=False,
    )

    def _lg_note(lg: np.ndarray) -> str:
        formed = np.mean(lg < SALT_BRIDGE_CUTOFF_NM) * 100
        broken = np.mean(lg >= SALT_BRIDGE_CUTOFF_NM) * 100
        return f"Salt bridge (<0.45 nm): {formed:.1f}%\nBroken ($\\geq$0.45 nm): {broken:.1f}%"

    plot_fes_panels(
        xc_lg, yc_lg, f_lg,
        panels=[
            {"title": "AF2 Subsampling (n = 32)", "series": [(af_c1, af_lg, {**SCATTER_STYLES["af2"], "s": 62})], "annotation": _lg_note(af_lg)},
            {"title": "BioEmu-2 (n = 200)", "series": [(bio_c1, bio_lg, {**SCATTER_STYLES["bioemu2"], "s": 50, "alpha": 0.88})], "annotation": _lg_note(bio_lg)},
            {"title": "Gibbs 300 K (n = 100)", "series": [(g300_c1, g300_lg, {**SCATTER_STYLES["gibbs300"], "s": 52, "alpha": 0.88})], "annotation": _lg_note(g300_lg)},
            {"title": "Gibbs 310 K (n = 100)", "series": [(g310_c1, g310_lg, {**SCATTER_STYLES["gibbs310"], "s": 56, "alpha": 0.88})], "annotation": _lg_note(g310_lg)},
        ],
        xlabel=r"Phe165 $\chi_1$ (radian)",
        ylabel="Distance Lys47--Glu66 (nm)",
        xlim=(-np.pi, np.pi),
        ylim=(0.2, 2.4),
        out_path=fig_dir / "fes_phe165_chi1_lys47_glu66_panels.png",
        equal_aspect=False,
        vlines=(0.0,),
        hlines=(SALT_BRIDGE_CUTOFF_NM,),
        fes_alpha=0.55,
        figsize=(13.5, 11.0),
    )

    # 5. Independent DI x LG Pie Charts + Standalone Legend + Multi-Panel Pie Chart
    standalone_specs = [
        ("pie_di_lg_md_msm.png",     "MD MSM",                   md_probs),
        ("pie_di_lg_af2.png",        "AF2 Subsampling (n = 32)", af_probs),
        ("pie_di_lg_bioemu2.png",    "BioEmu-2 (n = 200)",       bio_probs),
        ("pie_di_lg_gibbs_300K.png", "Gibbs 300 K (n = 100)",    g300_probs),
        ("pie_di_lg_gibbs_310K.png", "Gibbs 310 K (n = 100)",    g310_probs),
    ]
    for fn, title, probs in standalone_specs:
        plot_standalone_pie(
            title, probs, STATE_KEYS, STATE_LABELS, STATE_COLORS, TEXT_COLORS, fig_dir / fn
        )

    plot_standalone_legend(
        STATE_KEYS,
        STATE_DESC_FULL,
        STATE_COLORS,
        title=r"DI × LG State Classification   [$\chi_1$: Phe165 $\chi_1$;  $d$: Lys47 (NZ)–Glu66 (CD) distance]",
        out_path=fig_dir / "pie_di_lg_legend.png",
    )

    plot_multipanel_pie(
        ensembles=[
            ("MD MSM",                    md_probs),
            ("AF2 Subsampling\n(n = 32)", af_probs),
            ("BioEmu-2\n(n = 200)",       bio_probs),
            ("Gibbs 300 K\n(n = 100)",    g300_probs),
            ("Gibbs 310 K\n(n = 100)",    g310_probs),
        ],
        state_keys=STATE_KEYS,
        state_labels=STATE_LABELS,
        state_desc_compact=STATE_DESC_COMPACT,
        state_colors=STATE_COLORS,
        text_colors=TEXT_COLORS,
        suptitle="RIPK2 Conformational State Populations (Phe165 DI × Lys47–Glu66 LG)",
        legend_title=r"DI × LG State Classification",
        legend_note=r"$\chi_1$: Phe165 $\chi_1$ (rad)   |   $d$: Lys47 (NZ)–Glu66 (CD) salt-bridge distance",
        out_path=fig_dir / "di_lg_macrostates_pie.png",
    )
    print(f"Exported results to {res_dir} and figures to {fig_dir}")


def main() -> None:
    default_data_dir = Path(__file__).resolve().parent / "data"
    parser = argparse.ArgumentParser(description="Run RIPK2 AI-augmented MD-MSM vs. Generative AI benchmark.")
    parser.add_argument("--data-dir", type=Path, default=default_data_dir, help="Path to RIPK2 data directory (defaults to systems/ripk2/data).")
    parser.add_argument("--cache", type=Path, default=None, help="Load precomputed FES/CV cache (.npz) instead of rebuilding MSM.")
    parser.add_argument("--save-cache", type=Path, default=None, help="Optional path to save computed .npz cache.")
    parser.add_argument("--featurize-only", action="store_true", help="Only extract and save BioEmu-2/Gibbs angle & distance pickles/CSVs.")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent, help="Output directory for figures/ and results/.")
    args = parser.parse_args()

    if args.featurize_only:
        print(f"Extracting generative ensemble features from {args.data_dir}...")
        featurize_generative_ensembles(args.data_dir, featurized_out_dir=args.data_dir / "featurized")
        return

    if args.cache is not None:
        print(f"Loading cached FES and CVs from {args.cache}...")
        bundle = dict(np.load(args.cache))
    else:
        bundle = compute_from_raw(args.data_dir, cache_out=args.save_cache)

    export_tables_and_figures(bundle, args.out_dir)


if __name__ == "__main__":
    main()
