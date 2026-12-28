# Human BAX: C-Terminal $\alpha 9$-Helix Dislodgement & Regulatory Latch Benchmark

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sbhakat/ai-augmented-md-benchmark/blob/main/systems/bax/bax_fes_and_msm.ipynb)

Comparison of **AI-augmented MD-MSM** (`32` AF2-seeded 500 ns explicit-solvent MD trajectories = `160,000` frames, `16.0 µs` aggregate) against **AF2 MSA subsampling (`n = 32`)**, **BioEmu-2 (`n = 200`)**, **Gibbs 300 K (`n = 100`)**, and **Gibbs 310 K (`n = 100`)** for pro-apoptotic **Human BAX**, mapping C-terminal **$\alpha 9$-helix dislodgement**, rupture of the regulatory **`Asp98–Ser184`** ($\alpha 4\text{–}\alpha 9$) latch, hydrophobic BC-groove exit, and $\alpha 9$ secondary-structure integrity.

---

## System, Residue Numbering & Collective Variables

All 32 explicit-solvent MD trajectories (`prot-masses.pdb`), 32 AF2 MSA-subsampling PDBs (`MSA-subsampling/prot1..32.pdb`), and all three generative mmCIF ensembles share exact **1:1 full-length human BAX numbering (`192` residues, zero offset)**:

| Collective Variable | Residue Selection | Physical Meaning & State Boundaries |
| :--- | :--- | :--- |
| **Core-Aligned $\alpha 9$ Cα RMSD (nm)** | $\alpha 9$ (`170–191` Cα) aligned on $\alpha 1\text{–}\alpha 8$ core (`16–165` Cα) | Isolates rigid-body $\alpha 9$ release relative to closed BC-groove `prot1.pdb`. Free-energy barriers on the 3D MD-MSM landscape partition three states:<br>• **Closed (groove-seated):** $< 0.55\text{ nm}$<br>• **Partially Displaced (unlatched):** $0.55\text{–}1.00\text{ nm}$<br>• **Dislodged (groove-released):** $\ge 1.00\text{ nm}$ |
| **`Asp98–Ser184` Cα Latch (nm)** | `Asp98 Cα` ($\alpha 4$) ↔ `Ser184 Cα` ($\alpha 9$) | Conserved regulatory latch governing BAX activation (phosphomimetic `S184E` dislodges $\alpha 9$; `S184V` locks it). **Latched:** $< 0.85\text{ nm}$; **Unlatched:** $\ge 0.85\text{ nm}$ |
| **$\alpha 5\text{–}\alpha 9$ Groove COM (nm)** | `108–127` ($\alpha 5$ Cα) ↔ `170–191` ($\alpha 9$ Cα) | Hydrophobic BC-groove radial separation |
| **$\alpha 9$ Helicity (%)** | Residues `170–191` (DSSP `H` fraction) | Distinguishes intact rigid-body $\alpha 9$ release from partial in-groove C-terminal fraying |

---

## Methods (`msmneo` / MSMBuilder Neo Pipeline)

1. **Full 32-Trajectory MD Dataset (`data/bax_md_32trajs_features.npz`, `3.5 MB`):**
   * Featurized directly from all `32` explicit-solvent GROMACS trajectories (`trajfit-prot1..32.xtc`, `5,000` frames each at `dt = 100 ps` = **`160,000` frames, `16.0 µs`**).
2. **3D Reversible MSM (`msmneo` / `deeptime`):**
   * K-means++ clustering (`k = 100`, `max_iter = 100`, `fixed_seed = 1`) on the 3D $\alpha 9$-activation coordinate vector $[\mathrm{RMSD}_{\alpha 9,\mathrm{core}},\; d_{\alpha 5\text{–}\alpha 9},\; d_{\mathrm{Asp98\text{–}Ser184}}]$, followed by a reversible Maximum-Likelihood MSM at `lag = 50` frames (`5.0 ns`; `80/100` connected reversible microstates covering `95.6%` of frames, converged within `0.3%` across `5–10 ns` and robust across `k = 40–100`, [`results/bax_msm_lag_convergence.csv`](results/bax_msm_lag_convergence.csv)).
   * **MSM Weighting:** All three 2D Free Energy Surfaces (`Core-Aligned α9 RMSD` vs. `α5–α9 Groove COM`, `Asp98–Ser184 Latch`, and `α9 Helicity`), the 1D FES, and all MD-MSM pie charts are rigorously weighted by the reversible MSM stationary trajectory weights (`msm_res.weights`).

### Reproducing the Analysis (Zero-Config After Clone)

All required data (`bax_md_32trajs_features.npz`, `rms-a9.xvg`, `MSA-subsampling/prot1..32.pdb`, `bax-bioemu2-n200.cif`, `bax-gibbs-n100-t300.cif`, `bax-gibbs-t310-n100.cif`, and pre-featurized `.csv`/`.pkl` tables) are committed under [`data/`](data/).

* **Interactive Jupyter / Google Colab Notebook:** [`bax_fes_and_msm.ipynb`](bax_fes_and_msm.ipynb)
* **CLI Script (runs out of the box from repo root):**

```bash
python systems/bax/run_bax.py
```

---

## Quantitative Results

Machine-readable tables: [`results/bax_state_populations.csv`](results/bax_state_populations.csv) | [`results/bax_msm_lag_convergence.csv`](results/bax_msm_lag_convergence.csv)

| Ensemble | $n$ | Closed (`< 0.55 nm`) | Partially Displaced (`0.55–1.00 nm`) | Dislodged (`≥ 1.00 nm`) | `Asp98–Ser184` Unlatched (`≥ 0.85 nm`) | Core `α9` RMSD (nm) | `Asp98–Ser184` (nm) | `α9` Helicity Mean (Min) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MD MSM** | 160,000 (MSM-weighted) | **39.73%** | **57.80%** | **2.47%** | **60.52%** | `0.105 – 4.403` | `0.435 – 5.444` | **85.4%** (`0.0%`) |
| **Unweighted MD** | 160,000 (raw) | **40.52%** | **51.68%** | **7.80%** | **60.50%** | `0.105 – 4.403` | `0.435 – 5.444` | **84.0%** (`0.0%`) |
| **AF2 subsampling** | 32 | **81.25%** | **6.25%** | **12.50%** | **40.62%** | `0.000 – 3.550` | `0.582 – 4.152` | **99.0%** (`95.5%`) |
| **BioEmu-2** | 200 | **99.00%** | **1.00%** | **0.00%** | **1.00%** | `0.137 – 0.573` | `0.462 – 1.081` | **74.8%** (`36.4%`) |
| **Gibbs 300 K** | 100 | **100.00%** | **0.00%** | **0.00%** | **1.00%** | `0.085 – 0.413` | `0.497 – 0.920` | **95.6%** (`63.6%`) |
| **Gibbs 310 K** | 100 | **100.00%** | **0.00%** | **0.00%** | **1.00%** | `0.087 – 0.424` | `0.511 – 0.871` | **94.6%** (`77.3%`) |

> **Key observations:**
> 1. **Complete failure of both BioEmu-2 and Gibbs to break the regulatory `Asp98–Ser184` latch or dislodge $\alpha 9$:** In the 3D MD-MSM equilibrium landscape, the global free-energy minimum is the **Unlatched / Partially Displaced** state (`57.80%` Partially Displaced, `60.52%` Unlatched at `Asp98–Ser184 ≈ 1.25 nm`), with a `2.47%` Dislodged basin extending beyond `1.00 nm`. By contrast, **BioEmu-2 (`99.0%` Closed / `99.0%` Latched, `0.00%` Dislodged)**, **Gibbs 300 K (`100.0%` Closed / `99.0%` Latched)**, and **Gibbs 310 K (`100.0%` Closed / `99.0%` Latched)** remain virtually locked in the closed, latched groove (`Asp98–Ser184 ≈ 0.55–0.70 nm`).
> 2. **AF2 MSA subsampling (`n = 32`) uniquely captures latch rupture and intact $\alpha 9$ dislodgement** (`40.62%` Unlatched, `12.50%` Dislodged up to `3.55 nm` core RMSD / `4.15 nm` `Asp98–Ser184`, with `99.0%` intact $\alpha 9$ helicity), explaining why AF2-seeded MD unlocked the full multi-basin activation landscape.
> 3. **In-groove C-terminal fraying in BioEmu-2:** The 2D Helicity FES reveals that while **MD-MSM** retains high $\alpha 9$ helicity (`85.4%` mean) across Closed, Partially Displaced, and Dislodged states, **BioEmu-2** stays trapped in the Closed groove (`< 0.55 nm`) while partially fraying $\alpha 9$ down to `36.4%` helicity (`74.8%` mean).

---

## Figures

### 1. Regulatory `Asp98–Ser184` Latch vs. Core-Aligned $\alpha 9$ RMSD (2D FES)

| Combined Overlay | 2×2 Ensemble Comparison |
| :---: | :---: |
| ![BAX Latch Combined](figures/bax_a9_latch_fes_combined.png) | ![BAX Latch Panels](figures/bax_a9_latch_fes_panels.png) |

| AF2 subsampling (n = 32) | BioEmu-2 (n = 200) | Gibbs 300 K (n = 100) | Gibbs 310 K (n = 100) |
| :---: | :---: | :---: | :---: |
| ![AF2 Latch](figures/bax_a9_latch_fes_af2.png) | ![BioEmu-2 Latch](figures/bax_a9_latch_fes_bioemu2.png) | ![Gibbs 300K Latch](figures/bax_a9_latch_fes_gibbs300.png) | ![Gibbs 310K Latch](figures/bax_a9_latch_fes_gibbs310.png) |

### 2. Hydrophobic BC-Groove Exit: $\alpha 5\text{–}\alpha 9$ Groove COM vs. $\alpha 9$ RMSD (2D FES)

| Combined Overlay | 2×2 Ensemble Comparison |
| :---: | :---: |
| ![BAX Groove Combined](figures/bax_a9_groove_fes_combined.png) | ![BAX Groove Panels](figures/bax_a9_groove_fes_panels.png) |

### 3. Secondary-Structure Integrity: $\alpha 9$ Helicity vs. $\alpha 9$ RMSD (2D FES)

| Combined Overlay | 2×2 Ensemble Comparison |
| :---: | :---: |
| ![BAX Helicity Combined](figures/bax_a9_helicity_fes_combined.png) | ![BAX Helicity Panels](figures/bax_a9_helicity_fes_panels.png) |

### 4. 3-State $\alpha 9$ Dislodgement & 2-State `Asp98–Ser184` Latch Pie Charts

![BAX Dislodgement Pie Summary](figures/pie_bax_summary.png)

![BAX Dislodgement Legend](figures/pie_bax_legend.png)

| MD MSM | AF2 subsampling | BioEmu-2 | Gibbs 300 K | Gibbs 310 K | Unweighted MD (SI) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| ![MD MSM](figures/pie_bax_md_msm.png) | ![AF2](figures/pie_bax_af2.png) | ![BioEmu-2](figures/pie_bax_bioemu2.png) | ![Gibbs 300K](figures/pie_bax_gibbs300.png) | ![Gibbs 310K](figures/pie_bax_gibbs310.png) | ![Unweighted MD](figures/pie_bax_md_unweighted.png) |

![BAX Latch Pie Summary](figures/pie_bax_latch_summary.png)

![BAX Latch Legend](figures/pie_bax_latch_legend.png)

### 5. Full-Range 1D FES (`0–4.5 nm`) & 3D MSM Lag-Time Convergence (`0.5–10 ns`)

| Full-Range 1D FES | 3D MSM Lag Convergence |
| :---: | :---: |
| ![BAX 1D FES](figures/bax_a9_fes_1d_combined.png) | ![BAX Lag Convergence](figures/bax_lag_convergence.png) |
