# Human BAX: C-Terminal $\alpha 9$-Helix Dislodgement Benchmark

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sbhakat/ai-augmented-md-benchmark/blob/main/systems/bax/bax_fes_and_msm.ipynb)

Comparison of **AI-augmented MD-MSM** (`31` AF2-seeded 500 ns explicit-solvent MD trajectories = `155,000` frames, `15.5 µs` aggregate) against **AF2 MSA subsampling (`n = 32`)**, **BioEmu-2 (`n = 200`)**, **Gibbs 300 K (`n = 100`)**, and **Gibbs 310 K (`n = 100`)** for pro-apoptotic **Human BAX**, benchmarking sampling of C-terminal **$\alpha 9$-helix dislodgement** from the canonical hydrophobic BC groove.

---

## System, Residue Numbering & Collective Variables

All 32 AF2 MSA-subsampling PDBs (`MSA-subsampling/prot1..32.pdb`) and all three generative mmCIF ensembles share exact **1:1 full-length human BAX numbering (`192` residues, zero offset, `1,487` heavy atoms/model)**:

| Collective Variable | Residue Selection | Definition & State Boundaries |
| :--- | :--- | :--- |
| **$\mathrm{RMSD}_{\alpha 9}$ (nm)** | Residues `170–191` (`α9` backbone) | Backbone RMSD after full-backbone alignment to closed BC-groove reference `prot1.pdb` (verified $r = 0.984$ against initial frames of `rms-a9.xvg`). Free-energy barriers on the 1D MD-MSM profile partition three states:<br>• **Closed (groove-seated):** $< 0.48\text{ nm}$<br>• **Partially Displaced (rim-tilted):** $0.48\text{–}0.80\text{ nm}$<br>• **Dislodged (groove-released):** $\ge 0.80\text{ nm}$ |
| **$\alpha 5\text{–}\alpha 9$ Groove COM Distance (nm)** | `108–127` ($\alpha 5$ Cα) ↔ `170–191` ($\alpha 9$ Cα) | Separates intact rigid-body release from the hydrophobic BC groove ($> 2.0\text{ nm}$) vs. local intra-groove flexing ($1.1\text{–}1.6\text{ nm}$) |
| **$\alpha 9$ Helicity (%)** | Residues `170–191` (DSSP) | Fraction of $\alpha$-helical residues (`H`), distinguishing rigid-body $\alpha 9$ dislodgement from partial C-terminal unfolding/fraying |

---

## Methods (`msmneo` / MSMBuilder Neo Pipeline)

1. **MD Dataset (`data/rms-a9.xvg`):** `31` trajectories $\times$ `5,000` frames (`dt = 100 ps`, `500 ns`/traj, **`155,000` frames = `15.5 µs`**), seeded from AF2 MSA-subsampling structures (including dislodged seeds such as `traj 28`, which spans `0.507–3.150 nm` and dynamically bridges dislodged and partially displaced basins).
2. **1D Reversible MSM (`msmneo` / `deeptime`):**
   * K-means++ clustering (`k = 50`, `max_iter = 100`, `fixed_seed = 1`) on $\mathrm{RMSD}_{\alpha 9}$, followed by a reversible Maximum-Likelihood MSM at `lag = 50` frames (`5.0 ns`; `50/50` active states, smoothly converged across `0.5–10 ns`, [`results/bax_msm_lag_convergence.csv`](results/bax_msm_lag_convergence.csv)).
   * **MSM Weighting:** The 1D free energy profile $F(\mathrm{RMSD}_{\alpha 9}) = -\ln P$ ($k_B T$) and all MD-MSM state populations are weighted by the reversible MSM stationary trajectory weights (`msm_res.weights`).

### Reproducing the Analysis (Zero-Config After Clone)

All required data (`rms-a9.xvg`, `MSA-subsampling/prot1..32.pdb`, `bax-bioemu2-n200.cif`, `bax-gibbs-n100-t300.cif`, `bax-gibbs-t310-n100.cif`, and pre-featurized `.csv`/`.pkl` tables) are committed under [`data/`](data/).

* **Interactive Jupyter / Google Colab Notebook:** [`bax_fes_and_msm.ipynb`](bax_fes_and_msm.ipynb)
* **CLI Script (runs out of the box from repo root):**

```bash
python systems/bax/run_bax.py
```

---

## Quantitative Results

Machine-readable tables: [`results/bax_state_populations.csv`](results/bax_state_populations.csv) | [`results/bax_msm_lag_convergence.csv`](results/bax_msm_lag_convergence.csv)

| Ensemble | $n$ | Closed (`< 0.48 nm`) | Partially Displaced (`0.48–0.80 nm`) | Dislodged (`≥ 0.80 nm`) | $\mathrm{RMSD}_{\alpha 9}$ Range (nm) | $\alpha 5\text{–}\alpha 9$ COM (nm) | $\alpha 9$ Helicity Mean (Min) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MD MSM** | 155,000 (MSM-weighted) | **33.61%** | **63.18%** | **3.20%** | `0.131 – 3.150` | — | — |
| **Unweighted MD** | 155,000 (raw) | **38.41%** | **56.97%** | **4.62%** | `0.131 – 3.150` | — | — |
| **AF2 subsampling** | 32 | **84.38%** | **3.12%** | **12.50%** | `0.000 – 2.793` | `1.294 – 2.780` | **99.0%** (`95.5%`) |
| **BioEmu-2** | 200 | **95.50%** | **4.50%** | **0.00%** | `0.147 – 0.583` | `1.091 – 1.537` | **74.8%** (`36.4%`) |
| **Gibbs 300 K** | 100 | **100.00%** | **0.00%** | **0.00%** | `0.088 – 0.443` | `1.247 – 1.562` | **95.6%** (`63.6%`) |
| **Gibbs 310 K** | 100 | **100.00%** | **0.00%** | **0.00%** | `0.089 – 0.377` | `1.225 – 1.493` | **94.6%** (`77.3%`) |

> **Key observations:**
> 1. **Zero $\alpha 9$-helix dislodgement in both BioEmu-2 and Gibbs:** Neither **BioEmu-2 (`0.00%`, max `0.583 nm`)** nor **Gibbs 300 K / 310 K (`0.00%`, max `0.443 / 0.377 nm`)** ever dislodges the C-terminal $\alpha 9$ transmembrane helix out of the hydrophobic BC groove—in stark contrast to **AF2 MSA subsampling (`12.50%` = 4/32 dislodged up to `2.793 nm`, $\alpha 5\text{–}\alpha 9$ COM up to `2.78 nm`)** and **MD-MSM (`3.20%` Dislodged up to `3.150 nm`, `63.18%` Partially Displaced)**.
> 2. **Partial helix fraying instead of rigid-body release in BioEmu-2:** The `4.50%` of BioEmu-2 structures crossing `0.48 nm` do **not** exit the BC groove ($\alpha 5\text{–}\alpha 9$ COM remains trapped at `1.09–1.54 nm`); instead, BioEmu-2 partially unfolds/frays $\alpha 9$ in place (mean helicity drops to `74.8%`, min `36.4%`), whereas AF2 releases an intact helix (`99.0%` mean helicity, min `95.5%`).
> 3. **Complete groove anchoring in Gibbs across temperature:** Increasing Gibbs temperature from `300 K` to `310 K` produces zero release (`100.0%` Closed at both temperatures), underscoring that reference-fold displacement flows cannot surmount large helix-dislodgement free-energy barriers.

---

## Figures

### 1. 1D MSM-Reweighted Free Energy Profile $F(\mathrm{RMSD}_{\alpha 9})$ & Ensemble Projections

| Combined Projection | 2×2 Ensemble Comparison |
| :---: | :---: |
| ![BAX 1D FES Combined](figures/bax_a9_fes_1d_combined.png) | ![BAX 1D FES Panels](figures/bax_a9_fes_1d_panels.png) |

| AF2 subsampling (n = 32) | BioEmu-2 (n = 200) | Gibbs 300 K (n = 100) | Gibbs 310 K (n = 100) |
| :---: | :---: | :---: | :---: |
| ![AF2 BAX FES](figures/bax_a9_fes_af2.png) | ![BioEmu-2 BAX FES](figures/bax_a9_fes_bioemu2.png) | ![Gibbs 300K BAX FES](figures/bax_a9_fes_gibbs300.png) | ![Gibbs 310K BAX FES](figures/bax_a9_fes_gibbs310.png) |

### 2. Groove Exit vs. Partial Helix Fraying ($\alpha 5\text{–}\alpha 9$ COM & DSSP Helicity)

![BAX Structural Coupling](figures/bax_a9_structural_comparison.png)

### 3. 3-State $\alpha 9$ Dislodgement Populations (Combined & Independent Pie Charts)

![BAX Pie Summary](figures/pie_bax_summary.png)

![BAX Pie Legend](figures/pie_bax_legend.png)

| MD MSM | AF2 subsampling | BioEmu-2 | Gibbs 300 K | Gibbs 310 K | Unweighted MD (SI) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| ![MD MSM](figures/pie_bax_md_msm.png) | ![AF2](figures/pie_bax_af2.png) | ![BioEmu-2](figures/pie_bax_bioemu2.png) | ![Gibbs 300K](figures/pie_bax_gibbs300.png) | ![Gibbs 310K](figures/pie_bax_gibbs310.png) | ![Unweighted MD](figures/pie_bax_md_unweighted.png) |

### 4. 1D MSM Lag-Time Convergence (`k = 50`, `0.5–10 ns`)

![BAX Lag Convergence](figures/bax_lag_convergence.png)
