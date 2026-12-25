# ABL Kinase Conformational Landscape Benchmark

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sbhakat/ai-augmented-md-benchmark/blob/main/systems/abl/abl_dfg_fes_and_msm.ipynb)

Comparison of **AI-augmented MD-MSM** (`msmdfg`, 4-state PCCA+) against experimental **NMR ensembles** (`6XR6`, `6XR7`, `6XRG`), **Imatinib-bound ABL** (`2HYY`), **AF2 subsampling**, **BioEmu-2**, and **Gibbs (300 K, 310 K)** for the **ABL1 kinase domain**.

---

## System & Residue Numbering

All MD topologies (`prot-masses.pdb`) and generative mmCIF ensembles (`277` residues, `2,249` heavy atoms/model) use a **+242 offset** to canonical ABL1b numbering (`local resSeq = canonical - 242`, `0-based resid = canonical - 243`):

| Canonical ABL1b | Local `resSeq` | MDTraj 0-based `resid` | Collective Variable Role |
| :--- | :--- | :---: | :--- |
| **Lys290** | `LYS 48` | `47` | $\beta 3$ catalytic lysine (`CA` for $D_2$, `NZ` for salt bridge) |
| **Glu305** | `GLU 63` | `62` | $\alpha$C-helix glutamate (`CA` for $D_1$, `CD/OE1/OE2` for salt bridge) |
| **Asp400** | `ASP 158` | `157` | DFG-Asp |
| **Phe401** | `PHE 159` | `158` | DFG-Phe (`CZ` for $D_1/D_2$, side-chain $\chi_1/\chi_2$) |
| **Tyr412** | `TYR 170` | `169` | Activation-loop tyrosine (`CA`) |

* **$D_1$ (X-axis):** `Phe401-CZ` — `Glu305-CA` (nm)
* **$D_2$ (Y-axis):** `Lys290-CA` — `Phe401-CZ` (nm)

---

## Methods (`msmneo` / MSMBuilder Neo Pipeline)

1. **Distance MSM (`msmdfg`) & Core-Set PCCA+ ($\chi \ge 0.80$):**
   * 80 MD trajectories × ~10,001 frames = **800,080 frames** featurized by $(D_1, D_2)$ in `data/distance-dfg.pkl`.
   * K-means++ clustering (`k = 100`, `max_iter = 75`, `fixed_seed = 1`) and reversible Maximum-Likelihood MSM at `lag = 1000` (100/100 active states).
   * **Core-Set PCCA+ ($\max_k \chi_k \ge 0.80$):** Microstates are assigned to one of the four metastable cores only when their PCCA+ membership probability reaches $\ge 0.80$; mixed saddle/barrier microstates ($\max_k \chi_k < 0.80$) are classified as **`Transition`**, eliminating crisp `argmax` Voronoi boundary artifacts:
     * **$\text{DFG}_{\text{In}}$:** centroid $(D_1 = 0.84,\; D_2 = 1.32\text{ nm})$ — 100% of NMR `6XR6`
     * **$\text{DFG}_{\text{Out}}$:** centroid $(D_1 = 1.33,\; D_2 = 1.05\text{ nm})$ — 100% of Imatinib `2HYY` & 70% of NMR `6XRG`
     * **$\text{DFG}_{\text{Neo1}}$:** centroid $(D_1 = 0.95,\; D_2 = 0.53\text{ nm})$ — lower intermediate basin
     * **$\text{DFG}_{\text{Neo2}}$:** centroid $(D_1 = 1.83,\; D_2 = 0.99\text{ nm})$ — extended right-wing DFG-out basin
     * **Transition:** barrier / saddle ridge ($\max_k \chi_k < 0.80$) — includes 65% of NMR `6XR7` ($I_1$ intermediate)
2. **Free Energy Surface:** Properly reweighted by `msmdfg` stationary trajectory weights (`100 × 100` bins, $F = -\ln P$ in $k_B T$ units).

### Reproducing the Analysis (Zero-Config After Clone)

All required MD pickles (`distance-dfg.pkl`, `features_phe.pkl`, `raw_features_phe.pkl`, `distance-lys.pkl`), reference topology (`prot-masses.pdb`), NMR/Imatinib/AF2 reference pickles (`data/references/`), generative mmCIF ensembles (`data/ensembles/`), and pre-featurized BioEmu-2/Gibbs angles & distances (`data/featurized/`) are committed under [`data/`](data/).

* **Interactive Jupyter / Google Colab Notebook:** [`abl_dfg_fes_and_msm.ipynb`](abl_dfg_fes_and_msm.ipynb)
* **CLI Script (runs out of the box from repo root):**

```bash
python systems/abl/run_abl.py
```

---

## Quantitative Results

Machine-readable outputs:
* [`results/abl_dfg_state_populations.csv`](results/abl_dfg_state_populations.csv)
* [`results/abl_per_dfg_state_saltbridge.csv`](results/abl_per_dfg_state_saltbridge.csv)
* [`results/abl_ensemble_cvs.csv`](results/abl_ensemble_cvs.csv)

| Ensemble | $n$ | $\text{DFG}_{\text{In}}$ | $\text{DFG}_{\text{Out}}$ | $\text{DFG}_{\text{Neo1}}$ | $\text{DFG}_{\text{Neo2}}$ | Transition ($\max\chi < 0.80$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MD MSM** | 800,080 frames (`msmdfg`-weighted) | **57.08%** | **24.20%** | **2.63%** | **5.71%** | **10.37%** |
| **AF2 Subsampling** | 80 | **50.00%** | **0.00%** | **1.25%** | 0.00% | **48.75%** |
| **BioEmu-2** | 200 | **93.00%** | **2.00%** | 0.00% | 0.00% | **5.00%** |
| **Gibbs 300 K** | 100 | **92.00%** | **0.00%** | 0.00% | 0.00% | **8.00%** |
| **Gibbs 310 K** | 100 | **94.00%** | **0.00%** | 0.00% | 0.00% | **6.00%** |

> **Key observation:** Using Core-Set PCCA+ ($\chi \ge 0.80$) eliminates crisp-boundary artifacts: **Gibbs 300 K**, **Gibbs 310 K**, and **AF2 subsampling** all show **0.0% $\text{DFG}_{\text{Out}}$**, while **BioEmu-2** reaches only **2.0%** (4 models on the upper rim at $D_1 = 1.15\text{–}1.31\text{ nm}$, still short of the deep NMR `6XRG` / Imatinib `2HYY` core). None of the generative models sample $\text{DFG}_{\text{Neo1}}$ or $\text{DFG}_{\text{Neo2}}$.

---

## Figures

### 1. `msmdfg`-Reweighted DFG Free Energy Surface Projections

| Combined Overlay | 2×2 Ensemble Comparison |
| :---: | :---: |
| ![ABL DFG FES combined](figures/fes_abl_dfg_combined.png) | ![ABL DFG FES panels](figures/fes_abl_dfg_panels.png) |

### 2. Separate Standalone FES Projections & 4-State PCCA+ Partition Map

| Experimental & AF2 (n = 80) | BioEmu-2 (n = 200) |
| :---: | :---: |
| ![Experimental & AF2](figures/fes_abl_dfg_exp_af2.png) | ![BioEmu-2](figures/fes_abl_dfg_bioemu2.png) |

| Gibbs 300 K (n = 100) | Gibbs 310 K (n = 100) |
| :---: | :---: |
| ![Gibbs 300 K](figures/fes_abl_dfg_gibbs_300K.png) | ![Gibbs 310 K](figures/fes_abl_dfg_gibbs_310K.png) |

| Core-Set PCCA+ Partition (NMR & Imatinib) | Core-Set PCCA+ Partition (BioEmu-2 & Gibbs) |
| :---: | :---: |
| ![4-State PCCA+ Partition Map](figures/pcca_abl_dfg_state_map.png) | ![BioEmu-2 & Gibbs on Core-Set PCCA+](figures/pcca_abl_dfg_state_map_generative.png) |

### 3. Relative DFG State Populations (Combined & Independent Pie Charts)

![Combined DFG Pie Chart](figures/dfg_states_pie_combined.png)

![DFG State Legend](figures/pie_dfg_legend.png)

| MD MSM | AF2 Subsampling (n = 80) | BioEmu-2 (n = 200) |
| :---: | :---: | :---: |
| ![MD MSM](figures/pie_dfg_md_msm.png) | ![AF2](figures/pie_dfg_af2.png) | ![BioEmu-2](figures/pie_dfg_bioemu2.png) |

| Gibbs 300 K (n = 100) | Gibbs 310 K (n = 100) |
| :---: | :---: |
| ![Gibbs 300 K](figures/pie_dfg_gibbs_300K.png) | ![Gibbs 310 K](figures/pie_dfg_gibbs_310K.png) |

### 4. Per-DFG-State Phe401 $\chi_1$ vs. Lys290–Glu305 Salt-Bridge FES Projections

| Core DFG State | MD MSM ($\text{LG}_L / \text{LG}_U$) | AF2 ($n$, $\text{LG}_L / \text{LG}_U$) | BioEmu-2 ($n$, $\text{LG}_L / \text{LG}_U$) | Gibbs 300 K ($n$, $\text{LG}_L / \text{LG}_U$) | Gibbs 310 K ($n$, $\text{LG}_L / \text{LG}_U$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **$\text{DFG}_{\text{In}}$** | **97.0% / 3.0%** | 40 (`98% / 2%`) | 186 (`95% / 5%`) | 92 (`66% / 34%`) | 94 (`57% / 43%`) |
| **$\text{DFG}_{\text{Out}}$** | **76.2% / 23.8%** | 0 (`—`) | 4 (`0% / 100%`) | 0 (`—`) | 0 (`—`) |
| **$\text{DFG}_{\text{Neo1}}$** | **89.2% / 10.8%** | 1 (`100% / 0%`) | 0 (`—`) | 0 (`—`) | 0 (`—`) |
| **$\text{DFG}_{\text{Neo2}}$** | **3.7% / 96.3%** | 0 (`—`) | 0 (`—`) | 0 (`—`) | 0 (`—`) |

![Per-DFG-State Phe401 chi1 vs Lys290-Glu305 FES Grid](figures/fes_abl_per_dfg_state_phe_chi1_lys_glu.png)

| $\text{DFG}_{\text{In}}$ | $\text{DFG}_{\text{Out}}$ |
| :---: | :---: |
| ![DFG_In](figures/fes_abl_dfg_in_phe_chi1_lys_glu.png) | ![DFG_Out](figures/fes_abl_dfg_out_phe_chi1_lys_glu.png) |

| $\text{DFG}_{\text{Neo1}}$ | $\text{DFG}_{\text{Neo2}}$ |
| :---: | :---: |
| ![DFG_Neo1](figures/fes_abl_dfg_neo1_phe_chi1_lys_glu.png) | ![DFG_Neo2](figures/fes_abl_dfg_neo2_phe_chi1_lys_glu.png) |
