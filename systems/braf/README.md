# BRAF Kinase (WT Apo & Oncogenic V600E) Conformational Benchmark

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sbhakat/ai-augmented-md-benchmark/blob/main/systems/braf/braf_fes_and_msm.ipynb)

Comparison of **AI-augmented MD-MSM** (`80` trajectories × `10,001` frames = `800,080` frames per variant; `k = 100`, `lag = 1000` frames / `10 ns`) against **AF2 subsampling (`n = 80`)**, **BioEmu-2 (`n = 200`)**, and **Gibbs (`300 K` & `310 K`, `n = 100` each)** for **BRAF WT (Apo)** and the oncogenic **BRAF V600E** mutant.

---

## System & Residue Numbering

All MD topologies (`prot-masses.pdb`), AF2 structures (`af2_combine.xtc`), and generative mmCIF ensembles (`281` residues; `2,241` heavy atoms in WT, `2,243` in V600E) share a **+442 offset** to canonical human BRAF numbering (`local resSeq = canonical - 442`, `0-based resid = canonical - 443`):

| Canonical BRAF | Local `resSeq` | MDTraj 0-based `resid` | Collective Variable Role |
| :--- | :--- | :---: | :--- |
| **Lys483** | `LYS 41` | `40` | $\beta 3$ catalytic lysine (`NZ` for salt bridge `LG`) |
| **Glu501** | `GLU 59` | `58` | $\alpha$C-helix glutamate (`CD` for salt bridge `LG`, cutoff `0.45 nm`) |
| **Asp594** | `ASP 152` | `151` | DFG-Asp (`CA` for activation-loop distance `AC`) |
| **Phe595** | `PHE 153` | `152` | DFG-Phe (`chi1`, `chi2`: `DI_N`, `DI_F1`, `DI_F2`) |
| **Val600 / Glu600** | `VAL/GLU 158` | `157` | Oncogenic mutation site (`VAL` in Apo WT, `GLU` in V600E) |
| **Ser602** | `SER 160` | `159` | Activation-loop residue (`CA` for `AC`, cutoff `1.65 nm`) |

### Macrostate Definitions
* **DFG-Phe595 (`DI`):** $\mathrm{DI}_N$: $-2 < \chi_1 < 0\text{ rad}$ (Active); $\mathrm{DI}_{F1}$: $0 \le \chi_1 < 2\text{ rad}$ (Flip-1); $\mathrm{DI}_{F2}$: $|\chi_1| \ge 2\text{ rad}$ (Flip-2).
* **Salt Bridge (`LG`):** $\mathrm{LG}_L$: `Lys483(NZ)–Glu501(CD)` $< 0.45\text{ nm}$ (formed); $\mathrm{LG}_U$: $\ge 0.45\text{ nm}$ (broken).
* **Activation Loop (`AC`):** $\mathrm{AC}_{\mathrm{in}}$: `Asp594(CA)–Ser602(CA)` $< 1.65\text{ nm}$; $\mathrm{AC}_{\mathrm{out}}$: $\ge 1.65\text{ nm}$.

---

## Reproducing the Analysis (Zero-Config After Clone)

All MD pickles (`features_phe.pkl`, `raw_features_phe.pkl`, `distance-lys.pkl`), AF2 trajectories (`af2_combine.xtc` + `af2_top.pdb`), all six generative `.cif` ensembles, and pre-featurized `.csv`/`.pkl` tables for both WT Apo and V600E are committed under [`data/`](data/).

* **Interactive Jupyter / Google Colab Notebook:** [`braf_fes_and_msm.ipynb`](braf_fes_and_msm.ipynb)
* **CLI Script (runs out of the box from repo root):**

```bash
python systems/braf/run_braf.py
```

---

## Quantitative Results: Oncogenic V600E Allosteric Shift

Machine-readable summary table: [`results/braf_wt_and_v600e_populations.csv`](results/braf_wt_and_v600e_populations.csv)

| Variant | Ensemble | $n$ | Active Phe595 ($\mathrm{DI}_N$) | Flip-1 ($\mathrm{DI}_{F1}$) | $\mathrm{DI}_N\,\mathrm{LG}_L$ (Active + SB) | $\mathrm{DI}_{F1}\,\mathrm{LG}_U$ (Inactive) | $\mathrm{DI}_N\,\mathrm{AC}_{\mathrm{out}}$ (Active A-Loop) | $\mathrm{DI}_{F1}\,\mathrm{AC}_{\mathrm{in}}$ (Autoinhib.) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **WT (Apo)** | **MD MSM** | 800,080 | **41.33%** | **58.63%** | **17.17%** | **57.20%** | **36.86%** | **45.93%** |
| **WT (Apo)** | **AF2 Subsampling** | 80 | **72.50%** | **27.50%** | **15.00%** | **27.50%** | **65.00%** | **23.75%** |
| **WT (Apo)** | **BioEmu-2** | 200 | **46.00%** | **53.00%** | **5.50%** | **52.00%** | **31.00%** | **20.50%** |
| **WT (Apo)** | **Gibbs 300 K** | 100 | **1.00%** | **99.00%** | 0.00% | **99.00%** | 0.00% | **99.00%** |
| **WT (Apo)** | **Gibbs 310 K** | 100 | 0.00% | **99.00%** | 0.00% | **99.00%** | 0.00% | **95.00%** |
| **V600E** | **MD MSM** | 800,080 | **83.77%** | **16.20%** | **62.56%** | **10.03%** | **80.78%** | **3.50%** |
| **V600E** | **AF2 Subsampling** | 80 | **97.50%** | **2.50%** | **48.75%** | **2.50%** | **97.50%** | 0.00% |
| **V600E** | **BioEmu-2** | 200 | **99.00%** | **1.00%** | **98.00%** | **1.00%** | **98.50%** | 0.00% |
| **V600E** | **Gibbs 300 K** | 100 | 0.00% | **100.00%** | 0.00% | **100.00%** | 0.00% | **46.00%** |
| **V600E** | **Gibbs 310 K** | 100 | 0.00% | **100.00%** | 0.00% | **100.00%** | 0.00% | **54.00%** |

> **Key findings:**
> 1. **MD-MSM** captures the dramatic allosteric activation triggered by the single-point **V600E** mutation: active $\mathrm{DI}_N$ doubles (`41.3%` $\to$ `83.8%`), fully active salt-bridge-formed $\mathrm{DI}_N\,\mathrm{LG}_L$ jumps **3.6×** (`17.2%` $\to$ `62.6%`), and active extended A-loop $\mathrm{DI}_N\,\mathrm{AC}_{\mathrm{out}}$ surges (`36.9%` $\to$ `80.8%`).
> 2. **BioEmu-2** genuinely detects the V600E mutation and captures the WT balance (`46.0%` $\mathrm{DI}_N$ / `53.0%` $\mathrm{DI}_{F1}$), shifting dramatically upon V600E mutation (`99.0%` $\mathrm{DI}_N$, `98.0%` $\mathrm{DI}_N\,\mathrm{LG}_L$, `98.5%` $\mathrm{DI}_N\,\mathrm{AC}_{\mathrm{out}}$), though it over-collapses onto the active basin compared to MD-MSM's residual heterogeneity (`16.2%` $\mathrm{DI}_{F1}$, `21.2%` $\mathrm{DI}_N\,\mathrm{LG}_U$).
> 3. **Gibbs (300 K & 310 K)** is completely insensitive to V600E on both DFG-Phe595 and the Lys483–Glu501 salt bridge, remaining **99–100% trapped** in inactive $\mathrm{DI}_{F1}\,\mathrm{LG}_U$ in both WT and V600E.

---

## Figures

### 1. WT vs. V600E Oncogenic Mutation Shift Summary

![WT vs V600E Mutation Shift](figures/braf_wt_vs_v600e_mutation_shift.png)

### 2. BRAF WT (Apo) — Free Energy Surfaces & Pie Charts

| Phe595 $\chi_1$ vs. $\chi_2$ (2×2) | Phe595 $\chi_1$ vs. Lys483–Glu501 (2×2) |
| :---: | :---: |
| ![Apo Phe595 Panels](figures/apo/braf_apo_phe595_fes_panels.png) | ![Apo LG Panels](figures/apo/braf_apo_phe_lg_fes_panels.png) |

| Phe595 $\chi_1$ vs. Asp594–Ser602 (2×2) | DI × LG Populations |
| :---: | :---: |
| ![Apo AC Panels](figures/apo/braf_apo_phe_ac_fes_panels.png) | ![Apo DI LG Pies](figures/apo/braf_apo_di_lg_pies_combined.png) |

![Apo DI AC Pies](figures/apo/braf_apo_di_ac_pies_combined.png)

### 3. BRAF V600E — Free Energy Surfaces & Pie Charts

| Phe595 $\chi_1$ vs. $\chi_2$ (2×2) | Phe595 $\chi_1$ vs. Lys483–Glu501 (2×2) |
| :---: | :---: |
| ![V600E Phe595 Panels](figures/v600e/braf_v600e_phe595_fes_panels.png) | ![V600E LG Panels](figures/v600e/braf_v600e_phe_lg_fes_panels.png) |

| Phe595 $\chi_1$ vs. Asp594–Ser602 (2×2) | DI × LG Populations |
| :---: | :---: |
| ![V600E AC Panels](figures/v600e/braf_v600e_phe_ac_fes_panels.png) | ![V600E DI LG Pies](figures/v600e/braf_v600e_di_lg_pies_combined.png) |

![V600E DI AC Pies](figures/v600e/braf_v600e_di_ac_pies_combined.png)

*(All combined overlays, standalone per-ensemble FES plots, independent pie charts, and explicit-threshold legends are stored in [`figures/apo/`](figures/apo/) and [`figures/v600e/`](figures/v600e/).)*
