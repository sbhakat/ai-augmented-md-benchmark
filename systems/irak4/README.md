# Human IRAK4 Kinase: DFG-Phe330 Flipping & Catalytic Salt-Bridge Coupling

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sbhakat/ai-augmented-md-benchmark/blob/main/systems/irak4/irak4_fes_and_msm.ipynb)

Comparison of **AI-augmented MD-MSM** (`80` trajectories = `800,080` frames) against **AF2 subsampling (`n = 80`)**, **BioEmu-2 (`n = 200`)**, **Gibbs 300 K (`n = 100`)**, and **Gibbs 310 K (`n = 100`)** for **Human IRAK4 Kinase**, evaluating DFG-`Phe330` rotameric flipping ($\chi_1, \chi_2$) and its coupling to the conserved catalytic `Lys213–Glu233` salt bridge.

---

## System, Residue Offset & Collective Variables

All IRAK4 topologies (`prot-masses.pdb`) and generative mmCIF ensembles (`296` residues, N-terminal sequence `RFHSFSFYELKNVTNNFDERPISVGGNKMGEGGFGVVYKG...`, `2,326` heavy atoms/model) share a uniform **+163 residue numbering offset** relative to canonical human IRAK4 numbering (`canonical = local_1based + 163`; `0-based MDTraj resid = canonical - 164`):

| Collective Variable | Canonical Residue(s) | Local Topology / mmCIF Residue(s) | Atom Definition | State Boundary |
| :--- | :--- | :--- | :--- | :--- |
| **DFG-Phe $\chi_1, \chi_2$** | `Phe330` | `PHE 167` (`resid 166`) | `N–Cα–Cβ–Cγ` / `Cα–Cβ–Cγ–Cδ1` | $\mathrm{DI}_N$: $-2<\chi_1<0$; $\mathrm{DI}_{F1}$: $0\le\chi_1<2$; $\mathrm{DI}_{F2}$: $|\chi_1|\ge 2$ rad |
| **Catalytic Salt Bridge** | `Lys213 – Glu233` | `LYS 50 – GLU 70` (`resid 49 – 69`) | `Lys213 NZ – Glu233 CD` | $\mathrm{LG}_L$ (Formed): $d < 0.45\text{ nm}$; $\mathrm{LG}_U$ (Broken): $d \ge 0.45\text{ nm}$ |

---

## Methods (`msmneo` / MSMBuilder Neo Pipeline)

1. **MD Dataset (`80` trajectories, `800,080` frames at `dt = 10 ps` = `8.0 µs`):**
   * Uses `data/features_phe.pkl` (`sin/cos` of `Phe330` $\chi_1, \chi_2$), `data/raw_features_phe.pkl` (raw `Phe330` $\chi_1, \chi_2$ in radians), and `data/distance-lys.pkl` (`Lys213 NZ – Glu233 CD`, column 0).
   * *(Note: `run_irak4.py` automatically merges optional `PCCA1/`, `PCCA2/`, and `PCCA4/` adaptive Round-2 pickles if placed in `data/`.)*
2. **Reversible MSM (`msmneo` / `deeptime`):**
   * K-means++ clustering (`k = 100`, `max_iter = 75`, `fixed_seed = 1`) on `sin/cos(Phe330 chi1, chi2)`, followed by a reversible Maximum-Likelihood MSM at `lag = 1000` frames (`10.0 ns`; `100/100` active states, matching the plateau of the implied timescales in `msm-pheflipping.ipynb`).
   * **MSM Weighting:** All MD-MSM free energy surfaces (`100 × 100` bins, $F = -\ln P$ in $k_B T$) and macrostate pie charts are weighted by the reversible MSM stationary trajectory weights (`msm_res.weights`). Full lag-time diagnostics (`0.1–10 ns`) are exported in [`results/irak4_msm_lag_convergence.csv`](results/irak4_msm_lag_convergence.csv).

### Reproducing the Analysis (Zero-Config After Clone)

All MD pickles, AF2 subsampling pickles, `prot-masses.pdb`, generative mmCIF ensembles (`irak4-bioemu2-n200.cif`, `irak4-gibbs-n100-t300.cif`, `irak4-gibbs-n100-t310.cif`), and pre-featurized `.csv`/`.pkl` tables are committed under [`data/`](data/).

* **Interactive Jupyter / Google Colab Notebook:** [`irak4_fes_and_msm.ipynb`](irak4_fes_and_msm.ipynb)
* **CLI Script (runs out of the box from repo root):**

```bash
python systems/irak4/run_irak4.py
```

---

## Quantitative Results

Machine-readable tables: [`results/irak4_state_populations.csv`](results/irak4_state_populations.csv) | [`results/irak4_msm_lag_convergence.csv`](results/irak4_msm_lag_convergence.csv)

| Ensemble | $n$ | $\mathrm{DI}_N\mathrm{LG}_L$ | $\mathrm{DI}_N\mathrm{LG}_U$ | $\mathrm{DI}_{F1}\mathrm{LG}_L$ | $\mathrm{DI}_{F1}\mathrm{LG}_U$ | $\mathrm{DI}_{F2}\mathrm{LG}_L$ | $\mathrm{DI}_{F2}\mathrm{LG}_U$ | Total $\mathrm{DI}_N$ | Total $\mathrm{DI}_{F1}$ | Total $\mathrm{LG}_L$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MD MSM** | 800,080 (MSM-weighted) | **74.72%** | **6.70%** | **7.85%** | **10.21%** | **0.49%** | **0.03%** | **81.42%** | **18.06%** | **83.07%** |
| **Unweighted MD** | 800,080 (raw) | **85.64%** | **6.79%** | **5.67%** | **1.57%** | **0.31%** | **0.02%** | **92.44%** | **7.24%** | **91.62%** |
| **AF2 subsampling** | 80 | **91.25%** | **8.75%** | 0.00% | 0.00% | 0.00% | 0.00% | **100.00%** | **0.00%** | **91.25%** |
| **BioEmu-2** | 200 | **84.50%** | **15.00%** | 0.00% | 0.00% | 0.00% | 0.50% | **99.50%** | **0.00%** | **84.50%** |
| **Gibbs 300 K** | 100 | **21.00%** | **79.00%** | 0.00% | 0.00% | 0.00% | 0.00% | **100.00%** | **0.00%** | **21.00%** |
| **Gibbs 310 K** | 100 | **23.00%** | **77.00%** | 0.00% | 0.00% | 0.00% | 0.00% | **100.00%** | **0.00%** | **23.00%** |

> **Key observations:**
> 1. **Complete `DI_F1` DFG-Phe330 flipping blindness across all static/generative ensembles:** While **MD-MSM** resolves a substantial `18.06%` `DI_F1` equilibrium population (`7.85%` $\mathrm{DI}_{F1}\mathrm{LG}_L$ + `10.21%` $\mathrm{DI}_{F1}\mathrm{LG}_U$) alongside `0.52%` `DI_F2`, **AF2 subsampling (`0.00%`)**, **BioEmu-2 (`0.00%`; only 1 `DI_F2` frame = `0.50%`)**, **Gibbs 300 K (`0.00%`)**, and **Gibbs 310 K (`0.00%`)** never cross $\chi_1 = 0$ into the `DI_F1` basin.
> 2. **Systematic catalytic salt-bridge rupture in Gibbs:** Inside the active `DI_N` basin, **MD-MSM** strongly favors the formed `Lys213–Glu233` salt bridge (`74.72%` $\mathrm{DI}_N\mathrm{LG}_L$ vs. `6.70%` $\mathrm{DI}_N\mathrm{LG}_U$, i.e. `91.8%` latched), closely tracked by **AF2** (`91.25%`) and **BioEmu-2** (`84.50%`). By contrast, **Gibbs 300 K** and **Gibbs 310 K** severely invert the salt-bridge equilibrium—breaking `Lys213–Glu233` in **`79.0%`** and **`77.0%`** of structures despite remaining `100%` locked in `DI_N`—reproducing the exact electrostatic decoupling observed in RIPK2 and ABL1.

---

## Figures

### 1. DFG-Phe330 Flipping Free Energy Surface (`Phe330` $\chi_1$ vs. $\chi_2$)

| Combined Overlay | 2×2 Ensemble Comparison |
| :---: | :---: |
| ![IRAK4 Phe330 Combined](figures/irak4_phe330_fes_combined.png) | ![IRAK4 Phe330 Panels](figures/irak4_phe330_fes_panels.png) |

| AF2 subsampling (n = 80) | BioEmu-2 (n = 200) | Gibbs 300 K (n = 100) | Gibbs 310 K (n = 100) |
| :---: | :---: | :---: | :---: |
| ![AF2 Phe330](figures/irak4_phe330_fes_af2.png) | ![BioEmu-2 Phe330](figures/irak4_phe330_fes_bioemu2.png) | ![Gibbs 300K Phe330](figures/irak4_phe330_fes_gibbs300.png) | ![Gibbs 310K Phe330](figures/irak4_phe330_fes_gibbs310.png) |

### 2. Catalytic Salt-Bridge Coupling (`Phe330` $\chi_1$ vs. `Lys213–Glu233`)

| Combined Overlay | 2×2 Ensemble Comparison |
| :---: | :---: |
| ![IRAK4 Salt Bridge Combined](figures/irak4_saltbridge_fes_combined.png) | ![IRAK4 Salt Bridge Panels](figures/irak4_saltbridge_fes_panels.png) |

| AF2 subsampling (n = 80) | BioEmu-2 (n = 200) | Gibbs 300 K (n = 100) | Gibbs 310 K (n = 100) |
| :---: | :---: | :---: | :---: |
| ![AF2 Salt Bridge](figures/irak4_saltbridge_fes_af2.png) | ![BioEmu-2 Salt Bridge](figures/irak4_saltbridge_fes_bioemu2.png) | ![Gibbs 300K Salt Bridge](figures/irak4_saltbridge_fes_gibbs300.png) | ![Gibbs 310K Salt Bridge](figures/irak4_saltbridge_fes_gibbs310.png) |

### 3. Coupled `DI × LG` (6-State) & `DI` (3-State) Population Pie Charts

![IRAK4 DIxLG Pie Summary](figures/pie_di_lg_summary.png)

![IRAK4 DIxLG Legend](figures/pie_di_lg_legend.png)

| MD MSM | AF2 subsampling | BioEmu-2 | Gibbs 300 K | Gibbs 310 K | Unweighted MD (SI) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| ![MD MSM](figures/pie_di_lg_md_msm.png) | ![AF2](figures/pie_di_lg_af2.png) | ![BioEmu-2](figures/pie_di_lg_bioemu2.png) | ![Gibbs 300K](figures/pie_di_lg_gibbs300.png) | ![Gibbs 310K](figures/pie_di_lg_gibbs310.png) | ![Unweighted MD](figures/pie_di_lg_md_unweighted.png) |

![IRAK4 DI Pie Summary](figures/pie_di_summary.png)
