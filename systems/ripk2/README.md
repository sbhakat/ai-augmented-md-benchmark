# RIPK2 Kinase Conformational Landscape Benchmark

Comparison of **AI-augmented MD-MSM** against **AF2 Subsampling**, **BioEmu-2**, and **Gibbs (300 K, 310 K)** ensembles for receptor-interacting serine/threonine-protein kinase 2 (**RIPK2**).

---

## System & Residue Numbering

All MD topologies (`protuse.pdb`) and generative mmCIF ensembles (`306` residues, `2,479` heavy atoms/model) use a **−4 residue offset** relative to canonical UniProt/PDB RIPK2 numbering:

| Canonical RIPK2 | Local 1-based (`auth_seq_id`) | MDTraj 0-based `resid` | Collective Variable Role |
| :--- | :--- | :---: | :--- |
| **Lys47** | `LYS 43` | `42` | $\beta 3$ catalytic lysine (`NZ` atom) |
| **Glu66** | `GLU 62` | `61` | $\alpha$C-helix glutamate (`CD` atom) |
| **Phe165** | `PHE 161` | `160` | DFG-Phe side-chain torsions ($\chi_1, \chi_2$) |

---

## Methods (`msmneo` Pipeline)

1. **MSM Construction (`deeptime`):**
   * 320 MD trajectories × 10,000 frames = **3,200,000 frames** featurized by Phe165 $\sin/\cos(\chi_1, \chi_2)$.
   * K-means++ clustering (`k = 100`, `max_iter = 75`, `fixed_seed = 1`).
   * Reversible Maximum-Likelihood MSM at `lag = 100` (1 ns), using 100/100 active states to obtain Boltzmann stationary frame weights `msm.compute_trajectory_weights(dtrajs)`.
2. **Free Energy Surfaces:**
   * Reweighted 2D histograms (`100 × 100` bins), $F(x, y) = -\ln P(x, y)$ in $k_B T$ units shifted so $\min F = 0$.
3. **DI × LG Macrostate Classification:**
   * **DI (Phe165 $\chi_1$):**
     * $\text{DI}_N$ (Active Phe): $-2 < \chi_1 < 0\text{ rad}$
     * $\text{DI}_{F1}$ (Flip-1 Phe): $0 < \chi_1 < 2\text{ rad}$
     * $\text{DI}_{F2}$ (Flip-2 Phe): $\chi_1 < -2$ or $\chi_1 > 2\text{ rad}$
   * **LG (Lys47 `NZ` – Glu66 `CD` distance $d$):**
     * $\text{LG}_L$ (Salt bridge formed): $d < 0.45\text{ nm}$
     * $\text{LG}_U$ (Salt bridge broken): $d \ge 0.45\text{ nm}$

### Reproducing the Analysis

All required MD feature pickles (`featuresaddfeatchi.pkl`, `featuresaddfeatchinosincos.pkl`, `distance-use.pkl`) and AF2/Holo COLVAR files are committed under [`data/`](data/).

* **Interactive Jupyter Notebook (`msmneo` kernel):** [`ripk2_fes_and_msm.ipynb`](ripk2_fes_and_msm.ipynb)
* **CLI Script:**

```bash
# Full run from raw MD feature pickles + mmCIF ensembles
python systems/ripk2/run_ripk2.py \
    --data-dir /path/to/RIPK2 \
    --save-cache /tmp/ripk2_fes_cache.npz

# Fast regeneration of figures and CSV tables from cache
python systems/ripk2/run_ripk2.py --cache /tmp/ripk2_fes_cache.npz
```

---

## Quantitative Results

Machine-readable outputs:
* [`results/ripk2_state_populations.csv`](results/ripk2_state_populations.csv)
* [`results/ripk2_ensemble_cvs.csv`](results/ripk2_ensemble_cvs.csv)

| Ensemble | $n$ | $\text{DI}_N\text{LG}_L$ | $\text{DI}_N\text{LG}_U$ | $\text{DI}_{F1}\text{LG}_L$ | $\text{DI}_{F1}\text{LG}_U$ | $\text{DI}_{F2}\text{LG}_L$ | $\text{DI}_{F2}\text{LG}_U$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MD MSM** | 3.2M frames (MSM-weighted) | 67.10% | 20.71% | 0.76% | 10.49% | 0.06% | 0.88% |
| **AF2 Subsampling** | 32 | 65.62% | 34.38% | 0.00% | 0.00% | 0.00% | 0.00% |
| **BioEmu-2** | 200 | 31.50% | 60.00% | 0.00% | 8.00% | 0.00% | 0.50% |
| **Gibbs 300 K** | 100 | 0.00% | 97.00% | 0.00% | 3.00% | 0.00% | 0.00% |
| **Gibbs 310 K** | 100 | 0.00% | 99.00% | 0.00% | 1.00% | 0.00% | 0.00% |

---

## Figures

### 1. Phe165 $\chi_1$ vs. $\chi_2$ Free Energy Surface

| Combined Overlay | 2×2 Ensemble Comparison |
| :---: | :---: |
| ![Phe165 chi1 chi2 combined](figures/fes_phe165_chi1_chi2_combined.png) | ![Phe165 chi1 chi2 panels](figures/fes_phe165_chi1_chi2_panels.png) |

### 2. Phe165 $\chi_1$ vs. Lys47–Glu66 (`NZ–CD`) Distance Free Energy Surface

| Combined Overlay | 2×2 Ensemble Comparison |
| :---: | :---: |
| ![Phe165 chi1 Lys47-Glu66 combined](figures/fes_phe165_chi1_lys47_glu66_combined.png) | ![Phe165 chi1 Lys47-Glu66 panels](figures/fes_phe165_chi1_lys47_glu66_panels.png) |

### 3. Independent DI × LG State Pie Charts

![DI x LG Legend](figures/pie_di_lg_legend.png)

| MD MSM | AF2 Subsampling (n = 32) | BioEmu-2 (n = 200) |
| :---: | :---: | :---: |
| ![MD MSM](figures/pie_di_lg_md_msm.png) | ![AF2](figures/pie_di_lg_af2.png) | ![BioEmu-2](figures/pie_di_lg_bioemu2.png) |

| Gibbs 300 K (n = 100) | Gibbs 310 K (n = 100) |
| :---: | :---: |
| ![Gibbs 300 K](figures/pie_di_lg_gibbs_300K.png) | ![Gibbs 310 K](figures/pie_di_lg_gibbs_310K.png) |
