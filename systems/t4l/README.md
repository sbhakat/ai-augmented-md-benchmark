# T4 Lysozyme (T4L) Conformational Landscape & Locking Mechanism Benchmark

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sbhakat/ai-augmented-md-benchmark/blob/main/systems/t4l/t4l_fes_and_msm.ipynb)

Comparison of **AI-augmented MD-MSM** (combined **Round 1 + Round 2** adaptive MD: `393` trajectories) against generative AI ensembles (**BioEmu-2 `n = 200`**, **Gibbs 300 K `n = 100`**, and **Gibbs 310 K `n = 100`**) for **T4 Lysozyme (T4L)** along its hinge-bending inter-domain distances (`d1`, `d2`) and **Phe4 locking coordinate (`p`)**.

---

## System & Collective Variables

All MD topologies (`prot-masses.pdb`) and generative mmCIF ensembles (`164` residues, `MNIFEMLR...TGTWDAYKNL`, `1,308` heavy atoms/model) share an exact **1:1 residue numbering** (zero offset):

| Collective Variable | Atom Definition | Physical Meaning & State Boundary |
| :--- | :--- | :--- |
| **$d_1$ (nm)** | `Ser44 Cα` — `Ile150 Cα` | Inter-domain hinge opening (`Closed`: $d_1 < 2.5\text{ nm}$, `Open`: $d_1 \ge 2.5\text{ nm}$) |
| **$d_2$ (nm)** | `Glu22 Cα` — `Gln141 Cα` | Orthogonal domain-cleft opening distance |
| **Locking Coordinate $p$** | $p = \dfrac{\mathbf{d}_{60,67} \cdot \mathbf{d}_{67,4}}{\|\mathbf{d}_{60,67}\|^2}$ | `Lys60 Cα` $\to$ `Phe67 Cα` vs. `Phe67 Cα` $\to$ `Phe4` phenyl-ring COM (`Exposed`: $p > 0$, `Buried`: $p \le 0$) |

---

## Methods (`msmneo` / MSMBuilder Neo Pipeline)

1. **Combined Round 1 + Round 2 MD Dataset:**
   * Combines **Round 2 (`New/`, 159 trajs)** + **Round 1 (234 trajs)** = **393 trajectories** (`20,001` frames/traj at `10 ps/frame`).
   * Stored compactly at `stride = 5` (`4,001` frames/traj = **1,572,393 frames** at `50 ps/frame`) in `data/t4l_md_r1_r2_stride5.npz` (`16 MB`).
2. **MSM Construction (`msmneo` / `deeptime`):**
   * Joint 3D feature vector $(d_1, d_2, p)$, K-means++ clustering (`k = 100`, `max_iter = 75`, `fixed_seed = 1`), and reversible Maximum-Likelihood MSM at `lag = 100` frames (`5.0 ns`, `100/100` active states) — matching the physical `5 ns` lag time of `analysis.ipynb`.
   * Stationary trajectory weights (`msm_res.weights`) reweight both 2D Free Energy Surfaces (`d1 vs. d2` and `d1 vs. p`, `100 × 100` bins, $F = -\ln P$ in $k_B T$) and the 4-state quadrant populations:
     * **Buried / Open:** $p \le 0,\; d_1 \ge 2.5\text{ nm}$
     * **Exposed / Open:** $p > 0,\; d_1 \ge 2.5\text{ nm}$
     * **Buried / Closed:** $p \le 0,\; d_1 < 2.5\text{ nm}$
     * **Exposed / Closed:** $p > 0,\; d_1 < 2.5\text{ nm}$

### Reproducing the Analysis (Zero-Config After Clone)

All required MD features (`t4l_md_r1_r2_stride5.npz`), reference topology (`prot-masses.pdb`), generative mmCIF ensembles (`t4l-bioemu2-n200.cif`, `Gibbs T4L 300-1.cif`, `Gibbs T4L 310-1.cif`), and pre-featurized `.csv`/`.pkl` tables are committed under [`data/`](data/).

* **Interactive Jupyter / Google Colab Notebook:** [`t4l_fes_and_msm.ipynb`](t4l_fes_and_msm.ipynb)
* **CLI Script (runs out of the box from repo root):**

```bash
python systems/t4l/run_t4l.py
```

---

## Quantitative Results

Machine-readable summary table: [`results/t4l_state_populations.csv`](results/t4l_state_populations.csv)

| Ensemble | $n$ | Buried / Open | Exposed / Open | Buried / Closed | Exposed / Closed | Total Closed ($d_1 < 2.5\text{ nm}$) | $d_1$ Range (nm) | $p$ Range |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MD MSM** | 1,572,393 (MSM-weighted) | **61.77%** | **35.45%** | **2.20%** | **0.58%** | **2.78%** | `1.51 – 5.64` | `-4.69 – +2.77` |
| **Unweighted MD** | 1,572,393 (raw) | **58.70%** | **38.82%** | **1.89%** | **0.59%** | **2.48%** | `1.51 – 5.64` | `-4.69 – +2.77` |
| **BioEmu-2** | 200 | **8.50%** | **91.50%** | 0.00% | 0.00% | **0.00%** | `3.49 – 3.94` | `-0.48 – +0.37` |
| **Gibbs 300 K** | 100 | **25.00%** | **75.00%** | 0.00% | 0.00% | **0.00%** | `3.47 – 3.94` | `-0.39 – +0.37` |
| **Gibbs 310 K** | 100 | **35.00%** | **65.00%** | 0.00% | 0.00% | **0.00%** | `3.41 – 4.01` | `-0.53 – +0.32` |

> **Key observations:**
> 1. **Closed-state hinge bending ($d_1 < 2.5\text{ nm}$):** While **MD-MSM** captures both closed states (`Buried / Closed 2.20%`, `Exposed / Closed 0.58%`, total `2.78%` — closely matching the original RMSD-MSM 95% CIs of `[1.4%, 3.1%]` and `[0.5%, 0.9%]`) and broad inter-domain opening (`d1: 1.5–5.6 nm`, `d2: 0.4–5.6 nm`), **BioEmu-2**, **Gibbs 300 K**, and **Gibbs 310 K** remain strictly confined to `d1 = 3.41–4.01 nm`, `d2 = 0.60–1.77 nm` (**0.0% Closed**).
> 2. **Phe4 locking equilibrium ($p$):** In **MD-MSM**, **Buried / Open** (`61.8%`) is favored over **Exposed / Open** (`35.5%`). All three generative models invert this preference toward **Exposed / Open**: **BioEmu-2** (`91.5%` Exposed vs. `8.5%` Buried), **Gibbs 300 K** (`75.0%` vs. `25.0%`), and **Gibbs 310 K** (`65.0%` vs. `35.0%`), with Gibbs showing improved burial sampling as temperature increases from 300 K to 310 K.

---

## Figures

### 1. Inter-Domain Hinge Landscape: `d1` vs. `d2` FES

| Combined Overlay | 1×3 Ensemble Comparison |
| :---: | :---: |
| ![T4L d1 d2 Combined](figures/t4l_d1_d2_fes_combined.png) | ![T4L d1 d2 Panels](figures/t4l_d1_d2_fes_panels.png) |

| BioEmu-2 (n = 200) | Gibbs 300 K (n = 100) | Gibbs 310 K (n = 100) |
| :---: | :---: | :---: |
| ![BioEmu-2 d1 d2](figures/t4l_d1_d2_fes_bioemu2.png) | ![Gibbs 300K d1 d2](figures/t4l_d1_d2_fes_gibbs300.png) | ![Gibbs 310K d1 d2](figures/t4l_d1_d2_fes_gibbs310.png) |

### 2. Phe4 Locking Landscape: `d1` vs. `Locking co-ordinate (p)` FES

| Combined Overlay | 1×3 Ensemble Comparison |
| :---: | :---: |
| ![T4L d1 Lock Combined](figures/t4l_d1_lock_fes_combined.png) | ![T4L d1 Lock Panels](figures/t4l_d1_lock_fes_panels.png) |

| BioEmu-2 (n = 200) | Gibbs 300 K (n = 100) | Gibbs 310 K (n = 100) |
| :---: | :---: | :---: |
| ![BioEmu-2 d1 Lock](figures/t4l_d1_lock_fes_bioemu2.png) | ![Gibbs 300K d1 Lock](figures/t4l_d1_lock_fes_gibbs300.png) | ![Gibbs 310K d1 Lock](figures/t4l_d1_lock_fes_gibbs310.png) |

### 3. 4-State Conformational Populations (Combined & Independent Pie Charts)

![T4L Pies Combined](figures/t4l_state_pies_combined.png)

![Legend](figures/pie_legend.png)

| MD MSM | BioEmu-2 | Gibbs 300 K | Gibbs 310 K | Unweighted MD (SI) |
| :---: | :---: | :---: | :---: | :---: |
| ![MD MSM](figures/pie_md_msm.png) | ![BioEmu-2](figures/pie_bioemu2.png) | ![Gibbs 300K](figures/pie_gibbs_300K.png) | ![Gibbs 310K](figures/pie_gibbs_310K.png) | ![Unweighted MD](figures/pie_md_unweighted.png) |
