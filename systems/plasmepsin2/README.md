# Plasmepsin-II Cryptic Pocket & Flap Opening Benchmark

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sbhakat/ai-augmented-md-benchmark/blob/main/systems/plasmepsin2/plasmepsin2_fes_and_msm.ipynb)

Comparison of **AI-augmented MD-MSM** (320 adaptive MD trajectories, 6-state PCCA+ on Trp43 $\chi_1/\chi_2$) against experimental **crystal references** (`1LF4` closed apo, `2BJU` open cryptic pocket, `4Z22` holo Flip-2), **AF2 subsampling (`n = 80`)**, **BioEmu-2 (`n = 200`)**, and **Gibbs (`300 K` & `310 K`, `n = 100` each)** for the pepsin-like aspartic protease **Plasmepsin-II** (*Plasmodium falciparum*).

---

## System & Residue Numbering

All MD topologies (`prot.pdb`), PLUMED COLVAR trajectories, and generative mmCIF ensembles (`331` residues, `LEU1`–`LEU331`, `2,618` heavy atoms/model) share a **1:1 construct numbering** shifted **+2** relative to mature Plasmepsin-II numbering:

| Construct Numbering (`prot.pdb` / mmCIF) | Mature Numbering | MDTraj 0-based `resid` | Collective Variable Role |
| :--- | :--- | :---: | :--- |
| **Asp36** | Asp34 | `35` | Catalytic aspartate (`CA` for `DIST2`) |
| **Trp43** | Trp41 | `42` | Cryptic-pocket gatekeeper (`N-CA-CB-CG` $\chi_1$, `CA-CB-CG-CD1` $\chi_2$) |
| **Tyr79** | Tyr77 | `78` | Flap-tip gatekeeper (`N-CA-CB-CG` $\chi_1$, `CA-CB-CG-CD1` $\chi_2$) |
| **Val80** | Val78 | `79` | Flap-tip residue (`CA` for `DIST2`) |

* **Cryptic Pocket Coordinates:** `Trp43` $\chi_1$ vs. `Trp43` $\chi_2$ (radian)
* **Flap Opening (`DIST2`):** `Asp36-CA` — `Val80-CA` distance (nm); dashed reference line at `1.70 nm`
* **Gatekeeper Flap Landscape:** `Tyr79` $\chi_1$ (radian) vs. `DIST2` (nm)

---

## Methods (`msmneo` / MSMBuilder Neo Pipeline)

1. **MSM Construction (`msmneo` / `deeptime`):**
   * 320 adaptive MD trajectories sampled at `stride = 20` (`5,001` frames/traj = **1,600,320 frames**) stored compactly in `data/plm2_md_stride20.npz`.
   * Featurized by $[\sin\chi_1, \cos\chi_1, \sin\chi_2, \cos\chi_2]$ of `Trp43`, clustered with K-means++ (`k = 100`, `max_iter = 200`, `fixed_seed = 1`), and fitted with a reversible Maximum-Likelihood MSM at `lag = 500` frames (`10 ns`, `100/100` active states).
   * Coarse-grained via **6-state PCCA+** and grouped into four functional Trp43 cryptic-pocket states:
     * **Closed (`1LF4`-like, Normal):** $\chi_1 \approx +1.22,\; \chi_2 \approx -1.79\text{ rad}$
     * **Open Pocket (`2BJU`-like, Flip-1):** $\chi_1 \approx -0.98,\; \chi_2 \approx +1.37\text{ rad}$
     * **Flip-2 (`4Z22`-like):** $\chi_1 \approx -1.18,\; \chi_2 \approx -1.68\text{ rad}$
     * **Other / Intermediate ($S_1$–$S_3$):** minor / bridging rotamer basins
2. **Reweighted Free Energy Surfaces:** Computed with MSM stationary trajectory weights (`100 × 100` bins, $F = -\ln P$ in $k_B T$ units) along:
   * `Trp43` $\chi_1$ vs. `Trp43` $\chi_2$
   * `Tyr79` $\chi_1$ vs. `DIST2`
   * `Trp43` $\chi_1$ vs. `DIST2`

### Reproducing the Analysis (Zero-Config After Clone)

All required MD features (`plm2_md_stride20.npz`), reference topology (`prot.pdb`), crystal & AF2 COLVAR files (`COLVAR-1lf4`, `COLVAR-2bju`, `COLVAR-4z22`, `COLVAR-combined-use-alphafold`), generative mmCIF ensembles (`plm-bioemu2-n200.cif`, `plm-gibbs-t300.cif`, `plm-n100-t310.cif`), and pre-featurized BioEmu-2/Gibbs `.csv`/`.pkl` tables are committed under [`data/`](data/).

* **Interactive Jupyter / Google Colab Notebook:** [`plasmepsin2_fes_and_msm.ipynb`](plasmepsin2_fes_and_msm.ipynb)
* **CLI Script (runs out of the box from repo root):**

```bash
python systems/plasmepsin2/run_plasmepsin2.py
```

---

## Quantitative Results

Machine-readable summary table: [`results/plasmepsin2_state_populations.csv`](results/plasmepsin2_state_populations.csv)

| Ensemble | $n$ | Closed (`1LF4`) | Open Pocket (`2BJU`) | Flip-2 (`4Z22`) | Other / Interm. | Flap Open ($\text{DIST2} \ge 1.7\text{ nm}$) | Tyr79 Flipped ($\|\chi_1\| > 2.0\text{ rad}$) | DIST2 Range (nm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MD MSM** | 1,600,320 frames (MSM-weighted) | **87.13%** | **12.74%** | **0.07%** | **0.06%** | **0.89%** | **16.69%** | `0.52 – 2.78` |
| **AF2 Subsampling** | 80 | **81.25%** | **3.75%** | 0.00% | **15.00%** | 0.00% | **2.50%** | `1.20 – 1.62` |
| **BioEmu-2** | 200 | **100.00%** | **0.00%** | 0.00% | 0.00% | 0.00% | **1.00%** | `0.97 – 1.45` |
| **Gibbs 300 K** | 100 | **100.00%** | **0.00%** | 0.00% | 0.00% | 0.00% | 0.00% | `1.06 – 1.63` |
| **Gibbs 310 K** | 100 | **99.00%** | **0.00%** | 0.00% | **1.00%** | **3.00%** | **4.00%** | `1.17 – 1.93` |

> **Key observations:**
> 1. **Cryptic pocket (`Trp43` $\chi_1, \chi_2$):** While **MD-MSM** captures the cryptic-pocket open state (`2BJU`-like, **12.74%**) and **AF2 subsampling** recovers a small open subpopulation (**3.75%**, 3/80), **BioEmu-2 (0.0%)**, **Gibbs 300 K (0.0%)**, and **Gibbs 310 K (0.0%)** remain completely trapped in the closed `1LF4`-like rotamer basin (except 1 Gibbs 310 K frame in a minor state at $\chi_1 = +2.97\text{ rad}$).
> 2. **Flap opening & Tyr79 (`Tyr79` $\chi_1$ vs. `DIST2`):** BioEmu-2 stays strictly closed (`DIST2` $\le 1.45\text{ nm}$), and Gibbs 300 K never crosses `1.70 nm` (`0%` Tyr79 flipping). Raising Gibbs temperature to **310 K** expands flap opening (`DIST2` up to `1.93 nm`, `3.0%` $\ge 1.7\text{ nm}$) and induces occasional Tyr79 flipping (`4.0%`), yet still fails to open the Trp43 cryptic pocket.

---

## Figures

### 1. Cryptic Pocket Landscape: `Trp43` $\chi_1$ vs. $\chi_2$ FES

| Combined Overlay | 2×2 Ensemble Comparison |
| :---: | :---: |
| ![Trp43 FES Combined](figures/plm2_trp43_fes_combined.png) | ![Trp43 FES Panels](figures/plm2_trp43_fes_panels.png) |

| AF2 Subsampling (n = 80) | BioEmu-2 (n = 200) |
| :---: | :---: |
| ![Trp43 AF2](figures/plm2_trp43_fes_af2.png) | ![Trp43 BioEmu-2](figures/plm2_trp43_fes_bioemu2.png) |

| Gibbs 300 K (n = 100) | Gibbs 310 K (n = 100) |
| :---: | :---: |
| ![Trp43 Gibbs 300K](figures/plm2_trp43_fes_gibbs300.png) | ![Trp43 Gibbs 310K](figures/plm2_trp43_fes_gibbs310.png) |

### 2. Flap Opening & Gatekeeper Landscape: `Tyr79` $\chi_1$ vs. `DIST2` FES

| Combined Overlay | 2×2 Ensemble Comparison |
| :---: | :---: |
| ![Tyr79 DIST2 Combined](figures/plm2_tyr79_dist2_fes_combined.png) | ![Tyr79 DIST2 Panels](figures/plm2_tyr79_dist2_fes_panels.png) |

| AF2 Subsampling (n = 80) | BioEmu-2 (n = 200) |
| :---: | :---: |
| ![Tyr79 DIST2 AF2](figures/plm2_tyr79_dist2_fes_af2.png) | ![Tyr79 DIST2 BioEmu-2](figures/plm2_tyr79_dist2_fes_bioemu2.png) |

| Gibbs 300 K (n = 100) | Gibbs 310 K (n = 100) |
| :---: | :---: |
| ![Tyr79 DIST2 Gibbs 300K](figures/plm2_tyr79_dist2_fes_gibbs300.png) | ![Tyr79 DIST2 Gibbs 310K](figures/plm2_tyr79_dist2_fes_gibbs310.png) |

### 3. Cryptic Pocket–Flap Coupling: `Trp43` $\chi_1$ vs. `DIST2` FES

| Combined Overlay | 2×2 Ensemble Comparison |
| :---: | :---: |
| ![Trp43 DIST2 Combined](figures/plm2_trp43_dist2_fes_combined.png) | ![Trp43 DIST2 Panels](figures/plm2_trp43_dist2_fes_panels.png) |

### 4. Trp43 Cryptic-Pocket State Populations (Combined & Independent Pie Charts)

![Plasmepsin-II Pocket Pies Combined](figures/plm2_pocket_pies_combined.png)

![Legend](figures/pie_legend.png)

| MD MSM | AF2 Subsampling | BioEmu-2 | Gibbs 300 K | Gibbs 310 K |
| :---: | :---: | :---: | :---: | :---: |
| ![MD MSM](figures/pie_md_msm.png) | ![AF2](figures/pie_af2_subsampling.png) | ![BioEmu-2](figures/pie_bioemu2.png) | ![Gibbs 300K](figures/pie_gibbs_300K.png) | ![Gibbs 310K](figures/pie_gibbs_310K.png) |

### 5. Flap Opening Populations (`1.7 nm` Dashed-Line Cutoff; MSM-Weighted MD MSM)

![Plasmepsin-II Flap Pies Combined](figures/plm2_flap_pies_combined.png)

![Flap Legend](figures/pie_flap_legend.png)

| MD MSM | AF2 Subsampling | BioEmu-2 | Gibbs 300 K | Gibbs 310 K |
| :---: | :---: | :---: | :---: | :---: |
| ![MD MSM](figures/pie_flap_md_msm.png) | ![AF2](figures/pie_flap_af2_subsampling.png) | ![BioEmu-2](figures/pie_flap_bioemu2.png) | ![Gibbs 300K](figures/pie_flap_gibbs_300K.png) | ![Gibbs 310K](figures/pie_flap_gibbs_310K.png) |
