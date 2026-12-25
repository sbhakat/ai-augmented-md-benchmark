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
   * Featurized by $[\sin\chi_1, \cos\chi_1, \sin\chi_2, \cos\chi_2]$ of `Trp43`, clustered with K-means++ (`k = 50`, `max_iter = 200`, `fixed_seed = 1`), and fitted with a reversible Maximum-Likelihood MSM at `lag = 500` frames (`10 ns`, `50/50` active states).
   * Coarse-grained via **6-state PCCA+ ($\mathcal{S}_1$–$\mathcal{S}_6$)** reproducing all six canonical Trp43 basins and grouped into three cryptic-pocket states:
     * **Closed ($\mathcal{S}_6$, `1LF4`-like):** $\chi_1 \approx +1.22,\; \chi_2 \approx -1.75\text{ rad}$
     * **Open ($\mathcal{S}_5$ `2BJU`-like + $\mathcal{S}_4$ `4Z22`-like):** cryptic-pocket open basins ($\chi_1 \approx -1.04, \chi_2 \approx +1.43$ and $\chi_1 \approx -1.28, \chi_2 \approx -1.50\text{ rad}$)
     * **Other ($\mathcal{S}_1$–$\mathcal{S}_3$):** remaining minor / intermediate Trp43 rotamer basins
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

| Ensemble | $n$ | Closed ($\mathcal{S}_6$) | Open ($\mathcal{S}_5 + \mathcal{S}_4$) | Other ($\mathcal{S}_1$–$\mathcal{S}_3$) | Flap Closed ($< 1.7\text{ nm}$) | Flap Open ($\ge 1.7\text{ nm}$) | Tyr79 Flipped ($\|\chi_1\| > 2.0\text{ rad}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MD MSM** | 1,600,320 frames (MSM-weighted) | **87.68%** | **12.16%** | **0.16%** | **99.13%** | **0.87%** | **16.30%** |
| **AF2 Subsampling** | 80 | **75.00%** | **3.75%** | **21.25%** | **100.00%** | 0.00% | **2.50%** |
| **BioEmu-2** | 200 | **100.00%** | **0.00%** | 0.00% | **100.00%** | 0.00% | **1.00%** |
| **Gibbs 300 K** | 100 | **100.00%** | **0.00%** | 0.00% | **100.00%** | 0.00% | 0.00% |
| **Gibbs 310 K** | 100 | **99.00%** | **0.00%** | **1.00%** | **97.00%** | **3.00%** | **4.00%** |

> **Key observations:**
> 1. **Cryptic pocket (`Trp43` $\chi_1, \chi_2$):** Under the 6-state PCCA+ partition ($\mathcal{S}_6$ Closed, $\mathcal{S}_5 + \mathcal{S}_4$ Open, $\mathcal{S}_1$–$\mathcal{S}_3$ Other), **MD-MSM** captures **12.16%** Open cryptic-pocket states ($\mathcal{S}_5$: `12.09%`, $\mathcal{S}_4$: `0.07%`) and **AF2 subsampling** recovers **3.75%** (`3/80` in $\mathcal{S}_5$) plus **21.25%** Other (`11` in $\mathcal{S}_2$, `6` in $\mathcal{S}_3$). In contrast, **BioEmu-2 (0.0%)**, **Gibbs 300 K (0.0%)**, and **Gibbs 310 K (0.0%)** never sample the open cryptic pocket ($\mathcal{S}_5$ or $\mathcal{S}_4$).
> 2. **Flap opening (`1.7 nm` cutoff):** BioEmu-2 (`0.97–1.45 nm`) and Gibbs 300 K (`1.06–1.63 nm`) remain 100% Flap Closed. Raising Gibbs temperature to **310 K** yields **3.0%** Flap Open (`DIST2` up to `1.93 nm`) and `4.0%` Tyr79 flipping, yet still fails to open the Trp43 cryptic pocket.

### Note on MSM Weighting & Feature Selection

All MD-MSM results in this folder — **all three 2D Free Energy Surfaces** (`Trp43` $\chi_1/\chi_2$, `Tyr79` $\chi_1$ vs. Flap Opening, `Trp43` $\chi_1$ vs. Flap Opening) and **both MD-MSM pie charts** (Cryptic Pocket and Flap Opening) — are reweighted by the stationary distribution ($\pi$) / trajectory weights of the **same single reversible MSM** built on `Trp43` $[\sin\chi_1, \cos\chi_1, \sin\chi_2, \cos\chi_2]$ (`k = 50`, `lag = 500` frames / `10 ns`), matching the reweighting protocol in the original `dist2-trp.ipynb` notebook (no separate flap-distance MSM was built).

Because the 320 MD trajectories come from adaptive sampling, raw unweighted frame fractions strongly over-represent rare states (e.g., $\mathcal{S}_2$ is `40.50%` raw vs. `0.063%` MSM-weighted; Flap Open $\ge 1.7\text{ nm}$ is `3.16%` raw vs. `0.87%` MSM-weighted). Reweighting by the MSM stationary distribution $\pi$ recovers equilibrium Boltzmann weights in close agreement ($\Delta G \approx 0.16\ k_B T$) with the legacy PyEMMA Bayesian MSM (`k = 100`) in `dist2-trp.ipynb`:

| State | Raw Unweighted MD | `msmneo` $\pi$ (`k = 50`) | `msmneo` $G / k_B T$ | Legacy PyEMMA $\pi$ (`k = 100`) | Legacy $G / k_B T$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **$\mathcal{S}_1$** (Other) | `0.014302` (1.43%) | **`0.000157`** (0.016%) | `8.759` | `0.000154` | `8.776` |
| **$\mathcal{S}_2$** (Other) | `0.405047` (40.50%) | **`0.000629`** (0.063%) | `7.371` | `0.000597` | `7.424` |
| **$\mathcal{S}_3$** (Other) | `0.018942` (1.89%) | **`0.000842`** (0.084%) | `7.079` | `0.000860` | `7.059` |
| **$\mathcal{S}_4$** (Open, `4Z22`) | `0.006572` (0.66%) | **`0.000677`** (0.068%) | `7.298` | `0.000918` | `6.993` |
| **$\mathcal{S}_5$** (Open, `2BJU`) | `0.072309` (7.23%) | **`0.120894`** (12.09%) | `2.113` | `0.102798` | `2.275` |
| **$\mathcal{S}_6$** (Closed, `1LF4`) | `0.482828` (48.28%) | **`0.876801`** (87.68%) | `0.131` | `0.894672` | `0.111` |
| **Flap Open ($\ge 1.7\text{ nm}$)** | `3.16%` | **`0.87%`** | — | — | — |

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

### 4. 6-State PCCA+ Partition & Trp43 Cryptic-Pocket State Populations

![6-State PCCA+ Map](figures/plm2_trp43_pcca6_state_map.png)

![Plasmepsin-II Pocket Pies Combined](figures/plm2_pocket_pies_combined.png)

![Legend](figures/pie_legend.png)

| MD MSM | AF2 Subsampling | BioEmu-2 | Gibbs 300 K | Gibbs 310 K |
| :---: | :---: | :---: | :---: | :---: |
| ![MD MSM](figures/pie_md_msm.png) | ![AF2](figures/pie_af2_subsampling.png) | ![BioEmu-2](figures/pie_bioemu2.png) | ![Gibbs 300K](figures/pie_gibbs_300K.png) | ![Gibbs 310K](figures/pie_gibbs_310K.png) |

**Supplementary Material — Unweighted MD (raw adaptive MD before MSM reweighting):**

| Unweighted MD | MD MSM (Reweighted) |
| :---: | :---: |
| ![Unweighted MD](figures/pie_md_unweighted.png) | ![MD MSM](figures/pie_md_msm.png) |

### 5. Flap Opening Populations (`1.7 nm` Dashed-Line Cutoff; MSM-Weighted MD MSM)

![Plasmepsin-II Flap Pies Combined](figures/plm2_flap_pies_combined.png)

![Flap Legend](figures/pie_flap_legend.png)

| MD MSM | AF2 Subsampling | BioEmu-2 | Gibbs 300 K | Gibbs 310 K |
| :---: | :---: | :---: | :---: | :---: |
| ![MD MSM](figures/pie_flap_md_msm.png) | ![AF2](figures/pie_flap_af2_subsampling.png) | ![BioEmu-2](figures/pie_flap_bioemu2.png) | ![Gibbs 300K](figures/pie_flap_gibbs_300K.png) | ![Gibbs 310K](figures/pie_flap_gibbs_310K.png) |
