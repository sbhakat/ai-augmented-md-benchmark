# Human Glycine Transporter 1 (GlyT1): Alternating-Access Conformational Benchmark

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sbhakat/ai-augmented-md-benchmark/blob/main/systems/glyt1/glyt1_fes_and_msm.ipynb)

Comparison of **AI-augmented MD-MSM** (distance-based reversible Markov State Model across `34` adaptive MD trajectories = `340,034` frames) against **rMSA-AF2 (`n = 50`)**, **BioEmu-2 (`n = 200`)**, **Gibbs 300 K (`n = 100`)**, and **Gibbs 310 K (`n = 100`)** for **Human GlyT1**, capturing its alternating-access transition between **Inward-open**, **Occluded**, and **Outward-open** states.

---

## System, Residue Offset & Collective Variables

All GlyT1 mmCIF generative ensembles (`570` residues, N-terminal sequence `KRGNWGNQIEFVLTSVGYAVGLGNVWRFPYLCYRN...`, `4,518` heavy atoms/model) carry a uniform **+44 residue numbering offset** relative to canonical UniProt/PDB GlyT1 numbering (`canonical = local_1based + 44`; `0-based MDTraj resid = canonical - 45`):

| Collective Variable | Canonical Residue Pair | Local mmCIF Residue Pair | Atom Pair | Gate Boundary |
| :--- | :--- | :--- | :--- | :--- |
| **$d_1$ (x-axis, nm)** | `Arg71 – Asp474` (`TM1 ↔ TM10`) | `ARG 27 – ASP 430` (`resid 26 – 429`) | `Cα – Cα` | **`1.10 nm`** (Extracellular gate) |
| **$d_6$ (y-axis, nm)** | `Tyr62 – Trp322` (`TM1 ↔ TM6`) | `TYR 18 – TRP 278` (`resid 17 – 277`) | `Cα – Cα` | **`1.18 nm`** (Intracellular gate) |
| **Y62 $\chi_1, \chi_2$ (rad)** | `Tyr62` side-chain flipping | `TYR 18` (`resid 17`) | `N–Cα–Cβ–Cγ` / `Cα–Cβ–Cγ–Cδ1` | `trans` ($\lvert\chi_1\rvert > 2$), `gauche−` ($-2 \le \chi_1 < 0$), `gauche+` ($0 \le \chi_1 \le 2$) |

### 4-State Conformational Partition

* **Inward:** $d_1 < 1.10\text{ nm}$ and $d_6 > 1.18\text{ nm}$ (extracellular gate closed, intracellular gate open)
* **Occluded:** $d_1 < 1.10\text{ nm}$ and $d_6 \le 1.18\text{ nm}$ (both gates closed)
* **Outward:** $d_1 \ge 1.10\text{ nm}$ and $d_6 \le 1.18\text{ nm}$ (extracellular gate open, intracellular gate closed)
* **Unassigned (Double-open):** $d_1 \ge 1.10\text{ nm}$ and $d_6 > 1.18\text{ nm}$

---

## Methods (`msmneo` / MSMBuilder Neo Distance-MSM Pipeline)

1. **MD Distance Dataset (`340,034` frames, `3.40 µs` aggregate at `dt = 10 ps`):**
   * Combines `data/distance_occluded.pkl` (`8` trajs, `80,008` frames), `data/distance_inward.pkl` (`10` trajs, `100,010` frames), and `data/distance_outward.pkl` (`16` trajs, `160,016` frames) in the exact order `distocc + distinward + distout`.
2. **Distance-Based Reversible MSM (`msmneo` / `deeptime`):**
   * K-means++ clustering (`k = 200`, `max_iter = 100`, `fixed_seed = 1`) on the 2D gating distance vector $(d_1, d_6)$, followed by a reversible Maximum-Likelihood MSM at `lag = 2500` frames (`25.0 ns`; `200/200` active states, `100%` counts used).
   * **MSM Weighting & Legacy Notebook Fixes:** Every MD-MSM free energy surface (`100 × 100` bins, $F = -\ln P$ in $k_B T$) and macrostate pie chart is rigorously weighted by the reversible MSM stationary distribution (`msm_res.weights`). Compared with the legacy PyEMMA notebook (`mom-ml-cv.ipynb`), this pipeline fixes two subtle bugs:
     1. Legacy Cells 74 & 76 passed `weightdist=...` (an invalid keyword argument ignored by PyEMMA with a `UserWarning`), accidentally rendering unweighted FES plots; here `weights=msm_res.weights` is applied properly.
     2. Legacy Cell 77 indexed `weightsdist` (ordered `Occluded + Inward + Outward`) using boolean masks computed on `geometric` (ordered `Inward + Outward + Occluded`), misaligning weights across trajectories; here masks are evaluated directly on `dxxcomb` aligned 1:1 with `msm_res.weights`.
3. **Lag-Time Stability (`2–25 ns`):**
   * Across lags `10–25 ns`, all four equilibrium populations remain tightly converged (`Inward`: `46.98% → 46.90%`, `Occluded`: `28.69% → 29.99%`, `Outward`: `18.99% → 17.36%`, `Unassigned`: `5.34% → 5.75%`); full diagnostics in [`results/glyt1_msm_lag_convergence.csv`](results/glyt1_msm_lag_convergence.csv).

### Reproducing the Analysis (Zero-Config After Clone)

All required MD distance pickles (`distance_{occluded,inward,outward}.pkl`), matched MD Y62 dihedral pickles (`y62_chi_{occluded,inward,outward}.pkl`, verified 1:1 trajectory alignment with `max |Δd| ≤ 8.3×10⁻⁷ nm`), `COLVAR-geometric` (`rMSA-AF2`), generative mmCIF ensembles (`human-glycine-transporter-n200-bioemu2.cif.gz` — natively readable by `mdtraj.load`, `human-glycin-transporter-t300-n100-gibbs.cif`, and `human-glycine-transporter-n100-t310-gibbs.cif`), and pre-featurized `.csv`/`.pkl` tables are committed under [`data/`](data/).

* **Interactive Jupyter / Google Colab Notebook:** [`glyt1_fes_and_msm.ipynb`](glyt1_fes_and_msm.ipynb)
* **CLI Script (runs out of the box from repo root):**

```bash
python systems/glyt1/run_glyt1.py
```

---

## Quantitative Results

Machine-readable tables: [`results/glyt1_state_populations.csv`](results/glyt1_state_populations.csv) | [`results/glyt1_y62_rotamer_populations.csv`](results/glyt1_y62_rotamer_populations.csv) | [`results/glyt1_ensemble_summary.csv`](results/glyt1_ensemble_summary.csv) | [`results/glyt1_msm_lag_convergence.csv`](results/glyt1_msm_lag_convergence.csv)

### Alternating-Access Gate States (`R71–D474` & `Y62–W322`)

| Ensemble | $n$ | Inward | Occluded | Outward | Unassigned | `R71–D474` Range (nm) | `Y62–W322` Range (nm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MD MSM** | 340,034 (MSM-weighted) | **46.90%** | **29.99%** | **17.36%** | **5.75%** | `0.772 – 1.523` | `0.842 – 1.654` |
| **Unweighted MD** | 340,034 (raw) | **43.31%** | **27.12%** | **25.03%** | **4.54%** | `0.772 – 1.523` | `0.842 – 1.654` |
| **rMSA-AF2** | 50 | **22.00%** | **14.00%** | **64.00%** | 0.00% | `0.835 – 1.442` | `1.033 – 1.337` |
| **BioEmu-2** | 200 | **16.50%** | **83.50%** | **0.00%** | 0.00% | `0.859 – 1.066` | `0.782 – 1.408` |
| **Gibbs 300 K** | 100 | **0.00%** | **33.00%** | **67.00%** | 0.00% | `1.003 – 1.264` | `0.958 – 1.135` |
| **Gibbs 310 K** | 100 | **0.00%** | **47.00%** | **53.00%** | 0.00% | `1.019 – 1.263` | `0.990 – 1.169` |

> **Key observations:**
> 1. **Striking complementary failure modes between BioEmu-2 and Gibbs (300 K & 310 K):** Neither generative model captures the full alternating-access cycle of GlyT1, and they fail in **opposite directions**:
>    * **BioEmu-2 (`n = 200`)** remains strictly below the extracellular gate cutoff (`R71–D474 ≤ 1.066 nm < 1.10 nm`), sampling **0.00% Outward-open** and over-populating the **Occluded** basin (`83.5%` vs. `30.0%` in MD-MSM) with only `16.5%` Inward-open.
>    * **Gibbs 300 K (`n = 100`) & Gibbs 310 K (`n = 100`)** remain strictly below the intracellular gate cutoff (`Y62–W322 ≤ 1.135 nm` at 300 K and `≤ 1.169 nm` at 310 K, both `< 1.18 nm`), sampling **0.00% Inward-open** — completely missing the dominant equilibrium basin (`46.9%` in MD-MSM) — while concentrating in **Outward** (`67.0%` at 300 K, `53.0%` at 310 K) and **Occluded** (`33.0%` at 300 K, `47.0%` at 310 K). Raising temperature from 300 K to 310 K shifts Gibbs slightly toward Occluded (`+14%`) but still never crosses into the Inward-open state.
> 2. **rMSA-AF2 (`n = 50`)** is the only static/generative ensemble that spans all three major functional basins (`Inward 22.0%`, `Occluded 14.0%`, `Outward 64.0%`), although its relative populations are heavily inverted toward Outward-open (`64.0%` vs. `17.4%` in MD-MSM).
> 3. **Effect of MSM Reweighting:** Because the MD dataset starts with `16` Outward trajectories vs. `10` Inward and `8` Occluded trajectories, raw unweighted MD overestimates Outward (`25.03%`). Reversible MSM reweighting corrects this starting-state bias to **`46.90%` Inward, `29.99%` Occluded, `17.36%` Outward, `5.75%` Unassigned**.

### Y62 Side-Chain Flipping Rotamer Populations (`Y62` $\chi_1$)

| Ensemble | $n$ | `trans` ($\lvert\chi_1\rvert > 2.0$) | `gauche−` ($-2.0 \le \chi_1 < 0$) | `gauche+` ($0 \le \chi_1 \le 2.0$) |
| :--- | :---: | :---: | :---: | :---: |
| **MD MSM** | 340,034 (MSM-weighted) | **58.73%** | **35.65%** | **5.62%** |
| **Unweighted MD** | 340,034 (raw) | **62.86%** | **31.36%** | **5.78%** |
| **rMSA-AF2** | 50 | **100.00%** | 0.00% | 0.00% |
| **BioEmu-2** | 200 | **72.50%** | **5.50%** | **22.00%** |
| **Gibbs 300 K** | 100 | **100.00%** | 0.00% | 0.00% |
| **Gibbs 310 K** | 100 | **100.00%** | 0.00% | 0.00% |

> **Y62 flipping observations:**
> * **rMSA-AF2**, **Gibbs 300 K**, and **Gibbs 310 K** are **100% locked in the `trans` rotamer** (`0.00%` `gauche−`, `0.00%` `gauche+`), completely missing the deep `gauche−` flipping basin (`35.65%` in MD-MSM) as well as the minor `gauche+` basin (`5.62%`).
> * **BioEmu-2** is the only generative model that samples Y62 $\chi_1$ flips, but it strongly under-samples the major `gauche−` basin (`5.50%` vs. `35.65%` in MD-MSM) while over-populating `gauche+` (`22.00%` vs. `5.62%`, including high-energy conformations around $\chi_1 \approx +1.2,\; \chi_2 \approx +1.5$ outside the equilibrium MD landscape).

---

## Figures

### 1. Alternating-Access Gate Free Energy Surface (`R71–D474` vs. `Y62–W322`)

| Combined Overlay | 2×2 Ensemble Comparison |
| :---: | :---: |
| ![GlyT1 Gate FES Combined](figures/glyt1_gate_fes_combined.png) | ![GlyT1 Gate FES Panels](figures/glyt1_gate_fes_panels.png) |

| rMSA-AF2 (n = 50) | BioEmu-2 (n = 200) | Gibbs 300 K (n = 100) | Gibbs 310 K (n = 100) |
| :---: | :---: | :---: | :---: |
| ![rMSA-AF2 FES](figures/glyt1_gate_fes_af2.png) | ![BioEmu-2 FES](figures/glyt1_gate_fes_bioemu2.png) | ![Gibbs 300K FES](figures/glyt1_gate_fes_gibbs300.png) | ![Gibbs 310K FES](figures/glyt1_gate_fes_gibbs310.png) |

### 2. 4-State Conformational Populations (Combined & Independent Pie Charts)

![GlyT1 Pie Summary](figures/pie_summary.png)

![GlyT1 Pie Legend](figures/pie_legend.png)

| MD MSM | rMSA-AF2 | BioEmu-2 | Gibbs 300 K | Gibbs 310 K | Unweighted MD (SI) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| ![MD MSM](figures/pie_md_msm.png) | ![rMSA-AF2](figures/pie_af2.png) | ![BioEmu-2](figures/pie_bioemu2.png) | ![Gibbs 300K](figures/pie_gibbs300.png) | ![Gibbs 310K](figures/pie_gibbs310.png) | ![Unweighted MD](figures/pie_md_unweighted.png) |

### 3. Y62 Side-Chain Flipping Free Energy Surface (`Y62` $\chi_1$ vs. $\chi_2$) & Rotamer Pie Charts

| Combined Overlay | 2×2 Ensemble Comparison |
| :---: | :---: |
| ![GlyT1 Y62 FES Combined](figures/glyt1_y62_fes_combined.png) | ![GlyT1 Y62 FES Panels](figures/glyt1_y62_fes_panels.png) |

| rMSA-AF2 (n = 50) | BioEmu-2 (n = 200) | Gibbs 300 K (n = 100) | Gibbs 310 K (n = 100) |
| :---: | :---: | :---: | :---: |
| ![rMSA-AF2 Y62 FES](figures/glyt1_y62_fes_af2.png) | ![BioEmu-2 Y62 FES](figures/glyt1_y62_fes_bioemu2.png) | ![Gibbs 300K Y62 FES](figures/glyt1_y62_fes_gibbs300.png) | ![Gibbs 310K Y62 FES](figures/glyt1_y62_fes_gibbs310.png) |

![GlyT1 Y62 Pie Summary](figures/pie_y62_summary.png)

![GlyT1 Y62 Pie Legend](figures/pie_y62_legend.png)

| MD MSM | rMSA-AF2 | BioEmu-2 | Gibbs 300 K | Gibbs 310 K | Unweighted MD (SI) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| ![MD MSM Y62](figures/pie_y62_md_msm.png) | ![rMSA-AF2 Y62](figures/pie_y62_af2.png) | ![BioEmu-2 Y62](figures/pie_y62_bioemu2.png) | ![Gibbs 300K Y62](figures/pie_y62_gibbs300.png) | ![Gibbs 310K Y62](figures/pie_y62_gibbs310.png) | ![Unweighted MD Y62](figures/pie_y62_md_unweighted.png) |

### 4. Distance-MSM Lag-Time Convergence (`k = 200`, `2–25 ns`)

![GlyT1 Lag Convergence](figures/glyt1_lag_convergence.png)
