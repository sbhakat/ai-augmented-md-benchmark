# AI-Augmented Molecular Simulation vs. Generative Conformational Ensembles

Benchmarking generative AI protein ensemble predictors (**BioEmu-2**, **Gibbs**, and **AlphaFold2 MSA subsampling**) against **AI-augmented Molecular Dynamics + Markov State Models (MD-MSM)** across biologically relevant conformational transitions.

---

## Overall Scientific Aim

Generative AI algorithms such as **BioEmu-2** and **Gibbs** promise rapid sampling of protein conformational ensembles directly from sequence, bypassing explicit-solvent molecular dynamics (MD). A critical open question is whether these generative ensembles quantitatively recover:

1. **Conformational heterogeneity & minor metastable states** (including rare, functionally essential flipped/inactive states).
2. **Coupled allosteric/catalytic transitions** (e.g., DFG-Phe flipping coupled to $\alpha$C-helix salt-bridge breaking in protein kinases).
3. **Thermodynamic Boltzmann weights** relative to equilibrium free energy surfaces (FES) reconstructed from **AI-augmented molecular simulation** (enhanced/adaptive MD + Markov State Modeling).

This repository provides a modular, reproducible **`msmneo`-compatible** codebase (`deeptime` + `mdtraj`, fully replacing legacy `pyemma`) to project generative ensembles onto MSM-reweighted free energy landscapes and compare macrostate populations systematically across multiple protein families.

---

## Benchmark Systems

| System | Protein Family | Target Conformational Transition | Status |
| :--- | :--- | :--- | :---: |
| [**RIPK2**](systems/ripk2/README.md) | Ser/Thr Protein Kinase | DFG-Phe165 ($\chi_1, \chi_2$) flipping & Lys47–Glu66 salt-bridge coupling | **Completed** |
| Abl, BRAF (WT / V600E), BAX, T4L, GlyT1, Plasmepsin, TNF | Kinases, apoptosis regulators, transporters, proteases, cytokines | Multi-system conformational landscape benchmark | *Planned* |

---

## Repository Structure

```text
ai-augmented-md-benchmark/
├── environment.yml                 # msmneo-compatible conda/micromamba environment
├── pyproject.toml                  # Package metadata (msmneo-bench)
├── src/
│   └── msmneo_bench/
│       ├── msm.py                  # deeptime K-means++ & reversible MSM + 2D FES
│       ├── features.py             # MDTraj mmCIF/PDB ensemble CV extraction
│       └── plotting.py             # Publication FES overlays, 2x2 panels & pie charts
└── systems/
    └── ripk2/
        ├── README.md               # Detailed RIPK2 methods, mapping & results
        ├── run_ripk2.py            # Reproducible msmneo CLI analysis pipeline
        ├── results/                # Quantitative CSV tables (populations & per-model CVs)
        └── figures/                # High-resolution FES & DI x LG pie chart figures
```

---

## Environment Setup (`msmneo`)

All code is built natively for the **`msmneo`** Python 3.12 environment (`deeptime`, `mdtraj`, `numpy`, `scipy`, `pandas`, `matplotlib`, `seaborn`):

```bash
micromamba create -f environment.yml
micromamba activate msmneo
```

To reproduce the RIPK2 analysis from local MD feature pickles and mmCIF ensembles:

```bash
python systems/ripk2/run_ripk2.py --data-dir /path/to/RIPK2
```

---

## Featured Results: RIPK2 Kinase

Full details, numbering tables, and independent per-ensemble pie charts are available in [**systems/ripk2/README.md**](systems/ripk2/README.md).

### Key Findings

* **MD-MSM (3.2M frames, lag = 1 ns)** captures all six coupled **DI** (Phe165 $\chi_1$) × **LG** (Lys47 NZ–Glu66 CD) states, dominated by the active state $\text{DI}_N\text{LG}_L$ (**67.1%**) with significant salt-bridge-broken $\text{DI}_N\text{LG}_U$ (**20.7%**) and Phe-flipped $\text{DI}_{F1}\text{LG}_U$ (**10.5%**) populations.
* **BioEmu-2 ($n = 200$)** captures the broadest conformational diversity among the generative methods — sampling both Phe165 $\chi_2$ basins, recovering the major flipped states ($\text{DI}_{F1}\text{LG}_U = 8.0\%$, $\text{DI}_{F2}\text{LG}_U = 0.5\%$), and spanning both formed (`< 0.45 nm`: **31.5%**) and broken (`≥ 0.45 nm`: **68.5%**) Lys47–Glu66 salt-bridge states, though shifted toward the broken salt-bridge basin relative to MD-MSM.
* **AF2 Subsampling ($n = 32$)** accurately mirrors the active-vs-broken salt-bridge ratio within $\text{DI}_N$ (**65.6% / 34.4%**) but fails to sample any DFG-Phe165 flipping ($\text{DI}_{F1} = 0\%$, $\text{DI}_{F2} = 0\%$, $\chi_2 > 0 = 0\%$).
* **Gibbs (300 K & 310 K, $n = 100$ each)** collapses almost exclusively into $\text{DI}_N\text{LG}_U$ (**97.0%** at 300 K; **99.0%** at 310 K), with **0.0%** salt-bridge formation (`min = 0.70 nm` at 300 K, `0.84 nm` at 310 K) and minimal Phe165 flipping (`1–3%`).

### Quantitative Comparison (Combined DI × LG State Populations)

| Ensemble | $n$ | $\text{DI}_N\text{LG}_L$ | $\text{DI}_N\text{LG}_U$ | $\text{DI}_{F1}\text{LG}_L$ | $\text{DI}_{F1}\text{LG}_U$ | $\text{DI}_{F2}\text{LG}_L$ | $\text{DI}_{F2}\text{LG}_U$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MD MSM** | 3.2M frames (reweighted) | **67.10%** | **20.71%** | **0.76%** | **10.49%** | **0.06%** | **0.88%** |
| **AF2 Subsampling** | 32 | **65.62%** | **34.38%** | 0.00% | 0.00% | 0.00% | 0.00% |
| **BioEmu-2** | 200 | **31.50%** | **60.00%** | 0.00% | **8.00%** | 0.00% | **0.50%** |
| **Gibbs 300 K** | 100 | 0.00% | **97.00%** | 0.00% | **3.00%** | 0.00% | 0.00% |
| **Gibbs 310 K** | 100 | 0.00% | **99.00%** | 0.00% | **1.00%** | 0.00% | 0.00% |

### RIPK2 Free Energy Surface Projections

| Phe165 $\chi_1$ vs. $\chi_2$ (2×2 Comparison) | Phe165 $\chi_1$ vs. Lys47–Glu66 Distance (2×2 Comparison) |
| :---: | :---: |
| ![Phe165 chi1 chi2 panels](systems/ripk2/figures/fes_phe165_chi1_chi2_panels.png) | ![Phe165 chi1 Lys47-Glu66 panels](systems/ripk2/figures/fes_phe165_chi1_lys47_glu66_panels.png) |

### Combined DI × LG Macrostate Populations

![DI x LG Macrostates Pie Chart](systems/ripk2/figures/di_lg_macrostates_pie.png)
