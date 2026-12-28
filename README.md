# AI-Augmented Molecular Simulation vs. Generative Conformational Ensembles

Benchmarking generative AI conformational ensemble predictors (**BioEmu-2**, **Gibbs**, and **AlphaFold2 MSA subsampling**) against **AI-augmented Molecular Dynamics + Markov State Models (MD-MSM)** across biologically relevant protein conformational transitions.

---

## Overall Scientific Aim

Generative AI algorithms such as **BioEmu-2** and **Gibbs** promise rapid sampling of protein conformational ensembles directly from sequence, bypassing explicit-solvent molecular dynamics (MD). A central question is whether these generative models accurately recover:

1. **Conformational heterogeneity & rare metastable states** (e.g., functionally critical side-chain flips, cryptic states, or inactive conformations).
2. **Coupled allosteric and catalytic transitions** (e.g., DFG-Phe flipping coupled to $\alpha$C-helix salt-bridge dynamics in kinases).
3. **Thermodynamic Boltzmann weights** relative to equilibrium free energy surfaces (FES) reconstructed via **AI-augmented molecular simulation** (enhanced/adaptive MD + Markov State Modeling).

This repository provides a modular, reproducible codebase built on [**MSMBuilder Neo (`msmbuilder-neo`)**](https://github.com/sbhakat/msmbuilder-neo) (with `deeptime` and `mdtraj`) to project generative ensembles onto MSM-reweighted free energy landscapes and quantify macrostate population agreement across eight biologically diverse protein systems.

---

## Benchmark Systems (Final Suite — 8 Systems)

Each system lives in its own folder under `systems/<system_name>/` containing its own README, quantitative results, publication figures, Colab-ready `msmneo` notebook, analysis script, and featurized MD/generative ensemble inputs:

| System | Protein Family | Target Conformational Transition | Status |
| :--- | :--- | :--- | :---: |
| [**RIPK2**](systems/ripk2/README.md) | Ser/Thr Protein Kinase | DFG-Phe165 ($\chi_1, \chi_2$) flipping & Lys47–Glu66 salt-bridge coupling | **Completed** |
| [**ABL Kinase**](systems/abl/README.md) | Tyr Protein Kinase | DFG-in / DFG-out / $\text{DFG}_{\text{Neo1,2}}$ transitions (`Phe401–Glu305` & `Lys290–Phe401`) | **Completed** |
| [**Plasmepsin-II**](systems/plasmepsin2/README.md) | Aspartic Protease | Trp43 ($\chi_1, \chi_2$) cryptic pocket opening & Tyr79 ($\chi_1$) / `DIST2` flap dynamics | **Completed** |
| [**T4 Lysozyme (T4L)**](systems/t4l/README.md) | Glycoside Hydrolase | Hinge-bending (`d1`, `d2`) & Phe4 locking mechanism (`p`) | **Completed** |
| [**BRAF (WT & V600E)**](systems/braf/README.md) | Ser/Thr Protein Kinase | Oncogenic V600E shift: Phe595 ($\chi_1, \chi_2$), `Lys483–Glu501` salt bridge & `Asp594–Ser602` A-loop | **Completed** |
| [**Human GlyT1**](systems/glyt1/README.md) | SLC6 Neurotransmitter Transporter | Alternating-access gating (`R71–D474`, `Y62–W322`) & `Y62` ($\chi_1$) flipping distance MSM | **Completed** |
| [**IRAK4 Kinase**](systems/irak4/README.md) | Ser/Thr Protein Kinase | DFG-Phe330 ($\chi_1, \chi_2$) flipping & `Lys213–Glu233` salt-bridge coupling | **Completed** |
| [**Human BAX**](systems/bax/README.md) | BCL-2 Apoptosis Regulator | C-terminal $\alpha 9$-helix dislodgement (`RMSD_α9`, $\alpha 5$–$\alpha 9$ groove COM, `Asp98–Ser184` latch & $\alpha 9$ helicity) 3D MSM | **Completed** |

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
    └── <system_name>/
        ├── README.md               # System-specific methods, results & embedded figures
        ├── <system>_fes_and_msm.ipynb  # Trimmed msmneo-compatible Jupyter notebook
        ├── run_<system>.py         # Reproducible CLI pipeline
        ├── data/                   # Necessary MD feature .pkl & reference COLVAR files
        ├── results/                # Quantitative CSV tables (populations & ensemble CVs)
        └── figures/                # Publication-quality FES & state pie chart figures
```

---

## Environment Setup (`msmneo` / MSMBuilder Neo)

All scripts and notebooks are compatible with [**MSMBuilder Neo**](https://github.com/sbhakat/msmbuilder-neo) ([docs](https://sbhakat.github.io/msmbuilder-neo/)) on modern Python ($\ge 3.10$, NumPy 2) with the `deeptime` extra:

```bash
# Option 1: Install MSMBuilder Neo directly via pip
pip install "msmbuilder-neo[deeptime]" matplotlib seaborn pandas

# Option 2: Create the full msmneo micromamba/conda environment
micromamba create -f environment.yml
micromamba activate msmneo
```

See each individual system folder under [`systems/`](systems/) for system-specific reproduction commands, notebooks, and results.
