# 4L-QSPR: ESOL aqueous solubility

Code, data and results of

> P. Cysewski, *Chemically Informed and Leakage-Aware QSPR Modeling: The 4L-QSPR Framework Applied to Aqueous Solubility Prediction*, Journal of Cheminformatics (submitted; full reference after publication).

The repository is the Supplementary Information of the paper. It contains everything needed to rerun the four layers of the
workflow for the curated ESOL set (1111 compounds, target logS) and the stored results of the run reported in the paper.
Descriptor calculation is not included: the COSMO-RS and PaDEL descriptor tables are provided, and the conformers and COSMO
files behind the COSMO-RS descriptors are in `esol_structures/`.

## The four layers

| Layer | Uses logS? | What it does | Script(s) |
|---|---|---|---|
| L1 | no | endpoint-independent structural groups: hybrid distance (0.8 Tanimoto on Morgan bits + 0.2 cosine on 8 RDKit descriptors), MaxMin landmarks, capacity-constrained partition, hierarchical levels `hier_level_10` ... `hier_level_500` | `L1_grouping.py` |
| L2 | no | target-free cleaning of the joined COSMO-RS + PaDEL table: missing values, low variance, near-constant descriptors, pairwise correlation above 0.95 | `L2_cleaning.py` |
| L3 | yes | DOOIT2: in each outer-training set, fold-local importance screen (top 100), Optuna NSGA-II tuning and recursive pruning on inner folds of L1 groups; pruning level by the one-standard-error rule. Nested CV estimates the performance; the final model is fitted once on all 1111 compounds | `L3_1_outer_folds.py`, `L3_2_nested_cv0.py` ... `L3_2_nested_cv4.py`, `L3_3_final_fit.py` |
| L4 | only to score | the stored final model applied once to 1822 external compounds, with a k-nearest-neighbour applicability domain | `L4_1_join_external.py`, `L4_2_check_external.py`, `L4_3_predict.py` |

The layers communicate only through files. Every join between tables uses the InChIKey, never the row position.

## Contents

### Code

| File | Role |
|---|---|
| `project.toml` | all inputs and settings of the project, in sections `[project]`, `[L1]`, `[L2]`, `[L3]`, `[L4]`, `[analysis]` |
| `L1_grouping.py` | L1 |
| `L2_cleaning.py` | L2 |
| `L3_1_outer_folds.py` | L3: five randomized partitions of the L1 groups into five outer folds |
| `L3_2_nested_cv0.py` ... `L3_2_nested_cv4.py` | L3: nested DOOIT2 cross-validation, one repeat each (identical files except `REPEAT = 0 ... 4`, so they can run in parallel) |
| `L3_3_final_fit.py` | L3: final model on all training compounds, and the list of descriptors needed for external compounds |
| `L4_1_join_external.py` | L4: joins the external COSMO-RS and PaDEL tables (InChIKey) and keeps the model descriptors |
| `L4_2_check_external.py` | L4: quality control of the external table (must print PASS) |
| `L4_3_predict.py` | L4: prediction of the external compounds, metrics, applicability domain |
| `dooit2_lib.py` | DOOIT2 functions (imported by L3 and L4; needed to load the stored final model) |
| `needed_descriptors.py` | list of descriptors used by the final models (called by `L3_3_final_fit.py`) |
| `analysis_lib.py` | helper functions of the analysis scripts |

### Input data

| File | Content |
|---|---|
| `L1_mol_curated.xlsx` | L1 reference universe: 342,526 compounds (SMILES, InChIKey, SUBSET: ESOL 1111, FreeSOL, LIPO, solub, ParisIII, BioAssyas, BDDCS, other). L1 uses structures only; the `value` column is not read |
| `L2_ESOL_COSMO_descr.xlsx` | COSMO-RS-derived descriptors of the 1111 ESOL compounds with SMILES, InChIKey, logS and the L1 group columns (sheet `lista`) |
| `L2_ESOL_PaDEL_descr.xlsx` | PaDEL 2D descriptors (PaDEL-Descriptor 2.21) of the same compounds (sheet `lista`) |
| `L4_ESOL_external-COSMO.xlsx`, `L4_ESOL_external-PaDEL.xlsx` | the same descriptors for the 1822 external compounds, with ext_id, name and measured logS |
| `esol_structures/` | optimized conformers and COSMO files of the ESOL compounds (see `esol_structures/README.md`): one archive per first letter of the InChIKey (25 archives; no ESOL InChIKey starts with E) |

### Results

| File or folder | Written by | Content |
|---|---|---|
| `L1_results/` | L1 | `L1_v55_L1B_hierarchical_mapping.xlsx` (group labels of every compound), determinism audit, run signature, RDKit8 scaler, projection figure, log |
| `L3_ESOL_COSMOPaDEL_full.xlsx` | L2 | L3 input: 1111 compounds, 639 descriptors (38 COSMO-RS + 601 PaDEL); sheets `L3_input`, `descriptor_source`, `L2_log` (1426 → 639 descriptors) |
| `L3_outer_folds_5x5.csv` | L3_1 | outer fold of every compound in each of the five repeats |
| `ESOL-COSMOPaDEL_w55_rep<r>_lgbm/` (r = 0 ... 4) | L3_2 | out-of-fold predictions, fold summary, selected hyperparameters, pruning history, TreeSHAP values, screen reports, checkpoint with all fold results, run log, figures |
| `ESOL-final_COSMO-PaDEL_fit_seed2000_lgbm/` | L3_3 | `final_models.joblib` (final models of both rules, fitted screen with training medians, applicability-domain reference), summary, `external_descriptors_needed.xlsx`, Optuna trials, log |
| `L4_ESOL_external_COSMOPaDEL_full.xlsx` | L4_1 | external table: InChIKey, SMILES, ext_id, name, logS and the 80 model descriptors |
| `external_QC.xlsx` | L4_2 | quality control of the external table |
| `ESOL-final_COSMO-PaDEL_external/` | L4_3 | `L4_external_predictions.xlsx` (every compound, both rules, applicability domain), `L4_external_metrics.xlsx` |

## Running

The scripts take no command-line arguments. Each one reads `project.toml` from the current folder; all settings become ordinary
variables. Run in this folder:

    python L1_grouping.py
    python L2_cleaning.py
    python L3_1_outer_folds.py
    python L3_2_nested_cv0.py        # ... L3_2_nested_cv4.py, in parallel if possible
    python L3_3_final_fit.py
    python L4_1_join_external.py
    python L4_2_check_external.py
    python L4_3_predict.py

In Jupyter the variables stay available for inspection:

    CONFIG_FILE = "project.toml"
    OVERRIDES = {}                   # optional: change single settings without editing the file
    %run -i L3_3_final_fit.py

`L3_2_nested_cv<r>.py` and `L3_3_final_fit.py` stop if their results already exist; L1, L2 and L4 overwrite their output
files. To keep the stored results, run a rerun in a copy of this folder or change the output names in `project.toml`.
L1 should be run from a fresh Python process (its thread settings must precede the NumPy import).

For a new project, copy `project.toml`, change file names, column names and settings; the scripts need no edits.

## Tables and figures of the paper

The analysis scripts read the files written by L3 and L4 and the `[analysis]` section of `project.toml`; they never change the
pipeline or its models. Tables go to `analysis_results/`, figures to `figures/`.

| Script | Fits models? | Output |
|---|---|---|
| `A3_1_cv_summary.py` | no | DOOIT2 per repeat and fold, one-SE vs lowest inner MAE, descriptor recurrence, SHAP shares per descriptor and source, stability, hyperparameters |
| `A3_2_baselines.py` | yes, untuned | baselines on the same outer folds: median, single descriptors, Delaney equation refitted, Tanimoto 5-NN, random forest on Morgan bits, LightGBM on RDKit descriptors / COSMO-RS only / PaDEL only / all / fold-local top 100 |
| `A3_3_regressor_grid.py` | yes, untuned | six regressors x three descriptor spaces |
| `A3_4_split_designs.py` | yes, untuned | random, L1, Butina, scaffold and UMAP splits |
| `A3_5_cv_applicability_domain.py` | no | applicability domain of every outer-fold model |
| `A3_6_method_comparison.py` | no | all methods on the same folds: repeated-measures ANOVA, Tukey groups, Nadeau–Bengio intervals |
| `A3_7_chemprop.py` | yes | Chemprop D-MPNN baseline (optional; `pip install chemprop`) |
| `A4_1_external_analysis.py` | no | external error by applicability domain, logS, size and similarity; bootstrap interval; null model; error-blind exclusions |
| `A5_figures.py` | no | Figures 2–8 of the paper |

Order: A3_1, A3_2, A3_7, then A3_3, A3_4, A3_5, then A3_6, A4_1, A5.

## Reproducibility

* L1 is deterministic: ties are broken by InChIKey and numerical libraries run single-threaded. The run signature in
  `L1_results/L1_v55_L1B_run_signature.txt` identifies the partition.
* L3 seeds: nested CV `1000 + repeat`, final model `2000`. The external set is predicted once, after it was fixed; no setting
  was changed after its results were seen.
* LightGBM and Optuna results can differ slightly between operating systems, library versions and thread counts. The stored
  results were computed on Windows.

## Requirements

Python ≥ 3.11 (`tomllib`; for 3.9–3.10 install `tomli`), numpy, pandas, scipy, scikit-learn, lightgbm, optuna, rdkit, joblib,
openpyxl, matplotlib, psutil, umap-learn (L1 projection figure, UMAP split design); xgboost and catboost (regressor grid). Tested with Python 3.13,
scikit-learn 1.9, lightgbm 4.7, optuna 5.1, rdkit 2026.09.

## License and citation

Code (`*.py`, `project.toml`): MIT License (`LICENSE`). Data and results: CC BY 4.0 (`LICENSE-DATA`). Both allow reuse,
including modification and commercial use; the data license requires credit, i.e. citing the paper above
(full reference after publication; `CITATION.cff` gives it in machine-readable form). If you use the code, please cite the
paper as well.

Not in the repository: the L1 feature cache `L1_results/L1_features_v55_L1B.pkl` (about 700 MB, above GitHub's file limit);
`L1_grouping.py` recomputes it from `L1_mol_curated.xlsx`.

## Contact

Piotr Cysewski, Department of Physical Chemistry, Faculty of Pharmacy, Collegium Medicum in Bydgoszcz,
Nicolaus Copernicus University in Toruń; piotr.cysewski@cm.umk.pl
