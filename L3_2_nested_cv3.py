"""L3 step 1-3, nested cross-validation: performance estimate of the DOOIT2 recipe (one repeat per run).

Input : POOL_FILE (L2 output): SMILES_COLUMN, ID_COLUMN, TARGET, GROUP_COLUMNS, then descriptors
        OUTER_FOLDS_FILE (L3_1_outer_folds.py), column rep<REPEAT>
For each outer fold, on the outer-training set only:
  step 1  descriptor screen: X-only filters + top SCREEN_K by the importance of an untuned regressor
  step 2  pruning SCREEN_K -> MIN_FEATURES: Optuna NSGA-II (MAE, complexity), inner StratifiedGroupKFold
          on the L1 groups, removal of the least important descriptor
  step 3  pruning level by the one-SE rule and by the lowest inner MAE; both models scored once on the outer test fold
Output: folder <CV_RUN_NAME>_rep<REPEAT>_<MODEL_NAME>: checkpoint (all fold results), out-of-fold predictions,
        fold summary, selected parameters, pruning history, TreeSHAP values, screen reports, figures.
The final model is fitted by L3_3_final_fit.py; these fold models are only the performance estimate.
"""
# ---- configuration: all inputs come from the project file ----
CONFIG_FILE = globals().get("CONFIG_FILE", "project.toml")
OVERRIDES = globals().get("OVERRIDES", {})        # e.g. OVERRIDES = {"REPEAT": 3} in a notebook before %run -i

REPEAT = 3

try:
    import tomllib
except ModuleNotFoundError:            # Python < 3.11: pip install tomli
    import tomli as tomllib
with open(CONFIG_FILE, "rb") as _fh:
    _cfg = tomllib.load(_fh)
globals().update(_cfg["project"])
globals().update(_cfg["L3"])
globals().update(OVERRIDES)

RANDOM_STATE = SEED_BASE + REPEAT     # seed of inner CV shuffling, Optuna and the regressor
RESULTS_DIR = f"{CV_RUN_NAME}_rep{REPEAT}_{MODEL_NAME}"

import os
import sys
import pickle
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import optuna
from sklearn.metrics import mean_absolute_error, r2_score

sys.path[:0] = [os.path.join(CODE_DIR, "L3_model"), CODE_DIR]
import dooit2_lib as L

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings('ignore', message='X does not have valid feature names')
np.seterr(over='ignore')
L.RANDOM_STATE, L.N_JOBS = RANDOM_STATE, N_JOBS

output_dir = Path(RESULTS_DIR)
CHECKPOINT_FILE = f"{output_dir}/dooit2_checkpoint_seed{RANDOM_STATE}.pkl"
output_dir.mkdir(parents=True, exist_ok=True)


class _Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, d):
        for st in self.streams: st.write(d); st.flush()
    def flush(self):
        for st in self.streams: st.flush()


_stdout0 = sys.stdout                 # console or notebook; restored at the end
_logf = open(output_dir / f"run_log_seed{RANDOM_STATE}.txt", "a", encoding="utf-8")
sys.stdout = _Tee(_stdout0, _logf)
print(f"=== RUN START {datetime.now().isoformat()} seed={RANDOM_STATE} input={POOL_FILE} config={CONFIG_FILE} ===")
if Path(CHECKPOINT_FILE).exists():
    raise RuntimeError(f"Checkpoint {CHECKPOINT_FILE} already exists - delete it or use a new CV_RUN_NAME")

# ----------------------------- data -----------------------------
df = pd.read_excel(POOL_FILE, sheet_name=POOL_SHEET)
META = [SMILES_COLUMN, ID_COLUMN, TARGET] + list(GROUP_COLUMNS)
missing_meta = [c for c in META + [GROUP_COLUMN] if c not in df.columns]
if missing_meta:
    raise KeyError(f"Input file is missing the columns {missing_meta}")
feature_cols = [c for c in df.columns if c not in META]
if DESCRIPTOR_SET != "all":
    _src = pd.read_excel(POOL_FILE, sheet_name="descriptor_source").set_index("Descriptor")["Source"]
    feature_cols = [c for c in feature_cols if _src.get(c) in DESCRIPTOR_SET]
_nonnum = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(df[c])]
if _nonnum:
    raise TypeError(f"Non-numeric descriptor columns (add them to the metadata or remove them): {_nonnum[:10]}")

print(f"dir: {output_dir}")
group_counts = df[GROUP_COLUMN].value_counts()
print('---------------------')
print(f"GROUPING COLUMN : {GROUP_COLUMN}")
print('---------------------')
print(f"Total molecules : {group_counts.sum()}")
print(f"Total groups    : {len(group_counts)}")
print(f"Largest group   : {group_counts.max()}")
print(f"Largest fraction: {group_counts.max()/group_counts.sum():.3f}")
print(f"Singletons      : {(group_counts==1).sum()}")
print(f"<3 members      : {(group_counts<3).sum()}")
print(f"<5 members      : {(group_counts<5).sum()}")
print('---------------------')
print(group_counts.describe())
print('---------------------')
print(group_counts.sort_values())
print('---------------------')

_folds = pd.read_csv(OUTER_FOLDS_FILE)
if len(_folds) != len(df) or not (_folds[ID_COLUMN].values == df[ID_COLUMN].values).all():
    raise ValueError(f"Fold file and input table are not aligned row by row ({ID_COLUMN} mismatch)")
outer_fold_ids = _folds[f"rep{REPEAT}"].to_numpy()
print(f"Outer folds: {OUTER_FOLDS_FILE}, column rep{REPEAT}; primary selection rule: {SELECTION_RULE}")
print(f"Metadata columns: {META}")
print(f"Candidate descriptors in input: {len(feature_cols)} (descriptor set: {DESCRIPTOR_SET})")
if len(feature_cols) <= SCREEN_K:
    print(f"NOTE: {len(feature_cols)} descriptors <= k={SCREEN_K}; the fold-local screen is not binding.")

# ----------------------------- nested DOOIT2 -----------------------------
cv_results = L.doo_it_procedure_sgkf_nested_pruning(
    df=df,
    feature_cols=feature_cols,
    target_col=TARGET,
    model_name=MODEL_NAME,
    group_col=GROUP_COLUMN,
    min_features=MIN_FEATURES,
    n_outer_splits=N_OUTER_SPLITS,
    n_inner_splits=N_INNER_SPLITS,
    n_trials=N_TRIALS,
    random_state=RANDOM_STATE,
    checkpoint_file=str(CHECKPOINT_FILE),
    outer_fold_ids=outer_fold_ids,
    selection_rule=SELECTION_RULE,
    nsga_population=NSGA_POPULATION,
    screen_k=SCREEN_K,
    screen=SCREEN,
    screen_params=SCREEN_PARAMS, )

pickle.dump(cv_results, open(f"{output_dir}/dooit2_final_results.pkl", "wb"))

# ----------------------------- fold summary -----------------------------
results = pickle.load(open(CHECKPOINT_FILE, "rb"))
print("Number of completed folds:", len(results))
rows = []
for r in results:
    row = {"repeat": REPEAT, "fold": r["fold"], "n_test": len(r["predictions"]["indices"]),
           "n_L1_groups": len(set(r["groups"])), "primary_rule": r["selection_rule"],
           "best_outer_mae": r["best_outer_mae"], "best_outer_r2": r["best_outer_r2"],
           "n_best_features": len(r["best_features"]), "se_at_min": r["se_at_min"]}
    for rule, b in r["by_rule"].items():
        row.update({f"{rule}_n_features": b["n_features"], f"{rule}_inner_mae": b["inner_mae"],
                    f"{rule}_outer_mae": b["outer_mae"], f"{rule}_outer_rmse": b["outer_rmse"],
                    f"{rule}_outer_r2": b["outer_r2"], f"{rule}_features": ", ".join(b["features"])})
    row["best_features"] = ", ".join(r["best_features"])
    rows.append(row)

summary_df = pd.DataFrame(rows).sort_values("fold")
print(summary_df)

print("\nDOOIT2 PERFORMANCE (per outer fold, primary rule)")
print("Mean MAE:", summary_df["best_outer_mae"].mean())
print("Std MAE :", summary_df["best_outer_mae"].std())
print("Min MAE :", summary_df["best_outer_mae"].min())
print("Max MAE :", summary_df["best_outer_mae"].max())

# ----------------------------- out-of-fold predictions -----------------------------
rows_pred = []
for r in results:
    pr = r["predictions"]
    for j, (i, yt, yp, g) in enumerate(zip(pr["indices"], pr["y_true"], pr["y_pred"], r["groups"])):
        rows_pred.append({"row": int(i), ID_COLUMN: df.iloc[i][ID_COLUMN], SMILES_COLUMN: df.iloc[i][SMILES_COLUMN],
                          "repeat": REPEAT, "outer_fold": r["fold"], "L1_group": g, "y_true": yt, "y_pred": yp,
                          "y_pred_min": r["by_rule"]["min"]["y_pred"][j],
                          "y_pred_1se": r["by_rule"]["1se"]["y_pred"][j]})
parity_df = pd.DataFrame(rows_pred).sort_values("row").reset_index(drop=True)
_e = parity_df["y_true"] - parity_df["y_pred"]
print("Pooled RMSE:", float(np.sqrt((_e**2).mean())))
pd.DataFrame([{"fold": r["fold"], "rule": rule, **b["params"]}
              for r in results for rule, b in r["by_rule"].items()]).to_excel(
    f"{output_dir}/dooit2_best_params.xlsx", index=False)
for _rule in ("min", "1se"):
    _e = parity_df["y_true"] - parity_df[f"y_pred_{_rule}"]
    print(f"POOLED [{_rule}]  MAE {_e.abs().mean():.4f}  RMSE {np.sqrt((_e**2).mean()):.4f}  "
          f"R2 {1 - (_e**2).sum() / ((parity_df['y_true'] - parity_df['y_true'].mean())**2).sum():.4f}  "
          f"descriptors {np.mean([r['by_rule'][_rule]['n_features'] for r in results]):.1f}")

# TreeSHAP values (per molecule, long format) for both rules
_shap_rows = []
for r in results:
    for rule, b in r["by_rule"].items():
        if b["shap_values"] is None:
            continue
        sv = np.asarray(b["shap_values"])[:, :-1]
        for j, feat in enumerate(b["features"]):
            _shap_rows.append(pd.DataFrame({"repeat": REPEAT, "outer_fold": r["fold"], "rule": rule,
                                            "row": r["predictions"]["indices"], "feature": feat,
                                            "feature_value": df.iloc[r["predictions"]["indices"]][feat].to_numpy(),
                                            "shap": sv[:, j]}))
if _shap_rows:
    shap_df = pd.concat(_shap_rows, ignore_index=True)
    shap_df.to_csv(f"{output_dir}/dooit2_shap_values.csv.gz", index=False)
    (shap_df.assign(abs_shap=shap_df["shap"].abs())
            .groupby(["rule", "outer_fold", "feature"])["abs_shap"].mean().reset_index()
            .to_excel(f"{output_dir}/dooit2_shap_importance.xlsx", index=False))
parity_df["residual"] = parity_df["y_true"] - parity_df["y_pred"]

mae = mean_absolute_error(parity_df["y_true"], parity_df["y_pred"])
r2 = r2_score(parity_df["y_true"], parity_df["y_pred"])
print("\nGLOBAL MODEL METRICS (pooled out-of-fold, primary rule)")
print("MAE:", mae)
print("R² :", r2)

# ----------------------------- descriptor stability and pruning trajectories -----------------------------
feature_counter = Counter()
for r in results:
    feature_counter.update(r["best_features"])
feature_stability_df = pd.DataFrame({
    "feature": list(feature_counter.keys()),
    "selection_count": list(feature_counter.values())})
feature_stability_df["selection_frequency"] = (feature_stability_df["selection_count"] / len(results))
feature_stability_df = feature_stability_df.sort_values("selection_frequency", ascending=False)
print(feature_stability_df)

pruning_rows = []
for r in results:
    for step in r["pruning_history"]:
        pruning_rows.append({
            "fold": r["fold"],
            "n_features": step["n_features"],
            "inner_mae": step["inner_mae"],
            "inner_mae_std": step.get("inner_mae_std", np.nan),
            "features": ", ".join(step["features"])})
pruning_df = pd.DataFrame(pruning_rows)

summary_df.to_excel(f"{output_dir}/dooit2_fold_summary.xlsx", index=False)
parity_df.to_excel(f"{output_dir}/dooit2_predictions.xlsx", index=False)
feature_stability_df.to_excel(f"{output_dir}/dooit2_feature_stability.xlsx", index=False)
pruning_df.to_excel(f"{output_dir}/dooit2_pruning_history.xlsx", index=False)
screen_reports = pd.concat(
    [r["screen_report"].assign(outer_fold=r["fold"]) for r in results],
    ignore_index=True,
)
screen_reports.to_excel(f"{output_dir}/screen_foldwise_reports.xlsx", index=False)

L.DOOIT2_Summary_Plot(parity_df, feature_stability_df, pruning_df, output_dir)
L.Plot_Pareto_Front(results, output_dir)
print(f"=== RUN END {datetime.now().isoformat()} ===")
sys.stdout = _stdout0
_logf.close()
