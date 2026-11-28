"""L3 final step: fit the final DOOIT2 model on ALL training compounds (no external data touched).

The recipe of L3_2_nested_cv.py applied once to the whole training set:
  step 1  X-only filters + top SCREEN_K by the importance of an untuned regressor, fitted on all training compounds
  step 2  pruning SCREEN_K -> MIN_FEATURES, Optuna NSGA-II (population NSGA_POPULATION, N_TRIALS per step),
          inner StratifiedGroupKFold on the L1 groups
  step 3  pruning level by the one-SE rule (primary) and by the lowest inner MAE (also kept);
          both models refitted on all training compounds; applicability-domain reference stored
Output (FINAL_DIR):
  final_models.joblib               everything L4 needs: fitted screen (imputation medians), models, descriptor lists,
                                    AD reference, training InChIKeys
  L3_final_fit_summary.xlsx         models, pruning history, screen report
  external_descriptors_needed.xlsx  descriptors used by the final models: the list for the external descriptor tables
The nested-CV fold models are NOT used here: they are trained on 80% subsets and only estimate performance.
"""
# ---- configuration: all inputs come from the project file ----
CONFIG_FILE = globals().get("CONFIG_FILE", "project.toml")
OVERRIDES = globals().get("OVERRIDES", {})
try:
    import tomllib
except ModuleNotFoundError:            # Python < 3.11: pip install tomli
    import tomli as tomllib
with open(CONFIG_FILE, "rb") as _fh:
    _cfg = tomllib.load(_fh)
globals().update(_cfg["project"])
globals().update(_cfg["L3"])
globals().update(OVERRIDES)

SEED, RESULTS_DIR = FINAL_SEED, FINAL_DIR

import os
import sys
import hashlib
import platform
import pickle
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import optuna
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import mean_absolute_error, r2_score

sys.path[:0] = [os.path.join(CODE_DIR, "L3_model"), CODE_DIR]
import dooit2_lib as L
from needed_descriptors import write_needed_descriptors

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings('ignore', message='X does not have valid feature names')
L.RANDOM_STATE, L.N_JOBS = SEED, FINAL_N_JOBS          # globals read by objective_sgkf / importance functions

out = Path(RESULTS_DIR); out.mkdir(parents=True, exist_ok=True)
bundle_path = out / 'final_models.joblib'
if bundle_path.exists():
    raise RuntimeError(f'{bundle_path} exists - delete it or change FINAL_DIR')


class _Tee:
    def __init__(self, *s): self.s = s
    def write(self, d):
        for st in self.s: st.write(d); st.flush()
    def flush(self):
        for st in self.s: st.flush()


_stdout0 = sys.stdout                 # console or notebook; restored at the end
_logf = open(out / f'fit_log_seed{SEED}.txt', 'a', encoding='utf-8')
sys.stdout = _Tee(_stdout0, _logf)
print(f'=== L3 FINAL FIT START {datetime.now().isoformat()} seed={SEED} input={POOL_FILE} config={CONFIG_FILE} ===')

# ----------------------------- training data -----------------------------
df = pd.read_excel(POOL_FILE, sheet_name=POOL_SHEET)
meta_cols = [SMILES_COLUMN, ID_COLUMN, TARGET] + list(GROUP_COLUMNS)
missing_meta = [c for c in meta_cols + [GROUP_COLUMN] if c not in df.columns]
if missing_meta:
    raise KeyError(f'Input file is missing the columns {missing_meta}')
all_desc = [c for c in df.columns if c not in meta_cols]
df[ID_COLUMN] = df[ID_COLUMN].astype(str).str.strip().str.upper()
if df[ID_COLUMN].duplicated().any():
    raise ValueError(f'Duplicate {ID_COLUMN} values in the training table')
if not np.isfinite(df[TARGET].astype(float)).all():
    raise ValueError('Non-finite target values in the training table')
xl = pd.ExcelFile(POOL_FILE)
if 'descriptor_source' in xl.sheet_names:
    descriptor_source = xl.parse('descriptor_source').set_index('Descriptor')['Source'].reindex(all_desc).fillna('unknown').to_dict()
else:
    descriptor_source = {c: 'unknown' for c in all_desc}
feature_cols = all_desc if DESCRIPTOR_SET == 'all' else [c for c in all_desc if descriptor_source[c] in DESCRIPTOR_SET]
sha = hashlib.sha256(Path(POOL_FILE).read_bytes()).hexdigest()
gc = df[GROUP_COLUMN].value_counts()
print(f'Training compounds: {len(df)}; L1 groups: {len(gc)} (singletons {int((gc == 1).sum())}); '
      f'descriptor set {DESCRIPTOR_SET}: {len(feature_cols)} candidates '
      f'({pd.Series([descriptor_source[c] for c in feature_cols]).value_counts().to_dict()}); sha256 {sha[:12]}')

np.random.seed(SEED)
y = df[TARGET].to_numpy(dtype=float)
groups = df[GROUP_COLUMN].to_numpy()
strata = L.create_target_strata(y)

# ----------------------------- step 1: descriptor screen on all training compounds -----------------------------
cur = L.FoldwiseDescriptorCurator(
    k=SCREEN_K, screen=SCREEN,
    model_factory=lambda: L.make_regressor(MODEL_NAME, random_state=SEED, **SCREEN_PARAMS[MODEL_NAME]),
).fit(df[feature_cols], y)
X_s = cur.transform(df[feature_cols])
current = cur.selected_features_.copy()
print(f'Screen: {cur.n_input_} -> {cur.n_after_filters_} after X-only filters -> {len(current)} after top-{SCREEN_K} {SCREEN} screen')

# ----------------------------- step 2: pruning loop (as in the nested CV) -----------------------------
hist, trials = [], []
prev = None
while len(current) >= MIN_FEATURES:
    Xc = X_s[current]
    sampler = optuna.samplers.NSGAIISampler(population_size=NSGA_POPULATION, seed=SEED + len(hist))
    study = optuna.create_study(directions=['minimize', 'minimize'], sampler=sampler)
    if prev is not None:
        study.enqueue_trial(prev)
    study.optimize(lambda t: L.objective_sgkf(trial=t, X_data=Xc, y_data=y, groups=groups, strata=strata,
                                              model_name=MODEL_NAME, n_splits=N_INNER_SPLITS),
                   n_trials=N_TRIALS, show_progress_bar=False)
    trials.append(study.trials_dataframe().assign(n_features=len(current)))
    bt = min(study.best_trials, key=lambda t: t.values[0])
    prev = bt.params
    hist.append({'n_features': len(current), 'features': list(current), 'inner_mae': bt.values[0],
                 'inner_mae_std': float(bt.user_attrs.get('mae_std', np.nan)), 'complexity': bt.values[1],
                 'params': bt.params})
    print(f'  {len(current):3d} descriptors | inner MAE {bt.values[0]:.4f}')
    if len(current) == MIN_FEATURES:
        break
    model = L.make_regressor(MODEL_NAME, **bt.params)
    model.fit(Xc.values, y)
    imp = L.get_feature_importances_from_model(champion_model=model, X_data=Xc, y_data=y,
                                               groups=groups, strata=strata, n_splits=N_INNER_SPLITS)
    current.remove(imp.iloc[0]['Feature_Name'])

# ----------------------------- step 3: pruning level, final fits, AD reference -----------------------------
h_mae = np.array([h['inner_mae'] for h in hist]); h_n = np.array([h['n_features'] for h in hist])
i_min = int(np.argmin(h_mae))
sd0 = hist[i_min]['inner_mae_std']
se_min = float(sd0 / np.sqrt(N_INNER_SPLITS - 1)) if np.isfinite(sd0) else 0.0
elig = np.where(h_mae <= h_mae[i_min] + se_min)[0]
picks = {'min': i_min, '1se': int(elig[np.argmin(h_n[elig])])}

rules = {}
for rule, i in picks.items():
    feats, params = list(hist[i]['features']), dict(hist[i]['params'])
    mdl = L.make_regressor(MODEL_NAME, **params).fit(X_s[feats].values, y)
    fit_pred = mdl.predict(X_s[feats].values)
    sc = StandardScaler().fit(X_s[feats])
    Z = sc.transform(X_s[feats])
    nn = NearestNeighbors(n_neighbors=AD_K + 1).fit(Z)
    loo = nn.kneighbors(Z)[0][:, 1:].mean(1)               # self excluded (first neighbour)
    thr = float(np.percentile(loo, AD_PERCENTILE))
    n_dup = int((nn.kneighbors(Z)[0][:, 1] == 0).sum())   # training compounds with an identical descriptor twin
    rules[rule] = {'model': mdl, 'features': feats, 'params': params, 'n_features': len(feats),
                   'inner_mae': float(h_mae[i]), 'inner_mae_std': float(hist[i]['inner_mae_std']),
                   'ad_scaler': sc, 'ad_nn': nn, 'ad_threshold': thr, 'ad_train_loo_distance': loo,
                   'ad_train_exact_twins': n_dup,
                   'train_fit_mae': mean_absolute_error(y, fit_pred), 'train_fit_r2': r2_score(y, fit_pred)}
    print(f'[{rule:>3}] {len(feats):3d} descriptors | inner MAE {h_mae[i]:.4f} | AD threshold {thr:.3f} '
          f'| resubstitution MAE {rules[rule]["train_fit_mae"]:.3f} (not a performance estimate)')
print(f'SE at minimum: {se_min:.4f}; primary rule: {SELECTION_RULE}')

cur.model_factory = None                                   # a lambda cannot be pickled
bundle = {
    'bundle_version': '4L-QSPR-1', 'created': datetime.now().isoformat(), 'config_file': CONFIG_FILE,
    'training_file': POOL_FILE, 'training_sheet': POOL_SHEET, 'training_sha256': sha,
    'id_column': ID_COLUMN, 'smiles_column': SMILES_COLUMN,
    'training_inchikeys': df[ID_COLUMN].tolist(), 'n_train': len(df),
    'training_y': y, 'training_meta': df[meta_cols].reset_index(drop=True),
    'target': TARGET, 'grouping_col': GROUP_COLUMN, 'descriptor_set': DESCRIPTOR_SET,
    'candidate_features': list(feature_cols), 'descriptor_source': {c: descriptor_source[c] for c in feature_cols},
    'screen_curator': cur, 'screen_selected_features': list(cur.selected_features_),
    'imputation_medians': dict(zip(cur.correlation_keep_, map(float, cur.imputer_.statistics_))),
    'rules': rules, 'primary_rule': SELECTION_RULE, 'se_at_min': se_min, 'pruning_history': hist,
    'config': dict(SCREEN_K=SCREEN_K, SCREEN=SCREEN, SCREEN_PARAMS=SCREEN_PARAMS,
                   MODEL_NAME=MODEL_NAME, N_INNER_SPLITS=N_INNER_SPLITS, N_TRIALS=N_TRIALS, MIN_FEATURES=MIN_FEATURES,
                   NSGA_POPULATION=NSGA_POPULATION, SEED=SEED, AD_K=AD_K, AD_PERCENTILE=AD_PERCENTILE),
    'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
                 'sklearn': sklearn.__version__, 'optuna': optuna.__version__,
                 'lightgbm': __import__('lightgbm').__version__},
}
joblib.dump(bundle, bundle_path)

with pd.ExcelWriter(out / 'L3_final_fit_summary.xlsx') as w:
    pd.DataFrame([{'rule': r, 'primary': r == SELECTION_RULE, 'n_features': b['n_features'], 'inner_mae': b['inner_mae'],
                   'inner_mae_std': b['inner_mae_std'], 'se_at_min': se_min, 'AD_threshold': b['ad_threshold'],
                   'train_exact_descriptor_twins': b['ad_train_exact_twins'],
                   'resubstitution_MAE': b['train_fit_mae'], 'resubstitution_R2': b['train_fit_r2'],
                   'features': ', '.join(b['features']), **b['params']} for r, b in rules.items()]
                 ).to_excel(w, sheet_name='final_models', index=False)
    pd.DataFrame([{k: (', '.join(v) if k == 'features' else v) for k, v in h.items() if k != 'params'} | h['params']
                  for h in hist]).to_excel(w, sheet_name='pruning_history', index=False)
    cur.report_.to_excel(w, sheet_name='screen_report', index=False)
    pd.DataFrame({'item': ['training_file', 'sha256', 'n_train', 'L1 groups', 'descriptor_set', 'candidates',
                           'after X-only filters', 'screen selected', 'seed'],
                  'value': [POOL_FILE, sha, len(df), len(gc), str(DESCRIPTOR_SET), len(feature_cols),
                            cur.n_after_filters_, len(cur.selected_features_), SEED]}).to_excel(w, sheet_name='info', index=False)
pickle.dump(trials, open(out / 'optuna_trials.pkl', 'wb'))
print(f'Saved {bundle_path}')

# ----------------------------- descriptor list for the external tables -----------------------------
needed = write_needed_descriptors(bundle, out / 'external_descriptors_needed.xlsx', pool_file=POOL_FILE)
print(f'=== L3 FINAL FIT END {datetime.now().isoformat()} - next: L4 ===')
sys.stdout = _stdout0
_logf.close()
