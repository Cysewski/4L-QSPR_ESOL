"""L4 step 4: apply the stored final model ONCE to the external compounds. No fitting of any kind.

Input : FINAL_DIR/final_models.joblib (L3_3_final_fit.py)
        EXTERNAL_TABLE  ID_COLUMN + the model descriptors under the training names (L4_2_join_external.py)
        EXTERNAL_LIST   optional: reference values <TARGET>_median and metadata (L4_1_external_list.py);
                        EXTERNAL_LIST = "" (or absent): the measured TARGET column of EXTERNAL_TABLE is the reference
Rules : stop on any InChIKey or first-block overlap with the training set; exclude (never impute) compounds lacking
        more than MAX_MISSING_FRACTION of the model descriptors; impute the rest with the stored training medians
        (what the fitted screen does for the same columns).
Output: RESULTS_DIR/L4_external_predictions.xlsx  per compound, both rules, applicability domain, imputation counts
        RESULTS_DIR/L4_external_metrics.xlsx      all, inside/outside AD, no imputation, reliability class,
                                                  Tanimoto band, larger than any training molecule, TARGET_RANGE
        RESULTS_DIR/external_excluded.xlsx        compounds not predicted, with the reason
Run it once, after the external set is fixed; no setting is changed after the results are seen.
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
globals().update(_cfg["L4"])
globals().update(OVERRIDES)

import os
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

sys.path[:0] = [os.path.join(CODE_DIR, "L3_model"), CODE_DIR]
import dooit2_lib  # noqa: F401  (FoldwiseDescriptorCurator must be importable to load the stored model)

warnings.filterwarnings('ignore', message='X does not have valid feature names')


def predict_external(BUNDLE, EXTERNAL_FILE, EXTERNAL_LIST, RESULTS_DIR, MAX_MISSING_FRACTION=0.05, TARGET_RANGE=()):
    out = Path(RESULTS_DIR); out.mkdir(parents=True, exist_ok=True)
    B = joblib.load(BUNDLE)
    Y, ID = B['target'], B.get('id_column', 'InChIKey')
    started = datetime.now().isoformat(timespec='seconds')
    print(f'=== L4 PREDICT {started} bundle={BUNDLE} (trained on {B["n_train"]} compounds, '
          f'{B["descriptor_set"]}, training sha256 {B["training_sha256"][:12]}) ===')

    # ----------------------------- external table -----------------------------
    ext = pd.read_excel(EXTERNAL_FILE)                     # first sheet ('external')
    if ID not in ext.columns:
        raise KeyError(f'EXTERNAL_FILE needs an {ID} column')
    ext = ext.rename(columns={ID: 'InChIKey'})
    ext['InChIKey'] = ext['InChIKey'].astype(str).str.strip().str.upper()
    if ext['InChIKey'].duplicated().any():
        raise ValueError('Duplicate InChIKeys in EXTERNAL_FILE')
    n_in = len(ext)
    meta_known = ['n_records', 'n_sources', 'SD_of_distinct_values', 'reliability', 'heavy_atoms', 'MW',
                  'Tanimoto_to_nearest_training_compound', 'larger_than_any_training_molecule',
                  'same_2D_structure_as_another_entry']
    if not EXTERNAL_LIST:                                   # reference values in the external table itself
        if Y not in ext.columns:
            raise KeyError(f'EXTERNAL_LIST is not given and EXTERNAL_FILE has no {Y} column')
        ext[Y] = pd.to_numeric(ext[Y], errors='coerce')
        extra = [c for c in meta_known if c in ext.columns]
    else:
        ext, extra = _join_list(ext, EXTERNAL_LIST, Y)
    excluded = []
    nf = ext[Y].isna()
    if nf.all():
        raise ValueError(f'No reference {Y} value for any compound of EXTERNAL_FILE')
    if nf.any():
        excluded.append(ext.loc[nf, ['InChIKey']].assign(reason=f'no reference {Y} value'))
        ext = ext.loc[~nf].reset_index(drop=True)
    return _predict(B, ext, extra, excluded, n_in, Y, out, started, BUNDLE, EXTERNAL_FILE, MAX_MISSING_FRACTION, TARGET_RANGE)


def _join_list(ext, EXTERNAL_LIST, Y):
    lst = pd.read_csv(EXTERNAL_LIST)
    lst['InChIKey'] = lst['InChIKey'].astype(str).str.strip().str.upper()
    REF = f'{Y}_median'               # reference value column of EXTERNAL_LIST
    if REF not in lst.columns:
        raise KeyError(f'EXTERNAL_LIST has no column {REF}')
    lst = lst.rename(columns={'Tanimoto_to_nearest_ESOL_compound': 'Tanimoto_to_nearest_training_compound',   # lists written
                              'larger_than_any_ESOL_molecule': 'larger_than_any_training_molecule'})       # with ESOL names
    keep = [c for c in ['ext_id', 'InChIKey', 'canonical_SMILES', 'Name', REF, 'n_records', 'n_sources',
                        'SD_of_distinct_values', 'reliability', 'heavy_atoms', 'MW', 'Tanimoto_to_nearest_training_compound',
                        'larger_than_any_training_molecule', 'same_2D_structure_as_another_entry'] if c in lst.columns]
    extra = [c for c in keep if c not in ('ext_id', 'InChIKey', 'canonical_SMILES', 'Name', REF)]
    ext = ext.drop(columns=[c for c in ('SMILES', Y) + tuple(k for k in keep if k != 'InChIKey') if c in ext.columns]).merge(
        lst[keep].rename(columns={REF: Y, 'canonical_SMILES': 'SMILES'}), on='InChIKey', how='left')
    return ext, extra


def _predict(B, ext, extra, excluded, n_in, Y, out, started, BUNDLE, EXTERNAL_FILE, MAX_MISSING_FRACTION, TARGET_RANGE):

    tr = set(B['training_inchikeys']); tr14 = {k[:14] for k in tr}
    both, both14 = set(ext['InChIKey']) & tr, set(ext['InChIKey'].str[:14]) & tr14
    if both or both14:
        raise ValueError(f'External set overlaps the training set: {len(both)} identical InChIKeys, {len(both14)} first blocks')
    needed = []                      # descriptors used by the stored final models (union of the rules), in training column order
    for _b in B['rules'].values():
        needed += [f for f in _b['features'] if f not in needed]
    needed = [f for f in B.get('screen_selected_features', B.get('l2_selected_features')) if f in needed]   # 2nd key: models stored before 4L-QSPR-1
    medians = B['imputation_medians']
    missing_cols = [c for c in needed if c not in ext.columns]
    if missing_cols:
        raise KeyError(f'EXTERNAL_FILE lacks {len(missing_cols)} of the {len(needed)} model descriptors, e.g. {missing_cols[:10]}')
    print(f'Model descriptors required: {len(needed)} (rules: ' + ', '.join(f'{r} {b["n_features"]}' for r, b in B['rules'].items()) + ')')

    raw = ext[needed].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    frac = raw.isna().mean(axis=1)
    bad = frac > MAX_MISSING_FRACTION
    if bad.any():                     # e.g. a failed COSMOtherm run: never predicted from imputed values
        excluded.append(ext.loc[bad, ['InChIKey']].assign(reason=[f'{100 * f:.0f}% of model descriptors missing' for f in frac[bad]]))
        ext, raw = ext.loc[~bad].reset_index(drop=True), raw.loc[~bad].reset_index(drop=True)
    if excluded:
        excluded = pd.concat(excluded, ignore_index=True)
        excluded.to_excel(out / 'external_excluded.xlsx', index=False)
        print(f'Excluded: {len(excluded)}\n' + excluded['reason'].str.replace(r'^\d+% of', 'share of', regex=True).value_counts().to_string())
    if len(ext) == 0:
        raise ValueError('No external compound left after the exclusions')
    print(f'External compounds: {n_in} in file -> {len(ext)} predicted')

    # ----------------------------- prediction + AD -----------------------------
    Xl2 = pd.DataFrame({c: raw[c].fillna(medians[c]) for c in needed}, index=raw.index)   # training medians, model descriptors only
    res = ext[[c for c in ['ext_id', 'InChIKey', 'SMILES', 'Name', Y] + extra if c in ext.columns]].copy()
    res = res.rename(columns={Y: 'y_true'})
    for rule, b in B['rules'].items():
        f = b['features']
        res[f'y_pred_{rule}'] = b['model'].predict(Xl2[f].values)
        d = b['ad_nn'].kneighbors(b['ad_scaler'].transform(Xl2[f]), n_neighbors=B['config']['AD_K'])[0].mean(1)
        res[f'AD_distance_{rule}'] = d
        res[f'AD_threshold_{rule}'] = b['ad_threshold']
        res[f'in_AD_{rule}'] = d <= b['ad_threshold']
        res[f'n_imputed_descriptors_{rule}'] = raw[f].isna().sum(axis=1).to_numpy()
        res[f'residual_{rule}'] = res['y_true'] - res[f'y_pred_{rule}']
    res['y_pred'] = res[f'y_pred_{B["primary_rule"]}']


    def metrics(m, rule):
        s = res.loc[m]
        if len(s) == 0:
            return {'n': 0}
        e = s['y_true'] - s[f'y_pred_{rule}']
        sst = ((s['y_true'] - s['y_true'].mean()) ** 2).sum()
        return {'n': len(s), 'share_%': 100 * len(s) / len(res), 'MAE': e.abs().mean(), 'RMSE': np.sqrt((e ** 2).mean()),
                'R2': 1 - (e ** 2).sum() / sst if sst > 0 else np.nan, 'bias (mean residual)': e.mean(),
                'median |error|': e.abs().median(), '|error| <= 0.5': (e.abs() <= 0.5).mean(), '|error| <= 1.0': (e.abs() <= 1.0).mean()}


    rows = []
    allm = pd.Series(True, index=res.index)
    for rule in B['rules']:
        ina, noimp = res[f'in_AD_{rule}'], res[f'n_imputed_descriptors_{rule}'] == 0
        subsets = [('all predicted', allm), ('inside AD', ina), ('outside AD', ~ina),
                   ('no imputed model descriptor', noimp), ('inside AD and no imputation', ina & noimp)]
        if 'reliability' in res:
            subsets += [(f'reliability: {v}', res['reliability'] == v) for v in sorted(res['reliability'].dropna().unique())]
            subsets += [('reliability: single or consistent', res['reliability'] != 'inconsistent (SD>0.5)')]
        if 'Tanimoto_to_nearest_training_compound' in res:
            t = res['Tanimoto_to_nearest_training_compound']
            subsets += [('Tanimoto to training < 0.3', t < 0.3), ('Tanimoto 0.3-0.6', (t >= 0.3) & (t < 0.6)), ('Tanimoto >= 0.6', t >= 0.6)]
        if 'larger_than_any_training_molecule' in res:
            subsets += [('larger than any training molecule', res['larger_than_any_training_molecule'].astype(bool))]
        if len(TARGET_RANGE) == 2:
            lo, hi = TARGET_RANGE
            subsets += [(f'{lo:g} <= {Y} <= {hi:g}', res['y_true'].between(lo, hi))]
        for name, m in subsets:
            rows.append({'rule': rule, 'primary': rule == B['primary_rule'], 'subset': name, **metrics(m, rule)})
    met = pd.DataFrame(rows)

    info = pd.DataFrame({'item': ['bundle', 'training file', 'training sha256', 'n_train', 'descriptor set', 'external file',
                                  'compounds in external file', 'excluded', 'predicted', 'primary rule', 'predicted at'] +
                                 [f'{r}: n descriptors / AD threshold' for r in B['rules']],
                         'value': [BUNDLE, B['training_file'], B['training_sha256'], B['n_train'], B['descriptor_set'],
                                   EXTERNAL_FILE, n_in, n_in - len(res), len(res), B['primary_rule'], started] +
                                  [f'{b["n_features"]} / {b["ad_threshold"]:.3f}' for b in B['rules'].values()]})
    res.to_excel(out / 'L4_external_predictions.xlsx', index=False)
    with pd.ExcelWriter(out / 'L4_external_metrics.xlsx') as w:
        info.to_excel(w, sheet_name='info', index=False)
        met.to_excel(w, sheet_name='metrics', index=False)
    with pd.option_context('display.width', 200):
        print(met[met.subset.isin(['all predicted', 'inside AD', 'outside AD', 'no imputed model descriptor'])]
              [['rule', 'subset', 'n', 'share_%', 'MAE', 'RMSE', 'R2']].round(3).to_string(index=False))
    print(f'Saved to {out}/')
    return res, met, (excluded if len(excluded) else None)


EXTERNAL_LIST = globals().get("EXTERNAL_LIST", "")
predictions, metrics_table, excluded = predict_external(os.path.join(FINAL_DIR, 'final_models.joblib'), EXTERNAL_TABLE,
                                                        EXTERNAL_LIST, RESULTS_DIR, MAX_MISSING_FRACTION, TARGET_RANGE)
