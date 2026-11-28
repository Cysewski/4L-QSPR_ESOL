"""L4 step 3: quality control of the external descriptor table before prediction (no model, no external target used).

Checks: required columns, duplicates, overlap with the training set, NaN/inf, row alignment (a correctly aligned
descriptor increases from one row to the next in about half of the steps; sorted or shifted columns do not), and
whether each descriptor behaves as in the training set (Spearman correlation with the heavy-atom count and with the
other model descriptors).
Output: QC_REPORT (sheet per_descriptor); variables passed, problems, qc_report. Prints PASS or FAIL.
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
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")


def check_external_table(pool_f, list_f, ext_f, rep_f, verbose=True,
                         pool_sheet='L3_input', id_col='InChIKey', smiles_col='SMILES'):
    """Returns (passed, problems, per-descriptor report)."""
    tr = pd.read_excel(pool_f, sheet_name=pool_sheet).rename(columns={id_col: 'InChIKey', smiles_col: 'SMILES'})
    need = pd.read_excel(list_f).Descriptor.tolist()          # first sheet ('needed')
    e = pd.read_excel(ext_f).rename(columns={id_col: 'InChIKey', smiles_col: 'SMILES'})   # first sheet ('external')
    smi = next(c for c in ('SMILES', 'SMILES_first_listed', 'canonical_SMILES') if c in e.columns)
    problems = []
    miss = [c for c in need if c not in e.columns]
    if miss:
        problems.append(f'missing columns: {miss}')
        if verbose:
            print('\n'.join(problems)); print('FAIL - fix before running the prediction')
        return False, problems, None
    if e.InChIKey.duplicated().any():
        problems.append('duplicate InChIKeys')
    if set(e.InChIKey.str.upper()) & set(tr.InChIKey.str.upper()) or set(e.InChIKey.str[:14]) & set(tr.InChIKey.str[:14]):
        problems.append('overlap with the training set')
    X = e[need].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    if X.isna().any().any():
        problems.append(f'{int(X.isna().sum().sum())} NaN/non-numeric cells in {int((X.isna().sum() > 0).sum())} columns')
    nh = lambda s: (lambda m: m.GetNumHeavyAtoms() if m else np.nan)(Chem.MolFromSmiles(s))
    tr = tr.assign(nh=tr.SMILES.map(nh)); e = e.assign(nh=e[smi].map(nh))
    Ct, Ce = tr[need].corr(method='spearman'), X.corr(method='spearman')
    rows = []
    for c in need:
        o = [x for x in need if x != c]
        rows.append(dict(descriptor=c, increase_fraction_ext=float((np.diff(X[c].values) >= 0).mean()),
                         increase_fraction_train=float((np.diff(tr[c].values) >= 0).mean()),
                         rho_heavy_atoms_train=tr[c].corr(tr.nh, method='spearman'),
                         rho_heavy_atoms_ext=X[c].corr(e.nh, method='spearman'),
                         profile_corr_train_vs_ext=float(np.corrcoef(Ct.loc[c, o], Ce.loc[c, o])[0, 1])))
    R = pd.DataFrame(rows)
    R['d_rho_heavy_atoms'] = (R.rho_heavy_atoms_ext - R.rho_heavy_atoms_train).abs()
    R['flag_sorted_or_shifted'] = (R.increase_fraction_ext > 0.65) | (R.increase_fraction_ext < 0.35)
    R['flag_behaviour'] = (R.d_rho_heavy_atoms > 0.4) | (R.profile_corr_train_vs_ext < 0.5)
    with pd.ExcelWriter(rep_f) as w:
        R.round(3).to_excel(w, sheet_name='per_descriptor', index=False)
    bad = R[R.flag_sorted_or_shifted | R.flag_behaviour]
    passed = not problems and not len(bad)
    if verbose:
        with pd.option_context('display.width', 220):
            print(f'{len(e)} compounds, {len(need)} descriptors. Table-level problems: {problems or "none"}')
            print('Flagged descriptors:\n' + (bad.round(2).to_string(index=False) if len(bad) else 'none'))
        print('PASS' if passed else 'FAIL - fix before running the prediction')
    return passed, problems, R


passed, problems, qc_report = check_external_table(POOL_FILE, os.path.join(FINAL_DIR, 'external_descriptors_needed.xlsx'),
                                                   EXTERNAL_TABLE, QC_REPORT, pool_sheet=POOL_SHEET,
                                                   id_col=ID_COLUMN, smiles_col=SMILES_COLUMN)
