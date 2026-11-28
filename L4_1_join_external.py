"""L4 step 1: join the external descriptor tables into the reduced external table (EXTERNAL_TABLE).

Keeps ID_COLUMN + SMILES + EXTERNAL_CARRY_COLUMNS of the first table (if present, default ext_id, Name, TARGET)
+ exactly the descriptors of FINAL_DIR/external_descriptors_needed.xlsx (written by
L3_3_final_fit.py), in list order. Each descriptor is taken from the table of its source (EXTERNAL_SOURCES, NAME =
the L2 source name). Join on ID_COLUMN only, never by row position. Stops on duplicate IDs or missing columns.
Compounds absent from some table are listed (sheet missing_in_tables) and are NOT in the output; non-finite values
(e.g. PaDEL 'Infinity', text) become empty and are listed in sheet 'nonfinite'. SMILES comes from the first table.
Next: L4_3_check_external.py (must print PASS).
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


def read(f, sheet=None):
    if str(f).lower().endswith('.csv'):
        return pd.read_csv(f)
    return pd.read_excel(f, sheet_name=sheet if sheet else 0)


def join_external(need_f, sources, out_f, id_col="InChIKey", smiles_col="SMILES", carry=()):
    """sources: list of dicts NAME, FILE, SHEET; NAME matches the Source column of the needed list.
    carry: non-descriptor columns of the first table kept in the output when present (e.g. the measured target)."""
    need = pd.read_excel(need_f, sheet_name='needed')
    tables, ids = [], {}
    for k, s in enumerate(sources):
        name, cols = s['NAME'], need.loc[need.Source == s['NAME'], 'Descriptor'].tolist()
        T = read(s['FILE'], s.get('SHEET'))
        if id_col not in T.columns:
            raise KeyError(f'{name} table has no {id_col} column')
        T[id_col] = T[id_col].astype(str).str.strip().str.upper()
        dup = T[id_col][T[id_col].duplicated()].unique()
        if len(dup):
            raise ValueError(f'{name} table: {len(dup)} duplicate {id_col} values, e.g. {list(dup[:5])}')
        miss = [c for c in cols if c not in T.columns]
        if miss:
            raise KeyError(f'{name} table lacks {len(miss)} needed columns: {miss}')
        if k == 0 and smiles_col not in T.columns:
            raise KeyError(f'{name} table (first) has no {smiles_col} column')
        ids[name] = set(T[id_col])
        tables.append((name, T, cols))
        print(f'{name}: {len(T)} rows, {len(cols)} needed descriptors')
    unknown = sorted(set(need.Source) - {n for n, _, _ in tables})
    if unknown:
        raise KeyError(f'needed descriptors of sources without an external table: {unknown}')

    name0, T0, cols0 = tables[0]
    carry = [c for c in carry if c in T0.columns and c not in (id_col, smiles_col) and c not in need.Descriptor.tolist()]
    if carry:
        print(f'carried from {name0}: {carry}')
    E = T0[[id_col, smiles_col] + carry + cols0]
    for name, T, cols in tables[1:]:
        E = E.merge(T[[id_col] + cols], on=id_col, how='inner', validate='one_to_one')
        if smiles_col in T.columns:
            s = T.set_index(id_col)[smiles_col].reindex(E[id_col]).values
            diff = int((pd.Series(s).astype(str).values != E[smiles_col].astype(str).values).sum())
            print(f'SMILES differing between {name0} and {name}: {diff} (expected 0; check them if not)')
    every = set.union(*ids.values())
    missing = pd.DataFrame([{id_col: k, 'missing_in': ', '.join(n for n in ids if k not in ids[n])}
                            for k in sorted(every - set(E[id_col]))], columns=[id_col, 'missing_in'])
    print(f'joined {len(E)}; compounds absent from at least one table: {len(missing)}')

    E = E[[id_col, smiles_col] + carry + need.Descriptor.tolist()]
    raw = E[need.Descriptor.tolist()]
    X = raw.apply(pd.to_numeric, errors='coerce')
    X = X.where(np.isfinite(X), np.nan)
    bad = [(k, d, raw.at[i, d]) for d in X.columns for i, k in zip(E.index, E[id_col])
           if pd.isna(X.at[i, d]) and not pd.isna(raw.at[i, d])]
    empty = int(raw.isna().sum().sum())
    E[need.Descriptor.tolist()] = X
    with pd.ExcelWriter(out_f) as w:
        E.to_excel(w, sheet_name='external', index=False)
        pd.DataFrame(bad, columns=[id_col, 'Descriptor', 'original value']).to_excel(w, sheet_name='nonfinite', index=False)
        missing.to_excel(w, sheet_name='missing_in_tables', index=False)
    if len(missing):
        print(f'WARNING: {len(missing)} compounds are missing from at least one table and are NOT in the output')
    print(f'{len(E)} compounds x {len(need)} descriptors -> {out_f}; empty cells: {empty} originally, '
          f'{len(bad)} non-finite/text set to empty (sheet nonfinite)')
    return E


EXTERNAL_CARRY_COLUMNS = globals().get("EXTERNAL_CARRY_COLUMNS", ["ext_id", "Name", TARGET])
external_table = join_external(os.path.join(FINAL_DIR, 'external_descriptors_needed.xlsx'), EXTERNAL_SOURCES,
                               EXTERNAL_TABLE, id_col=ID_COLUMN, smiles_col=SMILES_COLUMN, carry=EXTERNAL_CARRY_COLUMNS)
