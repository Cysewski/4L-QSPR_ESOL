"""L2: target-free cleaning of the descriptor pool (the target is never used here).

Input : descriptor tables listed in SOURCES (e.g. COSMO-RS and PaDEL), joined on ID_COLUMN.
        The first table supplies SMILES_COLUMN, TARGET and the L1 GROUP_COLUMNS (or L1_MAPPING_FILE does).
        Descriptors of each table: the columns from FIRST_DESCRIPTOR to LAST_DESCRIPTOR, by name.
Steps : 1 drop descriptors with more than MAX_NA_FRACTION missing values (inf counts as missing)
        2 drop descriptors with variance <= VARIANCE_THRESHOLD (temporary mean imputation)
        3 convert to numeric (text -> missing)
        4 drop near-constant descriptors: sample variance < NEAR_CONSTANT_THRESHOLD
        5 drop correlated descriptors: |r| > CORRELATION_THRESHOLD, greedy in column order (earlier column kept)
Output: POOL_FILE, sheet POOL_SHEET   SMILES, ID, TARGET, GROUP_COLUMNS, descriptors (the L3 input)
                   sheet descriptor_source   descriptor -> source table
                   sheet L2_log      number of descriptors after each step
Every target-dependent choice (screen, pruning, tuning) belongs to L3.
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
globals().update(_cfg["L2"])
globals().update(OVERRIDES)

import warnings
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold

warnings.filterwarnings("ignore")


def basic_descriptor_cleaning(X, max_na_fraction=0.05):
    """Drop columns with > max_na_fraction missing values (inf counts as missing). Rows are never dropped."""
    X = X.replace([np.inf, -np.inf], np.nan)
    na_fraction = X.isna().mean()
    cols_keep = na_fraction[na_fraction <= max_na_fraction].index
    cols_dropped = na_fraction[na_fraction > max_na_fraction].index
    X_clean = X[cols_keep]

    print(f"Basic cleaning: Dropped {len(cols_dropped)} columns with >{max_na_fraction*100}% NaNs")
    print(f"  Shape: {X.shape} -> {X_clean.shape}")
    remaining_nans = X_clean.isna().sum().sum()
    if remaining_nans > 0:
        print(f"  {remaining_nans} NaN values remain")
    return X_clean


def remove_low_variance_features(X, threshold=1e-6):
    """Remove features with variance <= threshold (mean imputation only for the calculation)."""
    imputer = SimpleImputer(strategy='mean')
    X_imputed = pd.DataFrame(
        imputer.fit_transform(X),
        columns=X.columns,
        index=X.index
    )

    selector = VarianceThreshold(threshold=threshold)
    selector.fit(X_imputed)
    X_reduced = X.loc[:, selector.get_support()]  # original values, NaNs kept

    print(f"Low variance removal: Dropped {sum(~selector.get_support())} features")
    print(f"  Shape: {X.shape} -> {X_reduced.shape}")
    return X_reduced


def check_and_clean_numeric(X_df):
    """Convert to numeric, replacing non-convertible values and inf with NaN."""
    X_numeric = X_df.copy()
    for col in X_numeric.columns:
        X_numeric[col] = pd.to_numeric(X_numeric[col], errors='coerce')
    X_numeric = X_numeric.replace([np.inf, -np.inf], np.nan)

    new_nans = X_numeric.isna().sum().sum() - X_df.isna().sum().sum()
    if new_nans > 0:
        print(f"Numeric conversion: Introduced {new_nans} new NaN values")
    return X_numeric


def remove_constant_features(X_df, threshold=0.01):
    """Remove constant or near-constant features: sample variance < threshold (mean imputation only for the calculation)."""
    imputer = SimpleImputer(strategy='mean')
    X_imputed = pd.DataFrame(
        imputer.fit_transform(X_df),
        columns=X_df.columns,
        index=X_df.index
    )

    variances = X_imputed.var()
    constant_features = variances[variances == 0].index.tolist()
    low_var_features = variances[variances < threshold].index.tolist()

    features_to_remove = list(set(constant_features + low_var_features))
    X_filtered = X_df.drop(columns=features_to_remove)

    print(f"Constant removal: Dropped {len(features_to_remove)} features")
    print(f"  Shape: {X_df.shape} -> {X_filtered.shape}")
    return X_filtered


def remove_highly_correlated_features(df, threshold=0.95):
    """Remove features with |r| > threshold to an earlier kept feature (mean imputation only for the calculation)."""
    imputer = SimpleImputer(strategy='mean')
    df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns, index=df.index)

    corr_matrix = df_imputed.corr().abs()

    to_drop = set()
    columns = list(df.columns)

    for i in range(len(columns)):
        if columns[i] in to_drop:
            continue
        for j in range(i + 1, len(columns)):
            if columns[j] in to_drop:
                continue
            if corr_matrix.loc[columns[i], columns[j]] > threshold:
                to_drop.add(columns[j])

    to_drop = list(to_drop)
    df_corr_removed = df.drop(columns=to_drop)

    print(f"Correlation removal: Dropped {len(to_drop)} features (threshold={threshold})")
    print(f"  Shape: {df.shape} -> {df_corr_removed.shape}")
    return df_corr_removed


def read_table(file, sheet=""):
    if str(file).lower().endswith(".csv"):
        return pd.read_csv(file)
    return pd.read_excel(file, sheet_name=sheet if sheet else 0)


def descriptor_range(columns, first, last=""):
    """Column names from first to last (inclusive), by name; last = "" means up to the last column."""
    columns = list(columns)
    if first not in columns:
        raise KeyError(f"FIRST_DESCRIPTOR {first!r} is not a column of the table")
    i = columns.index(first)
    j = len(columns) - 1 if not last else columns.index(last)
    if j < i:
        raise ValueError(f"LAST_DESCRIPTOR {last!r} comes before FIRST_DESCRIPTOR {first!r}")
    return columns[i:j + 1]


# ----------------------------- read and join the descriptor tables -----------------------------
meta = [SMILES_COLUMN, ID_COLUMN, TARGET] + list(GROUP_COLUMNS)
tables, descriptor_source = [], {}
for k, s in enumerate(SOURCES):
    T_full = read_table(s["FILE"], s.get("SHEET", ""))
    if ID_COLUMN not in T_full.columns:
        raise KeyError(f"{s['NAME']}: no {ID_COLUMN} column")
    T_full[ID_COLUMN] = T_full[ID_COLUMN].astype(str).str.strip()
    if T_full[ID_COLUMN].duplicated().any():
        raise ValueError(f"{s['NAME']}: duplicate {ID_COLUMN} values")
    desc = descriptor_range(T_full.columns, s["FIRST_DESCRIPTOR"], s.get("LAST_DESCRIPTOR", ""))
    clash = [c for c in desc if c in meta or c in descriptor_source]
    if clash:
        raise ValueError(f"{s['NAME']}: descriptor names already used as metadata or by another table: {clash[:10]}")
    keep_meta = [c for c in meta if c in T_full.columns] if k == 0 else [ID_COLUMN]
    descriptor_source.update({c: s["NAME"] for c in desc})
    print(f"{s['NAME']}: {s['FILE']} - {len(T_full)} compounds, {len(desc)} descriptors ({desc[0]} ... {desc[-1]})")
    if k > 0 and SMILES_COLUMN in T_full.columns:      # same structures in every table?
        s1 = tables[0].set_index(ID_COLUMN)[SMILES_COLUMN]
        s2 = T_full.set_index(ID_COLUMN)[SMILES_COLUMN].reindex(s1.index)
        print(f"  SMILES differing from {SOURCES[0]['NAME']}: {int((s1 != s2).sum())}")
        print(pd.DataFrame({SOURCES[0]['NAME']: s1, s['NAME']: s2})[s1 != s2].head(10))
    tables.append(T_full[keep_meta + desc].copy())

XY_raw = tables[0]
for T in tables[1:]:
    XY_raw = pd.merge(XY_raw, T, on=ID_COLUMN, how='inner', validate='one_to_one')
print(f"Joined on {ID_COLUMN}: {len(XY_raw)} compounds")

if L1_MAPPING_FILE:
    M = read_table(L1_MAPPING_FILE)[[ID_COLUMN] + list(GROUP_COLUMNS)]
    M[ID_COLUMN] = M[ID_COLUMN].astype(str).str.strip()
    XY_raw = XY_raw.drop(columns=[c for c in GROUP_COLUMNS if c in XY_raw.columns]).merge(
        M, on=ID_COLUMN, how='left', validate='one_to_one')
    if XY_raw[list(GROUP_COLUMNS)].isna().any().any():
        raise ValueError(f"{int(XY_raw[GROUP_COLUMNS[0]].isna().sum())} compounds have no L1 group in {L1_MAPPING_FILE}")
missing_meta = [c for c in meta if c not in XY_raw.columns]
if missing_meta:
    raise KeyError(f"Metadata columns not found: {missing_meta}")

Y = XY_raw[TARGET].astype('float32')
feature_cols = list(descriptor_source)
XX = XY_raw[feature_cols]
print(f"   X:{XX.shape}, Y:{Y.shape}")

# ----------------------------- cleaning (X only) -----------------------------
log = [("input", XX.shape[1])]
df2 = basic_descriptor_cleaning(XX, max_na_fraction=MAX_NA_FRACTION)
log.append(("1 missing values", df2.shape[1]))
_text = [c for c in df2.columns if not pd.api.types.is_numeric_dtype(df2[c])]
if _text:
    raise TypeError(f"Text in descriptor columns (convert or empty these cells in the source tables): {_text[:10]}")
df2 = remove_low_variance_features(df2, threshold=VARIANCE_THRESHOLD)
log.append(("2 low variance", df2.shape[1]))
df2 = check_and_clean_numeric(df2)
log.append(("3 numeric", df2.shape[1]))
df2 = remove_constant_features(df2, threshold=NEAR_CONSTANT_THRESHOLD)
log.append(("4 near-constant", df2.shape[1]))
df2 = remove_highly_correlated_features(df2, threshold=CORRELATION_THRESHOLD)
log.append(("5 correlation", df2.shape[1]))

X_selected_df = df2
print(f"  NaN check: X={X_selected_df.isna().sum().sum()}, Y={Y.isna().sum()}")

# ----------------------------- L3 input table -----------------------------
df_l3 = pd.concat([XY_raw[meta].reset_index(drop=True), X_selected_df.reset_index(drop=True)], axis=1)
src = pd.DataFrame({"Descriptor": X_selected_df.columns,
                    "Source": [descriptor_source[c] for c in X_selected_df.columns]})
with pd.ExcelWriter(POOL_FILE) as writer:
    df_l3.to_excel(writer, sheet_name=POOL_SHEET, index=False)
    src.to_excel(writer, sheet_name="descriptor_source", index=False)
    pd.DataFrame(log, columns=["step", "descriptors"]).to_excel(writer, sheet_name="L2_log", index=False)
print(f"Saved: {POOL_FILE}")
print(f"Compounds: {len(df_l3)}; descriptors: {X_selected_df.shape[1]} ({src.Source.value_counts().to_dict()})")
print(pd.DataFrame(log, columns=["step", "descriptors"]).to_string(index=False))
