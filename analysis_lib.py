"""Shared helpers of the analysis scripts (A3_*, A4_*, A5_*). No model fitting here."""
import numpy as np
import pandas as pd
from scipy import stats


def metrics(y, p):
    """MAE, RMSE, R2 (R2 against the mean of y)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = y - p
    sst = ((y - y.mean()) ** 2).sum()
    return dict(MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean()), R2=1 - (e ** 2).sum() / sst if sst > 0 else np.nan)


def run_dirs(cv_run_name, model_name, n_repeats):
    """Folders written by L3_2_nested_cv<r>.py."""
    return [f"{cv_run_name}_rep{r}_{model_name}" for r in range(n_repeats)]


def load_pool(pool_file, pool_sheet, meta):
    """L3 input table, descriptor names (all non-metadata columns) and descriptor -> source (L2 sheet 'descriptor_source')."""
    df = pd.read_excel(pool_file, sheet_name=pool_sheet)
    desc = [c for c in df.columns if c not in meta]
    xl = pd.ExcelFile(pool_file)
    if "descriptor_source" in xl.sheet_names:
        src = xl.parse("descriptor_source").set_index("Descriptor")["Source"].reindex(desc).fillna("unknown").to_dict()
    else:
        src = {c: "unknown" for c in desc}
    return df, desc, src


def morgan_fps(smiles, radius=2, n_bits=2048):
    """RDKit Morgan bit vectors; raises if a SMILES does not parse."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    bad = [s for s, m in zip(smiles, mols) if m is None]
    if bad:
        raise ValueError(f"{len(bad)} SMILES do not parse, e.g. {bad[:3]}")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    return mols, [gen.GetFingerprint(m) for m in mols]


def tanimoto_matrix(fps_a, fps_b=None):
    from rdkit import DataStructs
    fps_b = fps_a if fps_b is None else fps_b
    return np.array([DataStructs.BulkTanimotoSimilarity(f, fps_b) for f in fps_a])


def nadeau_bengio(d, ratio):
    """Mean paired difference and its 95% CI, corrected resampled t (Nadeau & Bengio 2003).
    d: per-fold differences (J = repeats x folds); ratio: n_test / n_train."""
    d = np.asarray(d, float)
    J = len(d)
    se = np.sqrt((1 / J + ratio) * d.var(ddof=1))
    t = stats.t.ppf(.975, J - 1)
    return d.mean(), d.mean() - t * se, d.mean() + t * se


def create_target_strata(y, max_bins=5):
    """Quantile strata of the target (same as dooit2_lib.create_target_strata)."""
    y = np.asarray(y)
    n_bins = min(max_bins, max(2, len(np.unique(y)) // 10))
    bins = np.unique(np.quantile(y, np.linspace(0, 1, n_bins + 1)))
    if len(bins) <= 2:
        return np.zeros(len(y), dtype=int)
    return np.digitize(y, bins[1:-1], right=True)


def randomized_sgkf_ids(y, groups, n_splits=5, seed=0, max_bins=5):
    """Stratified group K-fold with a random group order (same as L3_1_outer_folds.py)."""
    rng = np.random.RandomState(seed)
    strata = create_target_strata(y, max_bins)
    k = strata.max() + 1
    ug, ginv = np.unique(groups, return_inverse=True)
    cnt = np.zeros((len(ug), k), int)
    np.add.at(cnt, (ginv, strata), 1)
    tot = cnt.sum(0)
    fold_cnt = np.zeros((n_splits, k))
    g2f = np.empty(len(ug), int)
    for gi in rng.permutation(len(ug)):
        best, best_key = None, None
        for f in rng.permutation(n_splits):
            fold_cnt[f] += cnt[gi]
            key = (np.std(fold_cnt / tot, axis=0).mean(), fold_cnt[f].sum())
            fold_cnt[f] -= cnt[gi]
            if best_key is None or key < best_key:
                best, best_key = f, key
        fold_cnt[best] += cnt[gi]
        g2f[gi] = best
    return g2f[ginv]


def fold_indices(fold_ids, n_splits):
    """(train, test) index pairs from one column of fold labels."""
    fold_ids = np.asarray(fold_ids)
    return [(np.where(fold_ids != k)[0], np.where(fold_ids == k)[0]) for k in range(n_splits)]


def pooled_metrics(P, by):
    """Metrics of pooled predictions (columns y_true, y_pred) per group of `by`; adds n."""
    g = P.groupby(by)
    out = g.apply(lambda x: pd.Series(metrics(x.y_true, x.y_pred)), include_groups=False).reset_index()
    out["n"] = g.size().values
    return out
