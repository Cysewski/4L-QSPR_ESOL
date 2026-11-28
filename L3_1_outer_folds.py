"""L3 step 0: outer folds shared by the nested CV, the baselines and every ablation.

Input : POOL_FILE (L2 output, sheet POOL_SHEET): ID_COLUMN, TARGET and the L1 GROUP_COLUMN are used.
Output: OUTER_FOLDS_FILE, one row per compound (same order as the pool) and one column per repeat
        (rep0, rep1, ...) holding the outer fold number (0..N_OUTER_SPLITS-1).

Only the L1 group labels and the target strata are used (no descriptors, no model).
A whole L1 group always goes to a single fold.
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

import numpy as np
import pandas as pd


def create_target_strata(y, max_bins=5):
    """Quantile strata of the target (same as dooit2_lib.create_target_strata)."""
    y = np.asarray(y)
    n_bins = min(max_bins, max(2, len(np.unique(y)) // 10))
    bins = np.unique(np.quantile(y, np.linspace(0, 1, n_bins + 1)))
    if len(bins) <= 2:
        return np.zeros(len(y), dtype=int)
    return np.digitize(y, bins[1:-1], right=True)


def randomized_sgkf_ids(y, groups, n_splits=5, seed=0, max_bins=5):
    """Stratified group K-fold with a random group order.

    Same greedy criterion as scikit-learn's StratifiedGroupKFold (each group goes to the fold
    that minimises the spread of per-stratum counts across folds; ties -> fewest samples),
    but groups are visited in random order instead of scikit-learn's deterministic sort,
    so different seeds give different partitions."""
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


df = pd.read_excel(POOL_FILE, sheet_name=POOL_SHEET)
folds = df[[ID_COLUMN, GROUP_COLUMN]].copy()
folds.insert(0, "row", range(len(df)))
for r in range(N_REPEATS):
    folds[f"rep{r}"] = randomized_sgkf_ids(df[TARGET].values, df[GROUP_COLUMN].values, N_OUTER_SPLITS,
                                           seed=r, max_bins=FOLD_MAX_BINS)
    print(f"rep{r}: fold sizes {np.bincount(folds[f'rep{r}']).tolist()}")
folds.to_csv(OUTER_FOLDS_FILE, index=False)
print("written:", OUTER_FOLDS_FILE)
