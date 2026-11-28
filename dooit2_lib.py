"""DOOIT2 building blocks of layer L3 (4L-QSPR).

Used by L3_2_nested_cv.py (performance estimate), L3_3_final_fit.py (final model) and
L4_4_predict.py (needed to load a stored final model).

Module globals read by objective_sgkf and get_feature_importances_from_model;
set them from the calling script before use:
    RANDOM_STATE  seed of inner CV shuffling, Optuna and the regressor
    N_JOBS        threads of the regressor and of permutation importance
"""
import importlib
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import optuna
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import f_regression

try:
    from IPython.display import clear_output
except ImportError:
    def clear_output(wait=False):
        pass

RANDOM_STATE = 2000
N_JOBS = -1


class FoldwiseDescriptorCurator:
    """Step 1 of L3: descriptor screen fitted on one training partition, reused for its test rows.

    X-only filters (missingness > max_missing, variance <= low_variance, sample variance
    < near_constant, greedy |r| > corr_threshold in column order), median imputation,
    then the top-k descriptors by the screen score:
      screen="model"        importance (feature_importances_) of the regressor returned by
                            model_factory(), fitted on this partition (regressor-specific);
      screen="f_regression" univariate linear F statistic.
    Only the last step uses the target. The fitted object also imputes new rows
    (training medians), which is how the final model treats external compounds.
    """
    def __init__(self, max_missing=0.05, low_variance=1e-6,
                 near_constant=0.01, corr_threshold=0.95, k=100,
                 screen="f_regression", model_factory=None):
        self.max_missing = max_missing
        self.low_variance = low_variance
        self.near_constant = near_constant
        self.corr_threshold = corr_threshold
        self.k = k
        self.screen = screen
        self.model_factory = model_factory

    @staticmethod
    def _numeric(X):
        X = X.apply(pd.to_numeric, errors="coerce")
        return X.replace([np.inf, -np.inf], np.nan)

    def fit(self, X, y):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        if X.columns.duplicated().any():
            raise ValueError("Duplicate descriptor names in the input")
        self.input_columns_ = list(X.columns)
        if not self.input_columns_:
            raise ValueError("No descriptor columns in the input")
        y = np.asarray(y, dtype=float).reshape(-1)
        if len(y) != len(X) or not np.isfinite(y).all():
            raise ValueError("Target is misaligned or contains non-finite values")

        Xn = self._numeric(X)
        miss = Xn.isna().mean()
        self.missing_keep_ = miss[miss <= self.max_missing].index.tolist()
        if not self.missing_keep_:
            raise ValueError("Missingness filter removed every descriptor")
        Xn = Xn[self.missing_keep_]

        # Mean imputation is temporary and used only to calculate variances.
        mean_imp = SimpleImputer(strategy="mean")
        Xm = pd.DataFrame(mean_imp.fit_transform(Xn),
                          columns=self.missing_keep_, index=X.index)
        keep = Xm.columns[Xm.var(axis=0, ddof=0) > self.low_variance].tolist()
        Xm, Xn = Xm[keep], Xn[keep]
        if not keep:
            raise ValueError("Low-variance filter removed every descriptor")

        keep = Xm.columns[Xm.var(axis=0, ddof=1) >= self.near_constant].tolist()
        Xm, Xn = Xm[keep], Xn[keep]
        if not keep:
            raise ValueError("Near-constant filter removed every descriptor")

        corr = Xm.corr().abs()
        kept = []
        for col in Xm.columns:  # deterministic source-order pruning
            if all(corr.loc[col, prior] <= self.corr_threshold for prior in kept):
                kept.append(col)
        self.correlation_keep_ = kept
        if not kept:
            raise ValueError("Correlation filter removed every descriptor")

        self.imputer_ = SimpleImputer(strategy="median")
        Xi = pd.DataFrame(self.imputer_.fit_transform(Xn[kept]),
                          columns=kept, index=X.index)
        if self.screen == "f_regression":
            scores, _ = f_regression(Xi.to_numpy(), y)
        elif self.screen == "model":
            est = self.model_factory().fit(Xi.to_numpy(), y)
            if not hasattr(est, "feature_importances_"):
                raise ValueError("model screen requires an estimator with feature_importances_")
            scores = est.feature_importances_
        else:
            raise ValueError(f"Unknown screen: {self.screen}")
        scores = np.asarray(scores, dtype=float)
        scores[~np.isfinite(scores)] = -np.inf
        ranked = sorted(range(len(kept)), key=lambda i: (-scores[i], i))
        chosen = set(ranked[:min(self.k, len(ranked))])
        # selected descriptors are kept in input column order
        self.selected_features_ = [c for i, c in enumerate(kept) if i in chosen]
        if not self.selected_features_:
            raise ValueError("Screen selected no descriptors")
        self.report_ = pd.DataFrame({
            "Feature": kept, "Screen_score": scores, "Screen": self.screen,
            "Selected": [c in self.selected_features_ for c in kept],
        }).sort_values(["Selected", "Screen_score"], ascending=[False, False],
                       kind="mergesort").reset_index(drop=True)
        self.n_input_ = len(self.input_columns_)
        self.n_after_filters_ = len(kept)
        return self

    def transform(self, X):
        if not hasattr(self, "selected_features_"):
            raise RuntimeError("Call fit before transform")
        missing = [c for c in self.input_columns_ if c not in X.columns]
        if missing:
            raise ValueError(f"Input is missing columns: {missing[:10]}")
        Xn = self._numeric(X[self.input_columns_])
        Xi = pd.DataFrame(self.imputer_.transform(Xn[self.correlation_keep_]),
                          columns=self.correlation_keep_, index=X.index)
        return Xi[self.selected_features_].copy()


def create_target_strata(y, max_bins=5):
    """Quantile strata of a continuous target, for StratifiedGroupKFold."""
    y = np.asarray(y)

    n_unique = len(np.unique(y))
    n_bins = min(max_bins, max(2, n_unique // 10))

    try:
        bins = np.quantile(y, np.linspace(0, 1, n_bins + 1))
        bins = np.unique(bins)

        if len(bins) <= 2:
            return np.zeros(len(y), dtype=int)

        return np.digitize(y, bins[1:-1], right=True)

    except Exception:
        return pd.cut(y, n_bins, labels=False).astype(int).to_numpy()


def _lazy_import_estimator(module_name: str, class_name: str):
    """Import an estimator class only when it is used (optional packages)."""
    try:
        module = importlib.import_module(module_name)
    except ImportError as e:
        raise ImportError(
            f"{class_name} requires the '{module_name}' package.\n"
            f"Install it, for example:\n"
            f"  pip install {module_name}\n"
            f"or via conda-forge if available."
        ) from e

    try:
        return getattr(module, class_name)
    except AttributeError as e:
        raise ImportError(
            f"Could not find class '{class_name}' in module '{module_name}'."
        ) from e


def estimate_model_complexity(model, X_train):
    """Scalar complexity of a fitted model: the second Optuna objective.

    Normalised by roughly the largest model of the search space
    (e.g. LightGBM: n_estimators * num_leaves / 50000).
    """
    est = model
    # Pipeline: use the estimator step
    if hasattr(model, "named_steps"):
        est = model.named_steps.get("model", model)

    est_cls = est.__class__.__name__
    est_mod = est.__class__.__module__

    # --- NuSVR ---
    if est_cls == "NuSVR":
        if hasattr(est, "support_") and len(X_train) > 0:
            return len(est.support_) / len(X_train)
        return 0.0

    # --- RandomForest ---
    if est_cls == "RandomForestRegressor":
        if hasattr(est, "estimators_") and est.estimators_:
            depths = [t.tree_.max_depth for t in est.estimators_]
            # Handle edge case where depth might be None
            safe_depths = [d if d is not None else t.tree_.max_depth for d, t in zip(depths, est.estimators_)]
            avg_depth = float(np.mean(safe_depths))
            n_trees = len(est.estimators_)
            # Heuristic: Total depth accumulation
            # Normalized by approx max search (800 trees * 20 depth = 16000)
            return (n_trees * avg_depth) / 16000.0
        return 0.0

    # --- LightGBM ---
    if est_cls == "LGBMRegressor" and "lightgbm" in est_mod:
        params = est.get_params()
        n_estimators = params.get("n_estimators", 0)
        num_leaves = params.get("num_leaves", 31) # Default 31 if not set

        # Heuristic: Total decision capacity
        total_leaves = n_estimators * num_leaves

        # Normalize: Max search was 800 est * 63 leaves = 50,400
        return total_leaves / 50000.0

    # --- XGBoost ---
    if est_cls == "XGBRegressor" and "xgboost" in est_mod:
        params = est.get_params()
        n_estimators = params.get("n_estimators", 0)
        max_depth = params.get("max_depth", 6) # Default 6 if not set

        # Heuristic: Total depth capacity (linear scaling prevents explosion vs exponential)
        total_depth = n_estimators * max_depth

        # Normalize: Max search was 800 est * 10 depth = 8,000
        return total_depth / 8000.0

    # --- CatBoost ---
    if est_cls == "CatBoostRegressor" and "catboost" in est_mod:
        # CatBoost has tree_count_ after fitting; fallback to params
        n_trees = getattr(est, "tree_count_", est.get_params().get("n_estimators", 0))
        depth = est.get_params().get("depth", 6)

        # Heuristic: Similar to XGB
        total_depth = n_trees * depth

        # Normalize: Max search 800 * 10 = 8000
        return total_depth / 8000.0

    # --- MLP ---
    if est_cls == "MLPRegressor":
        if hasattr(est, "coefs_") and hasattr(est, "intercepts_"):
            n_params = sum(w.size for w in est.coefs_) + sum(b.size for b in est.intercepts_)
            return n_params / 1e4
        return 0.0

    # Fallback
    return 0.5


def make_regressor(model_name: str, **params):
    name = model_name.lower()

    # --- NuSVR ---
    if name == "nusvr":
        from sklearn.svm import NuSVR
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        base = NuSVR(**params)
        return Pipeline([("scaler", StandardScaler()), ("model", base)])

    # --- Random Forest ---
    elif name == "rf":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(**params)

    # --- MLP ---
    elif name == "mlp":
        from sklearn.neural_network import MLPRegressor
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        # Optuna parameter 'n_hidden' -> scikit-learn 'hidden_layer_sizes'
        if "n_hidden" in params:
            n_hidden_nodes = params.pop("n_hidden")
            params["hidden_layer_sizes"] = (n_hidden_nodes,) 

        base = MLPRegressor(**params)
        return Pipeline([("scaler", StandardScaler()), ("model", base)])

    # --- LightGBM ---
    elif name == "lgbm":
        LGBMRegressor = _lazy_import_estimator("lightgbm", "LGBMRegressor")
        return LGBMRegressor(**params)

    # --- XGBoost ---
    elif name == "xgb":
        XGBRegressor = _lazy_import_estimator("xgboost", "XGBRegressor")
        return XGBRegressor(**params)

    # --- CatBoost ---
    elif name == "cat":
        CatBoostRegressor = _lazy_import_estimator("catboost", "CatBoostRegressor")
        if "verbose" not in params:
            params["verbose"] = 0
        return CatBoostRegressor(**params)

    else:
        raise ValueError(f"Unknown model_name: {model_name}")


def objective_sgkf(trial,X_data,y_data,groups,strata,model_name,n_splits=5,):
    """Inner StratifiedGroupKFold CV of one Optuna trial.

    Returns (mean inner MAE, mean model complexity); (inf, inf) for a failed trial.
    """
    name = model_name.lower()
    # 1) search space per regressor
    if name == "nusvr":
        model_params = {
            "C": trial.suggest_float("C", 1e-2, 1e3, log=True),
            "nu": trial.suggest_float("nu", 0.1, 0.9),
            "kernel": "rbf",
            "gamma": trial.suggest_categorical("gamma", ["scale", "auto"]),
            "tol": 1e-4,
            "max_iter": 99_000_000,        }

    elif name == "rf":
        model_params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800),
            "max_depth": trial.suggest_int("max_depth", 3, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
            "random_state": RANDOM_STATE,
            "n_jobs": N_JOBS,        }

    elif name == "lgbm":
        model_params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "random_state": RANDOM_STATE,
            "verbosity": -1,
            "n_jobs": N_JOBS,        }

    elif name == "xgb":
        model_params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            "random_state": RANDOM_STATE,
            "n_jobs": N_JOBS,        }

    elif name == "cat":
        model_params = {
            "depth": trial.suggest_int("depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 800),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-3, 10, log=True),
            "random_state": RANDOM_STATE,
            "verbose": 0,        }

    elif name == "mlp":
        model_params = {
            "hidden_layer_sizes": (trial.suggest_int("n_hidden", 50, 200),),
            "activation": trial.suggest_categorical("activation", ["relu", "tanh"]),
            "alpha": trial.suggest_float("alpha", 1e-6, 1e-2, log=True),
            "learning_rate_init": trial.suggest_float(
                "learning_rate_init", 1e-4, 1e-2, log=True ),
            "max_iter": 2000,
            "random_state": RANDOM_STATE,}

    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    # 2) Convert to numpy
    X = X_data.values if hasattr(X_data, "values") else np.asarray(X_data)
    y = y_data.values if hasattr(y_data, "values") else np.asarray(y_data)
    g = groups.values if hasattr(groups, "values") else np.asarray(groups)
    s = strata.values if hasattr(strata, "values") else np.asarray(strata)

    # 3) CV setup
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    cv_maes = []
    cv_complexities = []
    cv_train_maes = []

    # for group diagnostics
    y_pred_all = np.full_like(y, fill_value=np.nan, dtype=float)

    # 4) Cross-validation loop
    for train_idx, test_idx in sgkf.split(X, s, g):

        X_train_fold = X[train_idx]
        X_test_fold = X[test_idx]

        y_train_fold = y[train_idx]
        y_test_fold = y[test_idx]

        model = make_regressor(model_name, **model_params)

        try:
            model.fit(X_train_fold, y_train_fold)

            y_pred_test = model.predict(X_test_fold)
            y_pred_train = model.predict(X_train_fold)

            # SAFETY CHECK 1: finite predictions
            if (
                not np.all(np.isfinite(y_pred_test))
                or not np.all(np.isfinite(y_pred_train))
            ):
                return float("inf"), float("inf")

            # optional clipping (stability)
            y_pred_test = np.clip(y_pred_test, -1e6, 1e6)
            y_pred_train = np.clip(y_pred_train, -1e6, 1e6)

        except Exception:
            return float("inf"), float("inf")

        # store predictions safely
        y_pred_all[test_idx] = y_pred_test

        # metrics
        mae_test = mean_absolute_error(y_test_fold, y_pred_test)
        mae_train = mean_absolute_error(y_train_fold, y_pred_train)

        complexity_fold = estimate_model_complexity(model, X_train_fold)

        cv_maes.append(mae_test)
        cv_complexities.append(complexity_fold)
        cv_train_maes.append(mae_train)

    # 5) Aggregate metrics
    mean_mae = float(np.mean(cv_maes))
    mean_complexity = float(np.mean(cv_complexities))
    mean_train_mae = float(np.mean(cv_train_maes))

    trial.set_user_attr("mae_std", float(np.std(cv_maes)))
    trial.set_user_attr("mae_train", mean_train_mae)
    trial.set_user_attr("generalization_gap", -float(mean_train_mae - mean_mae))

    # 6) SAFETY CHECK 2: ensure full prediction vector valid
    if not np.all(np.isfinite(y_pred_all)):
        return float("inf"), float("inf")

    # 7) Group-level diagnostics (SAFE)
    unique_groups = np.unique(g)
    group_maes = []

    for grp in unique_groups:
        mask = (g == grp)
        if np.any(mask):
            y_true_grp = y[mask]
            y_pred_grp = y_pred_all[mask]

            # SAFETY CHECK 3: per-group validation
            if not np.all(np.isfinite(y_pred_grp)):
                return float("inf"), float("inf")

            group_mae = mean_absolute_error(y_true_grp, y_pred_grp)
            group_maes.append(group_mae)

    if group_maes:
        group_maes = np.asarray(group_maes, dtype=float)
        trial.set_user_attr("worst_group_mae", float(np.max(group_maes)))
        trial.set_user_attr("group_mae_std", float(np.std(group_maes)))
        trial.set_user_attr("mean_group_mae", float(np.mean(group_maes)))

    # 8) Return dual objective
    return mean_mae, mean_complexity


def get_feature_importances_from_model(champion_model,X_data,y_data,groups,strata,n_splits=4):
    """Descriptor importance used to choose the descriptor pruned next.

    Tree models: native importance of one fit on the data given (the outer-training set).
    Other regressors (NuSVR, MLP): permutation importance on StratifiedGroupKFold folds.
    Returns a DataFrame sorted by Importance_Mean, ASCENDING (least important first).
    """

    print(" Calculating feature importance with fitted model...")

    # --- prepare data ---
    X = X_data.values if hasattr(X_data, "values") else np.asarray(X_data)
    y = np.asarray(y_data)
    g = np.asarray(groups)
    s = np.asarray(strata)

    feature_names = list(X_data.columns)

    # --- unwrap pipeline ---
    def _unwrap(model):
        if hasattr(model, "named_steps"):
            return model.named_steps.get("model", model)
        return model

    base_est = _unwrap(champion_model)
    est_name = base_est.__class__.__name__

    # tree models: native importance, one fit on all rows given
    if (hasattr(base_est, "feature_importances_") or est_name in ["LGBMRegressor", "XGBRegressor", "RandomForestRegressor", "CatBoostRegressor"]):
        model = clone(champion_model)
        model.fit(X, y)
        est = _unwrap(model)
        if est.__class__.__name__ == "CatBoostRegressor":
            importances = est.get_feature_importance()
        else:
            importances = est.feature_importances_
        importance_df = pd.DataFrame({ "Feature_Name": feature_names, "Importance_Mean": importances, "Importance_STD": np.zeros_like(importances)})
    # other regressors: permutation importance on StratifiedGroupKFold folds
    else:
        sgkf = StratifiedGroupKFold(n_splits=n_splits,shuffle=True,random_state=RANDOM_STATE)
        importance_matrix = []
        for fold_idx, (train_idx, test_idx) in enumerate(sgkf.split(X, s, g), 1):
            print(f"   Fold {fold_idx}/{n_splits}...")
            X_train = X[train_idx]
            X_test = X[test_idx]
            y_train = y[train_idx]
            y_test = y[test_idx]
            model = clone(champion_model)
            model.fit(X_train, y_train)
            perm = permutation_importance(model,X_test,y_test,n_repeats=5,random_state=RANDOM_STATE,n_jobs=N_JOBS)
            importance_matrix.append(perm.importances_mean)
        importance_matrix = np.array(importance_matrix)
        importance_df = pd.DataFrame({
            "Feature_Name": feature_names,
            "Importance_Mean": importance_matrix.mean(axis=0),
            "Importance_STD": importance_matrix.std(axis=0),        })
    # ascending: the least important descriptor is in the first row (pruned next)
    importance_df = ( importance_df.sort_values("Importance_Mean", ascending=True).reset_index(drop=True))
    print(" Feature importance calculated. Top feature:",importance_df.iloc[-1]["Feature_Name"])

    return importance_df


def doo_it_procedure_sgkf_nested_pruning(df, feature_cols, target_col, model_name, group_col, min_features=5, n_outer_splits=5, n_inner_splits=4,
                                         n_trials=40, random_state=42,checkpoint_file="dooit2_checkpoint.pkl",
                                         outer_fold_ids=None, selection_rule="1se", nsga_population=10,
                                         screen_k=100, screen="model", screen_params=None,):
    """Nested DOOIT2 run over the outer folds (layer L3).

    For each outer fold, on the outer-training set only:
      step 1  descriptor screen (FoldwiseDescriptorCurator, top screen_k)
      step 2  pruning loop: Optuna NSGA-II (MAE, complexity) on inner StratifiedGroupKFold
              (groups = group_col), refit, remove the least important descriptor, until min_features
      step 3  pruning level chosen by the lowest inner MAE ('min') and by the one-SE rule ('1se');
              both models are refitted on the outer-training set and scored once on the outer test fold.
    outer_fold_ids: one fold label (0..n_outer_splits-1) per row; None = StratifiedGroupKFold.
    Every finished fold is appended to checkpoint_file; a rerun skips completed folds.
    """
    np.random.seed(random_state)
    Path(checkpoint_file).parent.mkdir(parents=True, exist_ok=True)

    checkpoint_path = Path(checkpoint_file)
    if checkpoint_path.exists():
        print("Loading checkpoint:", checkpoint_file)
        with open(checkpoint_path, "rb") as f:
            all_results = pickle.load(f)
    else:
        all_results = []
    completed_folds = {res["fold"] for res in all_results}

    print("Checkpoint file:", checkpoint_file)
    print("Existing folds:", completed_folds)

    # L1 groups: never split between training and test, in the outer and in the inner CV
    groups_outer = df[group_col].values

    X_full      = df[feature_cols]
    y_full      = df[target_col].values
    strata_full = create_target_strata(y_full)

    outer_cv = StratifiedGroupKFold(n_splits=n_outer_splits, shuffle=True, random_state=random_state)

    print("\nDOOIT2 Nested SGKF + Logging")
    print("Outer groups:", len(np.unique(groups_outer)))

    # outer folds
    if outer_fold_ids is None:
        outer_splits = list(outer_cv.split(X_full, strata_full, groups_outer))
    else:
        outer_fold_ids = np.asarray(outer_fold_ids)
        if len(outer_fold_ids) != len(df):
            raise ValueError("outer_fold_ids length does not match the data")
        if sorted(np.unique(outer_fold_ids)) != list(range(n_outer_splits)):
            raise ValueError("outer_fold_ids must contain exactly the labels 0..n_outer_splits-1")
        if (pd.Series(outer_fold_ids).groupby(groups_outer).nunique() > 1).any():
            raise ValueError("An L1 group is split across outer folds")
        outer_splits = [(np.where(outer_fold_ids != k)[0], np.where(outer_fold_ids == k)[0])
                        for k in range(n_outer_splits)]
    print("Outer test sizes:", [len(te) for _, te in outer_splits])

    for fold_idx, (train_idx, test_idx) in enumerate(outer_splits):
        clear_output(wait=True)
        if fold_idx in completed_folds:
            print(f"Skipping completed fold {fold_idx}")
            continue

        df_train = df.iloc[train_idx].copy()
        df_test  = df.iloc[test_idx].copy()

        y_train = df_train[target_col].values
        y_test  = df_test[target_col].values

        # the inner CV uses the same L1 grouping as the outer CV
        groups_inner = df_train[group_col].values

        strata_inner = create_target_strata(y_train)

        # step 1: descriptor screen, fitted on this outer-training set only
        screen_curator = FoldwiseDescriptorCurator(
            k=screen_k, screen=screen,
            model_factory=lambda: make_regressor(model_name, random_state=random_state,
                                                 **screen_params[model_name.lower()]),
        ).fit(
            df_train[feature_cols], y_train
        )
        X_train_s = screen_curator.transform(df_train[feature_cols])
        X_test_s = screen_curator.transform(df_test[feature_cols])
        current_features = screen_curator.selected_features_.copy()
        print(
            f"  Screen: {screen_curator.n_input_} input descriptors -> "
            f"{screen_curator.n_after_filters_} after X-only filters -> "
            f"{len(current_features)} after fold-local top-{screen_k} {screen} screen"
        )

        # every choice inside the pruning loop uses the inner CV only
        best_inner_mae   = np.inf   # selection criterion (inner only)
        best_feature_set = None
        best_params_saved = None
        previous_best_params = None

        pruning_history = []
        optuna_history  = []
        importance_df = pd.DataFrame()

        # step 2: pruning loop
        while len(current_features) >= min_features:

            print(f"\n=== OUTER FOLD {fold_idx + 1}/{n_outer_splits} ===")
            print("  Feature count:", len(current_features))

            X_train = X_train_s[current_features]

            # Optuna study (inner CV)
            def objective(trial):
                return objective_sgkf(trial=trial, X_data=X_train, y_data=y_train,groups=groups_inner, strata=strata_inner,model_name=model_name, n_splits=n_inner_splits,)

            sampler = optuna.samplers.NSGAIISampler(population_size=nsga_population,
                                                    seed=random_state + len(pruning_history))
            study   = optuna.create_study(directions=["minimize", "minimize"], sampler=sampler)
            if previous_best_params is not None:
                study.enqueue_trial(previous_best_params)

            study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
            optuna_history.append(study.trials_dataframe())

            best_trial = min(study.best_trials, key=lambda t: t.values[0])
            best_params = best_trial.params
            previous_best_params = best_trial.params
            inner_mae   = best_trial.values[0]
            complexity  = best_trial.values[1]
            inner_mae_std = float(best_trial.user_attrs.get("mae_std", np.nan))  # population SD over inner folds

            print("    Best inner MAE:", inner_mae)

            if inner_mae < best_inner_mae:
                best_inner_mae    = inner_mae
                best_feature_set  = list(current_features)
                best_params_saved = best_params

            # fit on the outer-training set with the inner-selected parameters;
            # used only for the importance that decides the next pruned descriptor
            model = make_regressor(model_name, **best_params)
            model.fit(X_train.values, y_train)

            pruning_history.append({
                "n_features" : len(current_features),
                "features"   : list(current_features),
                "inner_mae"  : inner_mae,           # drives selection
                "inner_mae_std": inner_mae_std,
                "complexity" : complexity,
                "params"     : best_params,
            })

            if len(current_features) == min_features:
                break

            importance_df = get_feature_importances_from_model(
                champion_model=model,
                X_data=X_train, y_data=y_train,
                groups=groups_inner, strata=strata_inner,
                n_splits=n_inner_splits,
            )

            feature_to_remove = importance_df.iloc[0]["Feature_Name"]
            print("    Pruning:", feature_to_remove)
            current_features.remove(feature_to_remove)

        # step 3: pruning level chosen on the inner CV only
        # 'min': lowest inner MAE.  '1se': smallest descriptor set whose inner MAE is within
        # one standard error (over the inner folds) of that minimum.
        # Both models are fitted on the outer-training set and scored once on the outer test fold.
        hist_mae = np.array([h["inner_mae"] for h in pruning_history], dtype=float)
        hist_n   = np.array([h["n_features"] for h in pruning_history])
        i_min = int(np.argmin(hist_mae))                       # first (largest) set at the minimum
        sd0 = pruning_history[i_min]["inner_mae_std"]
        se_min = float(sd0 / np.sqrt(n_inner_splits - 1)) if np.isfinite(sd0) else 0.0
        eligible = np.where(hist_mae <= hist_mae[i_min] + se_min)[0]
        i_1se = int(eligible[np.argmin(hist_n[eligible])])
        picks = {"min": i_min, "1se": i_1se}

        by_rule = {}
        for rule, i_pick in picks.items():
            feats = list(pruning_history[i_pick]["features"])
            params = dict(pruning_history[i_pick]["params"])
            mdl = make_regressor(model_name, **params)
            mdl.fit(X_train_s[feats].values, y_train)
            pred = mdl.predict(X_test_s[feats].values)
            shap_vals = None
            try:   # exact TreeSHAP contributions from LightGBM (last column = expected value)
                est = mdl.named_steps["model"] if hasattr(mdl, "named_steps") else mdl
                if est.__class__.__name__ == "LGBMRegressor":
                    shap_vals = est.predict(X_test_s[feats].values, pred_contrib=True)
            except Exception as exc:
                print("    SHAP not available:", exc)
            by_rule[rule] = {
                "n_features": len(feats), "features": feats, "params": params,
                "inner_mae": float(hist_mae[i_pick]),
                "outer_mae": mean_absolute_error(y_test, pred),
                "outer_rmse": float(np.sqrt(np.mean((y_test - pred) ** 2))),
                "outer_r2": r2_score(y_test, pred),
                "y_pred": pred, "shap_values": shap_vals,
            }
            print(f"    [{rule:>3}] {len(feats):3d} descriptors | inner MAE {hist_mae[i_pick]:.4f} | "
                  f"outer MAE {by_rule[rule]['outer_mae']:.4f}  RMSE {by_rule[rule]['outer_rmse']:.4f}  "
                  f"R2 {by_rule[rule]['outer_r2']:.4f}")

        primary = by_rule[selection_rule]
        best_feature_set, best_params_saved = primary["features"], primary["params"]
        best_inner_mae, best_predictions = primary["inner_mae"], primary["y_pred"]
        best_outer_mae, best_outer_r2 = primary["outer_mae"], primary["outer_r2"]

        print(f"\n--- Fold {fold_idx + 1} Final Result (primary rule: {selection_rule}; SE at minimum = {se_min:.4f}) ---")
        print(f"    Selected features ({len(best_feature_set)}): {best_feature_set}")
        print(f"    Final Outer MAE : {best_outer_mae:.4f}")
        print(f"    Final Outer R²  : {best_outer_r2:.4f}")

        # save fold results
        fold_results = {
            "fold"          : fold_idx,
            "selection_rule": selection_rule,
            "se_at_min"     : se_min,
            "by_rule"       : by_rule,
            "best_outer_mae": best_outer_mae,
            "best_outer_r2" : best_outer_r2,
            "best_inner_mae": best_inner_mae,
            "best_features" : best_feature_set,
            "screen_selected_features": screen_curator.selected_features_.copy(),
            "screen_report": screen_curator.report_.copy(),
            "best_params"   : best_params_saved,
            "pruning_history": pruning_history,
            "optuna_trials" : optuna_history,
            "predictions"   : {
                "y_true"  : y_test,
                "y_pred"  : best_predictions,
                "indices" : test_idx,
            },
            "groups": groups_outer[test_idx],
            "final_importance": importance_df,
        }

        all_results.append(fold_results)
        with open(checkpoint_path, "wb") as f:
            pickle.dump(all_results, f)
        print("Checkpoint saved:", checkpoint_file)

    print("\nDOOIT2 run completed.")
    return all_results


def DOOIT2_Summary_Plot(parity_df,feature_stability_df,pruning_df,output_dir):
    """Parity, residuals, descriptor selection frequency, pruning curve -> fig1_summary.png"""

    fig, axes = plt.subplots(2, 2, figsize=(12,10))
    # 1. Parity Plot
    ax = axes[0,0]
    ax.scatter(parity_df["y_true"], parity_df["y_pred"], alpha=0.6)

    min_val = min(parity_df["y_true"].min(), parity_df["y_pred"].min())
    max_val = max(parity_df["y_true"].max(), parity_df["y_pred"].max())

    ax.plot([min_val, max_val], [min_val, max_val], linestyle="--")

    ax.set_xlabel("Experimental log(x)")
    ax.set_ylabel("Predicted log(x)")
    ax.set_title("Parity Plot")

    # 2. Residual Distribution
    ax = axes[0,1]
    residuals = parity_df["residual"]
    ax.hist(residuals, bins=30)
    ax.set_xlabel("Residual (y_true − y_pred)")
    ax.set_ylabel("Frequency")
    ax.set_title("Residual Distribution")

    # 3. Feature Stability

    ax = axes[1,0]

    df_plot = feature_stability_df.sort_values("selection_frequency",ascending=True)

    ax.barh(df_plot["feature"],df_plot["selection_frequency"])

    ax.set_xlabel("Selection Frequency")
    ax.set_title("Feature Stability Across Folds")

    # 4. Pruning Curve

    ax = axes[1,1]

    mean_curve = pruning_df.groupby("n_features")["inner_mae"].mean()
    std_curve = pruning_df.groupby("n_features")["inner_mae"].std()

    ax.errorbar(mean_curve.index,mean_curve.values,yerr=std_curve.values,marker="o")
    ax.invert_xaxis()
    ax.set_xlabel("Number of Features")
    ax.set_ylabel("Inner MAE (conditional on the fold screen)")
    ax.set_title("Pruning Curve: Inner Selection Criterion")

    plt.tight_layout()

    plt.savefig(f"{output_dir}/fig1_summary.png", dpi=300, bbox_inches="tight")



def Plot_Pareto_Front(results,output_dir):
    """All Optuna trials (MAE vs complexity) and their Pareto front -> fig2b_Pareto.png"""

    pareto_rows = []
    for fold in results:
        for trials_df in fold["optuna_trials"]:
            for _, row in trials_df.iterrows():
                pareto_rows.append({"mae": row["values_0"],"complexity": row["values_1"],"fold": fold["fold"]})

    pareto_df = pd.DataFrame(pareto_rows)
    pareto_sorted = pareto_df.sort_values("complexity")

    pareto_front = []
    best_mae = np.inf
    for _, row in pareto_sorted.iterrows():
        if row["mae"] < best_mae:
            pareto_front.append(row)
            best_mae = row["mae"]

    pareto_front = pd.DataFrame(pareto_front)
    plt.figure(figsize=(7,6))

    plt.scatter(pareto_df["complexity"], pareto_df["mae"], alpha=0.3)
    plt.plot(pareto_front["complexity"],pareto_front["mae"],marker="o")
    plt.xlabel("Model Complexity")
    plt.ylabel("MAE")
    plt.title("Pareto Front of Dual-Objective Optimization")
    plt.savefig(f"{output_dir}/fig2b_Pareto.png", dpi=300, bbox_inches="tight")

