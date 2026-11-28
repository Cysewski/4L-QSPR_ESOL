"""L1: endpoint-independent structural grouping (L1B, deterministic hybrid fingerprint + RDKit8 hierarchy).

Input : DATASET_FILE, the reference universe (columns SMILES and InChIKey; optional SUBSET_COLUMN filter).
Method: hybrid distance = FP_DISTANCE_WEIGHT x Tanimoto distance (Morgan, RADIUS, N_BITS)
        + (1 - FP_DISTANCE_WEIGHT) x cosine distance of 8 standardized RDKit descriptors;
        MaxMin landmarks (N_COARSE_CLUSTERS) -> coarse groups; capacity-constrained fine partition
        (MIN_GROUP_SIZE..MAX_GROUP_SIZE); average-linkage HAC on the landmarks -> hier_level_<n> for HIERARCHY_LEVELS.
        Every choice is identity-ordered (InChIKey) and deterministic; no endpoint value is used.
Output: OUT_DIR/L1_<version>_hierarchical_mapping.xlsx (one row per compound: input columns + super_group,
        fine_group, hier_level_*), RDKit8 scaler, determinism audit with partition hashes, run signature,
        projection figure.
Run from a fresh kernel: the thread settings below must precede the NumPy import.
"""
import gc
gc.collect()

# single-threaded numerical libraries (deterministic reductions); must precede the NumPy import
import os
import glob
for _var in (
    'OMP_NUM_THREADS',
    'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS',
    'VECLIB_MAXIMUM_THREADS',
    'NUMEXPR_NUM_THREADS',
):
    os.environ[_var] = '1'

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
globals().update(_cfg["L1"])
globals().update(OVERRIDES)

import time
import logging
import hashlib
import json
from typing import List, Tuple, Optional, Dict, Sequence

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import rdkit
from rdkit import RDLogger, Chem
from rdkit.Chem import DataStructs, rdMolDescriptors, Descriptors, Crippen
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
import warnings
RDLogger.DisableLog('rdApp.*')
warnings.filterwarnings('ignore')

import scipy
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, fcluster
from joblib import Parallel, delayed
import joblib
import psutil

CODE_VERSION = 'v55'
L1_VARIANT = 'L1B'
CACHE_VERSION = f'{CODE_VERSION}_{L1_VARIANT}'

RDKIT8_DISTANCE_WEIGHT = 1.0 - FP_DISTANCE_WEIGHT
RDKIT8_DISTANCE_METRIC = 'cosine'
RDKIT8_DESCRIPTOR_NAMES = [
    'NumHBD',
    'NumHBA',
    'TPSA',
    'NumRotatableBonds',
    'NumAromaticRings',
    'FractionCSP3',
    'MolWt',
    'MolLogP',
]

OUT_PREFIX = f'L1_{CACHE_VERSION}'
CKPT_DIR = OUT_DIR
CKPT_FEATURES = os.path.join(CKPT_DIR, f'L1_features_{CACHE_VERSION}.pkl')
LEGACY_FEATURE_CACHE_GLOBS = list(EXTRA_FEATURE_CACHES)

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

# no duplicated handlers when the script is rerun in the same kernel
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)s  %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(OUT_DIR, f'{OUT_PREFIX}.log'), mode='w', encoding='utf-8'),
        logging.StreamHandler(),
    ]
)
log = logging.getLogger('L1B')

if not np.isclose(FP_DISTANCE_WEIGHT + RDKIT8_DISTANCE_WEIGHT, 1.0):
    raise ValueError('Hybrid distance weights must sum to 1.0')

log.info('Initialized %s | code=%s | representation=MorganFingerprintPlusRDKit8', L1_VARIANT, CODE_VERSION)
log.info('Hybrid weights: FP=%.2f RDKit8=%.2f | RDKit8 metric=%s',
         FP_DISTANCE_WEIGHT, RDKIT8_DISTANCE_WEIGHT, RDKIT8_DISTANCE_METRIC)
log.info('Deterministic mode: stable InChIKey ordering, identity tie-breaks, float64 distances, single-thread reductions')


# ----------------------------- deterministic hybrid feature extraction -----------------------------
def fp_int(fp: np.ndarray) -> np.ndarray:
    """Convert uint8 fingerprint array to int32 for exact, safe dot products."""
    return np.asarray(fp, dtype=np.int32)


def array_sha256(arr: np.ndarray) -> str:
    """Hash array shape, dtype and contiguous byte content."""
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(a.shape).encode('utf-8'))
    h.update(str(a.dtype).encode('utf-8'))
    h.update(a.tobytes(order='C'))
    return h.hexdigest()


def text_sequence_sha256(values: Sequence[str]) -> str:
    h = hashlib.sha256()
    for value in values:
        encoded = str(value).encode('utf-8')
        h.update(len(encoded).to_bytes(8, byteorder='little', signed=False))
        h.update(encoded)
    return h.hexdigest()


def calculate_input_signature(stable_ids: Sequence[str], smiles_list: Sequence[str]) -> str:
    """Hash molecular identities and SMILES in the deterministic internal order."""
    if len(stable_ids) != len(smiles_list):
        raise ValueError('stable_ids and smiles_list must have equal length')
    h = hashlib.sha256()
    for stable_id, smiles in zip(stable_ids, smiles_list):
        record = f'{str(stable_id).strip()}\t{str(smiles).strip()}\n'.encode('utf-8')
        h.update(record)
    return h.hexdigest()


def canonical_partition_hash(stable_ids: Sequence[str], labels: np.ndarray) -> str:
    """Partition hash invariant to arbitrary integer label names and row order."""
    ids = np.asarray(stable_ids, dtype=str)
    labels = np.asarray(labels)
    if len(ids) != len(labels):
        raise ValueError('stable_ids and labels must have equal length')

    groups = []
    for label in np.unique(labels):
        members = tuple(sorted(ids[labels == label].tolist()))
        groups.append(members)
    groups.sort()
    payload = json.dumps(groups, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def canonicalize_labels(stable_ids: Sequence[str], labels: np.ndarray, start: int = 0) -> np.ndarray:
    """Rename groups by the lexicographically smallest stable ID in each group."""
    ids = np.asarray(stable_ids, dtype=str)
    labels = np.asarray(labels)
    if len(ids) != len(labels):
        raise ValueError('stable_ids and labels must have equal length')

    group_keys = []
    for label in np.unique(labels):
        members = ids[labels == label]
        if len(members) == 0:
            continue
        group_keys.append((min(members.tolist()), int(label)))
    group_keys.sort(key=lambda item: item[0])
    mapping = {old: new + start for new, (_, old) in enumerate(group_keys)}
    return np.array([mapping[int(label)] for label in labels], dtype=np.int32)


def _compute_rdkit8_descriptors(mol: Chem.Mol) -> np.ndarray:
    """Compute the fixed endpoint-independent RDKit8 descriptor vector."""
    return np.array([
        rdMolDescriptors.CalcNumHBD(mol),
        rdMolDescriptors.CalcNumHBA(mol),
        rdMolDescriptors.CalcTPSA(mol),
        rdMolDescriptors.CalcNumRotatableBonds(mol),
        rdMolDescriptors.CalcNumAromaticRings(mol),
        Descriptors.FractionCSP3(mol),
        Descriptors.MolWt(mol),
        Crippen.MolLogP(mol),
    ], dtype=np.float64)


def _standardize_desc_matrix(desc_raw: np.ndarray) -> Tuple[np.ndarray, Dict[str, list]]:
    """Deterministic float64 mean/SD standardization with zero-variance protection."""
    desc_raw = np.asarray(desc_raw, dtype=np.float64)
    desc_raw = np.where(np.isfinite(desc_raw), desc_raw, np.nan)

    means = np.nanmean(desc_raw, axis=0, dtype=np.float64)
    stds = np.nanstd(desc_raw, axis=0, dtype=np.float64)
    stds = np.where(stds > 1e-15, stds, 1.0)

    desc_filled = np.where(np.isfinite(desc_raw), desc_raw, means)
    desc_scaled = np.asarray((desc_filled - means) / stds, dtype=np.float64)

    scaler = {
        'descriptor_names': RDKIT8_DESCRIPTOR_NAMES,
        'mean': means.astype(float).tolist(),
        'std': stds.astype(float).tolist(),
        'standardization': 'z_score_full_L1_reference_universe_float64',
        'distance_metric': RDKIT8_DISTANCE_METRIC,
    }
    return desc_scaled, scaler


def _process_one_safe(smiles: str):
    """Convert one SMILES to a Morgan fingerprint and RDKit8 vector."""
    try:
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            return None

        gen = GetMorganGenerator(radius=RADIUS, fpSize=N_BITS, includeChirality=USE_CHIRALITY)
        fp_arr = np.zeros(N_BITS, dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol), fp_arr)

        desc_arr = _compute_rdkit8_descriptors(mol)
        if not np.all(np.isfinite(desc_arr)):
            return None
        return fp_arr, desc_arr

    except Exception as exc:
        log.warning('Failed to process SMILES: %s | Error: %s', str(smiles)[:100], exc)
        return None


def _feature_cache_is_compatible(metadata: dict, expected: dict) -> bool:
    """Accept a cache written by another code version only when every feature-defining field matches."""
    required_keys = [
        'feature_type',
        'radius',
        'n_bits',
        'use_chirality',
        'rdkit8_descriptor_names',
        'numeric_dtype',
        'rdkit_version',
        'data_signature',
    ]
    return (
        isinstance(metadata, dict)
        and all(metadata.get(key) == expected.get(key) for key in required_keys)
    )


def generate_features(stable_ids: Sequence[str], smiles_list: Sequence[str],
                      cache_path: Optional[str] = None, n_jobs: int = FEATURE_N_JOBS):
    """Generate deterministic Morgan fingerprints and standardized RDKit8 descriptors."""
    import pickle

    expected_metadata = {
        'version': CACHE_VERSION,
        'code_lineage': CODE_VERSION,
        'l1_variant': L1_VARIANT,
        'feature_type': 'MorganFingerprintPlusRDKit8',
        'radius': RADIUS,
        'n_bits': N_BITS,
        'use_chirality': USE_CHIRALITY,
        'rdkit8_descriptor_names': RDKIT8_DESCRIPTOR_NAMES,
        'fp_distance_weight': FP_DISTANCE_WEIGHT,
        'rdkit8_distance_weight': RDKIT8_DISTANCE_WEIGHT,
        'rdkit8_distance_metric': RDKIT8_DISTANCE_METRIC,
        'numeric_dtype': 'float64',
        'rdkit_version': rdkit.__version__,
        'data_signature': calculate_input_signature(stable_ids, smiles_list),
    }

    cache_candidates = []
    if cache_path:
        cache_candidates.append(cache_path)
    for pattern in LEGACY_FEATURE_CACHE_GLOBS:
        cache_candidates.extend(sorted(glob.glob(pattern)))

    seen_paths = set()
    for candidate in cache_candidates:
        normalized = os.path.normcase(os.path.abspath(candidate))
        if normalized in seen_paths or not os.path.exists(candidate):
            continue
        seen_paths.add(normalized)

        try:
            with open(candidate, 'rb') as handle:
                cached = pickle.load(handle)
            metadata = cached.get('metadata') if isinstance(cached, dict) else None
            exact = metadata == expected_metadata
            compatible = _feature_cache_is_compatible(metadata, expected_metadata)

            if exact or compatible:
                fp_cached = cached['fp']
                desc_cached = cached['desc']
                valid_cached = cached['valid']
                scaler_cached = cached.get('desc_scaler')
                log.info(
                    'Feature cache verified (%s): %s',
                    'exact' if exact else 'compatible legacy',
                    candidate,
                )
                log.info('HASH fp_matrix=%s', array_sha256(fp_cached))
                log.info('HASH desc_matrix=%s', array_sha256(desc_cached))

                # store a compatible cache under the current metadata and path
                if cache_path and normalized != os.path.normcase(os.path.abspath(cache_path)):
                    try:
                        payload = {
                            'metadata': expected_metadata,
                            'fp': fp_cached,
                            'desc': desc_cached,
                            'desc_scaler': scaler_cached,
                            'valid': valid_cached,
                        }
                        with open(cache_path, 'wb') as handle:
                            pickle.dump(payload, handle, protocol=4)
                        log.info('Compatible cache promoted -> %s', cache_path)
                    except Exception as exc:
                        log.warning('Could not promote compatible cache: %s', exc)

                return fp_cached, desc_cached, valid_cached, scaler_cached

            log.warning('Ignoring incompatible feature cache: %s', candidate)
        except Exception as exc:
            log.warning('Cache loading failed for %s: %s', candidate, exc)

    log.info('Generating Morgan fingerprints + RDKit8 descriptors for %d compounds (n_jobs=%s)...',
             len(smiles_list), n_jobs)
    t0 = time.time()

    # joblib preserves the order of the submitted iterable.
    results = Parallel(n_jobs=n_jobs, backend='threading')(
        delayed(_process_one_safe)(smiles) for smiles in smiles_list
    )

    fp_list: List[np.ndarray] = []
    desc_list: List[np.ndarray] = []
    valid_mask: List[bool] = []

    for result in results:
        if result is None:
            valid_mask.append(False)
            continue
        fp, desc = result
        fp_list.append(fp)
        desc_list.append(desc)
        valid_mask.append(True)

    fp_matrix = np.asarray(fp_list, dtype=np.uint8)
    desc_raw = np.asarray(desc_list, dtype=np.float64)
    desc_matrix, desc_scaler = _standardize_desc_matrix(desc_raw)
    valid_mask = np.asarray(valid_mask, dtype=bool)

    log.info('Hybrid features ready: %d valid / %d total (%.1f s)',
             fp_matrix.shape[0], len(smiles_list), time.time() - t0)
    log.info('HASH fp_matrix=%s', array_sha256(fp_matrix))
    log.info('HASH desc_matrix=%s', array_sha256(desc_matrix))

    if cache_path:
        try:
            payload = {
                'metadata': expected_metadata,
                'fp': fp_matrix,
                'desc': desc_matrix,
                'desc_scaler': desc_scaler,
                'valid': valid_mask,
            }
            with open(cache_path, 'wb') as handle:
                pickle.dump(payload, handle, protocol=4)
            log.info('Hybrid features cached -> %s', cache_path)
        except Exception as exc:
            log.error('Failed to cache hybrid features: %s', exc)

    return fp_matrix, desc_matrix, valid_mask, desc_scaler


# ----------------------------- deterministic hybrid distance and clustering -----------------------------
def _tanimoto_distance_to_reference(fp_matrix: np.ndarray, ref_fp: np.ndarray) -> np.ndarray:
    """Tanimoto distance from all fingerprints to one reference fingerprint."""
    fp_i = fp_int(fp_matrix)
    ref_i = np.asarray(ref_fp, dtype=np.int32)
    dots = fp_i @ ref_i
    denom = fp_i.sum(axis=1, dtype=np.int64) + ref_i.sum(dtype=np.int64) - dots
    sim = np.divide(
        dots.astype(np.float64),
        denom.astype(np.float64),
        out=np.ones_like(denom, dtype=np.float64),
        where=denom > 0,
    )
    return 1.0 - sim


def _cosine_distance_to_reference(desc_matrix: np.ndarray, ref_desc: np.ndarray) -> np.ndarray:
    """Standard cosine distance (1 - cosine similarity) for standardized RDKit8 vectors."""
    x = np.asarray(desc_matrix, dtype=np.float64)
    y = np.asarray(ref_desc, dtype=np.float64)
    x_norm = np.linalg.norm(x, axis=1)
    y_norm = float(np.linalg.norm(y))
    dots = x @ y
    denom = x_norm * y_norm

    sim = np.zeros(len(x), dtype=np.float64)
    nonzero = denom > 0.0
    sim[nonzero] = dots[nonzero] / denom[nonzero]
    if y_norm == 0.0:
        sim[x_norm == 0.0] = 1.0
    sim = np.clip(sim, -1.0, 1.0)
    return 1.0 - sim


def _cosine_distance_matrix(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Efficient N x K cosine-distance matrix without a three-dimensional temporary array."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    dots = x @ y.T
    x_norm = np.linalg.norm(x, axis=1)
    y_norm = np.linalg.norm(y, axis=1)
    denom = x_norm[:, None] * y_norm[None, :]

    sim = np.zeros_like(dots, dtype=np.float64)
    np.divide(dots, denom, out=sim, where=denom > 0.0)

    both_zero = (x_norm[:, None] == 0.0) & (y_norm[None, :] == 0.0)
    sim[both_zero] = 1.0
    sim = np.clip(sim, -1.0, 1.0)
    return 1.0 - sim


def _hybrid_distance_to_reference(fp_matrix: np.ndarray, desc_matrix: np.ndarray,
                                  ref_fp: np.ndarray, ref_desc: np.ndarray) -> np.ndarray:
    d_fp = _tanimoto_distance_to_reference(fp_matrix, ref_fp)
    d_desc = _cosine_distance_to_reference(desc_matrix, ref_desc)
    return FP_DISTANCE_WEIGHT * d_fp + RDKIT8_DISTANCE_WEIGHT * d_desc


def _hybrid_distance_to_medoids(fp_matrix: np.ndarray, desc_matrix: np.ndarray,
                                medoid_fp: np.ndarray, medoid_desc: np.ndarray) -> np.ndarray:
    """Return an N x K hybrid distance matrix from molecules to medoids/landmarks."""
    fp_i = fp_int(fp_matrix)
    med_i = fp_int(medoid_fp)

    dots = fp_i @ med_i.T
    fp_sums = fp_i.sum(axis=1, dtype=np.int64)[:, None]
    med_sums = med_i.sum(axis=1, dtype=np.int64)[None, :]
    denom = fp_sums + med_sums - dots
    sim = np.divide(
        dots.astype(np.float64),
        denom.astype(np.float64),
        out=np.ones_like(dots, dtype=np.float64),
        where=denom > 0,
    )
    d_fp = 1.0 - sim
    d_desc = _cosine_distance_matrix(desc_matrix, medoid_desc)
    return FP_DISTANCE_WEIGHT * d_fp + RDKIT8_DISTANCE_WEIGHT * d_desc


def _pairwise_hybrid_distance_matrix(fp_matrix: np.ndarray, desc_matrix: np.ndarray) -> np.ndarray:
    """Full pairwise hybrid distance matrix for small/medium subsets."""
    fp_i = fp_int(fp_matrix)
    dots = fp_i @ fp_i.T
    sums = fp_i.sum(axis=1, dtype=np.int64)
    denom = sums[:, None] + sums[None, :] - dots
    sim = np.divide(
        dots.astype(np.float64),
        denom.astype(np.float64),
        out=np.ones_like(dots, dtype=np.float64),
        where=denom > 0,
    )
    d_fp = 1.0 - sim
    d_desc = _cosine_distance_matrix(desc_matrix, desc_matrix)

    dist = FP_DISTANCE_WEIGHT * d_fp + RDKIT8_DISTANCE_WEIGHT * d_desc
    dist = (dist + dist.T) / 2.0
    np.fill_diagonal(dist, 0.0)
    return np.asarray(dist, dtype=np.float64)


def _stable_argmax(values: np.ndarray, tie_atol: float = TIE_ATOL) -> int:
    """Argmax with tolerance; the smallest row index wins a tie.

    All clustering arrays are held in stable InChIKey order, so smallest row
    index is equivalent to the lexicographically smallest molecular identity.
    """
    values = np.asarray(values, dtype=np.float64)
    max_value = np.nanmax(values)
    candidates = np.flatnonzero(np.isclose(values, max_value, rtol=0.0, atol=tie_atol))
    if len(candidates) == 0:
        raise RuntimeError('No finite candidate found in deterministic argmax')
    return int(candidates[0])


def _stable_row_argmin(distance_matrix: np.ndarray, tie_atol: float = TIE_ATOL) -> np.ndarray:
    """Row-wise argmin with tolerance; the first (identity-sorted) column wins."""
    dist = np.asarray(distance_matrix, dtype=np.float64)
    minima = np.min(dist, axis=1, keepdims=True)
    tied = np.isclose(dist, minima, rtol=0.0, atol=tie_atol)
    return np.argmax(tied, axis=1).astype(np.int32)


def compute_cluster_medoid(fp_cluster: np.ndarray, desc_cluster: np.ndarray,
                           stable_ids: Sequence[str]) -> int:
    """Exact cluster medoid with stable identity tie-breaking."""
    if len(fp_cluster) == 1:
        return 0
    dist = _pairwise_hybrid_distance_matrix(fp_cluster, desc_cluster)
    mean_dist = dist.mean(axis=1, dtype=np.float64)
    minimum = np.min(mean_dist)
    candidates = np.flatnonzero(np.isclose(mean_dist, minimum, rtol=0.0, atol=TIE_ATOL))
    if len(candidates) == 1:
        return int(candidates[0])
    ids = np.asarray(stable_ids, dtype=str)
    return int(min(candidates.tolist(), key=lambda idx: ids[idx]))


def select_maxmin_medoids(fp_matrix: np.ndarray, desc_matrix: np.ndarray,
                          stable_ids: Sequence[str], n_medoids: int) -> np.ndarray:
    """Deterministic MaxMin landmark selection on the hybrid distance.

    The first representative is the lexicographically smallest InChIKey.
    Every later distance tie is resolved by the same identity order.
    """
    ids = np.asarray(stable_ids, dtype=str)
    n = len(fp_matrix)
    if len(ids) != n:
        raise ValueError('stable_ids must align with feature matrices')
    if n <= n_medoids:
        return np.arange(n, dtype=np.int32)
    if np.any(ids[:-1] > ids[1:]):
        raise ValueError('stable_ids must be sorted before deterministic MaxMin selection')

    medoid_idx = [0]
    best_dist = np.full(n, np.inf, dtype=np.float64)
    best_dist[0] = 0.0

    for i in range(1, n_medoids):
        last = medoid_idx[-1]
        dist = _hybrid_distance_to_reference(fp_matrix, desc_matrix, fp_matrix[last], desc_matrix[last])
        best_dist = np.minimum(best_dist, dist)
        best_dist[np.asarray(medoid_idx, dtype=np.int32)] = -np.inf
        next_idx = _stable_argmax(best_dist)
        medoid_idx.append(next_idx)
        if i % 50 == 0:
            log.info('  Deterministic hybrid MaxMin: %d/%d representatives selected...', i, n_medoids)

    # Canonical medoid order makes nearest-medoid tie handling and labels stable.
    medoid_idx = np.asarray(medoid_idx, dtype=np.int32)
    medoid_idx = medoid_idx[np.argsort(ids[medoid_idx], kind='mergesort')]
    return medoid_idx


def assign_to_medoids(fp_matrix: np.ndarray, desc_matrix: np.ndarray,
                      medoid_fp: np.ndarray, medoid_desc: np.ndarray) -> np.ndarray:
    """Assign compounds to identity-sorted medoids with deterministic tie handling."""
    n_rows = fp_matrix.shape[0]
    labels = np.empty(n_rows, dtype=np.int32)

    for start in range(0, n_rows, MATRIX_BATCH_SIZE):
        stop = min(start + MATRIX_BATCH_SIZE, n_rows)
        dist = _hybrid_distance_to_medoids(
            fp_matrix[start:stop], desc_matrix[start:stop], medoid_fp, medoid_desc
        )
        labels[start:stop] = _stable_row_argmin(dist)
    return labels


def _select_split_medoids(fp_sub: np.ndarray, desc_sub: np.ndarray,
                          stable_ids: Sequence[str], n_splits: int) -> np.ndarray:
    """Select identity-stable MaxMin representatives for one fine partition."""
    ids = np.asarray(stable_ids, dtype=str)
    n = len(fp_sub)

    if n_splits < 1:
        raise ValueError('n_splits must be positive')
    if n_splits >= n:
        return np.arange(n, dtype=np.int32)
    if np.any(ids[:-1] > ids[1:]):
        raise ValueError('Fine-partition subset must be in stable identity order')

    medoid_idx = [0]
    best_dist = np.full(n, np.inf, dtype=np.float64)
    best_dist[0] = 0.0

    while len(medoid_idx) < n_splits:
        last = medoid_idx[-1]
        dist = _hybrid_distance_to_reference(
            fp_sub, desc_sub, fp_sub[last], desc_sub[last]
        )
        best_dist = np.minimum(best_dist, dist)
        best_dist[np.asarray(medoid_idx, dtype=np.int32)] = -np.inf
        medoid_idx.append(_stable_argmax(best_dist))

    medoid_idx = np.asarray(medoid_idx, dtype=np.int32)
    # Cluster columns are always ordered by stable molecular identity.
    return medoid_idx[np.argsort(ids[medoid_idx], kind='mergesort')]


def _balanced_capacities(n_members: int, n_groups: int,
                         max_size: int, min_size: int) -> np.ndarray:
    """Create deterministic near-equal capacities that exactly sum to n_members."""
    if n_groups < 1 or n_groups > n_members:
        raise ValueError('Invalid group count for balanced capacities')

    base, remainder = divmod(n_members, n_groups)
    capacities = np.full(n_groups, base, dtype=np.int32)
    capacities[:remainder] += 1

    if int(capacities.max()) > max_size:
        raise AssertionError('Balanced capacity exceeds max_size')
    if n_members > max_size and int(capacities.min()) < min_size:
        raise ValueError(
            f'Cannot satisfy min_size={min_size} and max_size={max_size} '
            f'for n={n_members}, groups={n_groups}'
        )
    if int(capacities.sum()) != n_members:
        raise AssertionError('Balanced capacities do not sum to subset size')
    return capacities


def _capacity_constrained_assignment(
    distance_matrix: np.ndarray,
    medoid_idx: np.ndarray,
    stable_ids: Sequence[str],
    capacities: np.ndarray,
) -> np.ndarray:
    """Assign every molecule once while enforcing deterministic target capacities.

    Medoids are reserved for their own groups. Remaining molecules are processed
    from the most unambiguous to the most ambiguous assignment, measured by the
    distance gap between their two closest representatives. Equal gaps are
    resolved by stable molecular identity, and equal available distances are
    resolved by the identity-sorted representative columns.
    """
    dist = np.asarray(distance_matrix, dtype=np.float64)
    medoid_idx = np.asarray(medoid_idx, dtype=np.int32)
    ids = np.asarray(stable_ids, dtype=str)
    capacities = np.asarray(capacities, dtype=np.int32)

    n, k = dist.shape
    if len(ids) != n or len(medoid_idx) != k or len(capacities) != k:
        raise ValueError('Capacity assignment inputs are not aligned')
    if int(capacities.sum()) != n:
        raise ValueError('Capacities must sum to number of molecules')
    if np.any(capacities < 1):
        raise ValueError('Every fine group must reserve at least one molecule')

    labels = np.full(n, -1, dtype=np.int32)
    remaining = capacities.copy()

    # Reserve each identity-sorted representative for its own cluster.
    for column, row_index in enumerate(medoid_idx.tolist()):
        if labels[row_index] != -1:
            raise AssertionError('Duplicate representative index')
        labels[row_index] = column
        remaining[column] -= 1

    unassigned = np.flatnonzero(labels < 0)
    if len(unassigned) == 0:
        return labels

    local_dist = dist[unassigned]
    if k == 1:
        certainty_gap = np.full(len(unassigned), np.inf, dtype=np.float64)
    else:
        two_smallest = np.partition(local_dist, kth=1, axis=1)[:, :2]
        certainty_gap = two_smallest[:, 1] - two_smallest[:, 0]

    # Primary key: decreasing certainty gap. Secondary key: stable identity.
    process_order = np.lexsort((ids[unassigned], -certainty_gap))

    for position in process_order.tolist():
        row_index = int(unassigned[position])
        available = remaining > 0
        if not np.any(available):
            raise AssertionError('No remaining fine-group capacity')

        row = dist[row_index]
        available_columns = np.flatnonzero(available)
        minimum = float(np.min(row[available_columns]))
        tied = available_columns[
            np.isclose(
                row[available_columns],
                minimum,
                rtol=0.0,
                atol=TIE_ATOL,
            )
        ]
        chosen = int(tied[0])
        labels[row_index] = chosen
        remaining[chosen] -= 1

    if np.any(labels < 0):
        raise AssertionError('Some molecules remained unassigned')
    if np.any(remaining != 0):
        raise AssertionError('Target fine-group capacities were not filled exactly')
    return labels


def partition_fine(fp_matrix: np.ndarray, desc_matrix: np.ndarray,
                   stable_ids: Sequence[str], max_size: int, min_size: int) -> np.ndarray:
    """Guaranteed-termination deterministic fine partitioning.

    A subset larger than ``max_size`` is partitioned once into
    ``ceil(n / max_size)`` identity-stable MaxMin groups. A deterministic
    capacity-constrained nearest-representative assignment guarantees that all
    final groups satisfy the requested upper size bound and, whenever
    mathematically feasible, the lower size bound. The construction always terminates.
    """
    ids = np.asarray(stable_ids, dtype=str)
    n = len(fp_matrix)

    if len(desc_matrix) != n or len(ids) != n:
        raise ValueError('Fine-partition inputs are not aligned')
    if n == 0:
        return np.empty(0, dtype=np.int32)
    if np.any(ids[:-1] > ids[1:]):
        raise ValueError('Fine-partition subset must be in stable identity order')
    if n <= max_size:
        return np.zeros(n, dtype=np.int32)

    n_splits = int(np.ceil(n / max_size))
    capacities = _balanced_capacities(n, n_splits, max_size, min_size)
    medoid_idx = _select_split_medoids(
        fp_matrix, desc_matrix, ids, n_splits
    )

    distance_matrix = _hybrid_distance_to_medoids(
        fp_matrix,
        desc_matrix,
        fp_matrix[medoid_idx],
        desc_matrix[medoid_idx],
    )
    labels = _capacity_constrained_assignment(
        distance_matrix,
        medoid_idx,
        ids,
        capacities,
    )
    labels = canonicalize_labels(ids, labels, start=0)

    sizes = np.bincount(labels)
    if int(sizes.max()) > max_size:
        raise AssertionError('Fine partition exceeds max_size')
    if int(sizes.min()) < min_size:
        raise AssertionError('Fine partition falls below min_size')
    if int(sizes.sum()) != n:
        raise AssertionError('Fine partition lost molecules')
    return labels


def run_fine_partition_self_test() -> None:
    """Fast regression tests for termination, size bounds and repeatability."""
    n = 1001
    ids = np.asarray([f'TEST-{i:06d}' for i in range(n)], dtype=str)

    # identical features: unconstrained nearest-medoid assignment would put all members in one group
    fp = np.zeros((n, 16), dtype=np.uint8)
    desc = np.zeros((n, 8), dtype=np.float64)

    labels_1 = partition_fine(fp, desc, ids, max_size=250, min_size=5)
    labels_2 = partition_fine(fp, desc, ids, max_size=250, min_size=5)

    if not np.array_equal(labels_1, labels_2):
        raise AssertionError('Fine-partition self-test is not reproducible')
    sizes = np.bincount(labels_1)
    if int(sizes.max()) > 250 or int(sizes.min()) < 5 or int(sizes.sum()) != n:
        raise AssertionError('Fine-partition self-test violates size constraints')

    log.info(
        'Fine-partition self-test passed: groups=%d min=%d max=%d hash=%s',
        len(sizes),
        int(sizes.min()),
        int(sizes.max()),
        canonical_partition_hash(ids, labels_1),
    )


# ----------------------------- taxonomy builder and audit hashes -----------------------------
class TaxonomyBuilder:
    def __init__(self, n_coarse: int = N_COARSE_CLUSTERS,
                 max_group: int = MAX_GROUP_SIZE,
                 min_group: int = MIN_GROUP_SIZE,
                 use_cache: bool = True):
        self.n_coarse = n_coarse
        self.max_group = max_group
        self.min_group = min_group
        self.use_cache = use_cache

    def build_hierarchical(self, df: pd.DataFrame, cache_path: Optional[str] = None):
        log_memory_usage('Start')
        df = self._prepare_reference_universe(df)

        stable_ids = df['InChIKey'].astype(str).to_numpy()
        smiles = df['SMILES'].astype(str).tolist()
        eff_cache = cache_path if (self.use_cache and len(df) > 10_000) else None

        fp_matrix, desc_matrix, valid_mask, desc_scaler = generate_features(
            stable_ids, smiles, eff_cache
        )

        n_valid = fp_matrix.shape[0]
        log.info('Valid molecules: %d / %d', n_valid, len(df))
        if n_valid == 0:
            raise RuntimeError('No valid molecules remained after feature generation')

        result = df.loc[valid_mask].copy().reset_index(drop=True)
        valid_ids = result['InChIKey'].astype(str).to_numpy()
        result['fp_idx'] = np.arange(n_valid, dtype=np.int32)

        input_signature = calculate_input_signature(valid_ids, result['SMILES'].astype(str).tolist())
        audit = {
            'code_version': CODE_VERSION,
            'cache_version': CACHE_VERSION,
            'input_signature_valid_rows': input_signature,
            'n_valid': int(n_valid),
            'fp_matrix_sha256': array_sha256(fp_matrix),
            'desc_matrix_sha256': array_sha256(desc_matrix),
            'settings': {
                'n_coarse_clusters': int(self.n_coarse),
                'min_group_size': int(self.min_group),
                'max_group_size': int(self.max_group),
                'hierarchy_levels': HIERARCHY_LEVELS,
                'fp_weight': FP_DISTANCE_WEIGHT,
                'rdkit8_weight': RDKIT8_DISTANCE_WEIGHT,
                'rdkit8_metric': RDKIT8_DISTANCE_METRIC,
                'tie_atol': TIE_ATOL,
                'identity_order': 'InChIKey_then_SMILES_mergesort',
                'first_maxmin_representative': 'lexicographically_smallest_InChIKey',
                'numeric_dtype': 'float64',
                'fine_partition_strategy': 'balanced_capacity_constrained_MaxMin_nearest_representative',
                'fine_partition_guaranteed_termination': True,
                'blas_threads': 1,
            },
            'versions': {
                'numpy': np.__version__,
                'pandas': pd.__version__,
                'scipy': scipy.__version__,
                'rdkit': rdkit.__version__,
                'joblib': joblib.__version__,
            },
        }

        log_memory_usage('Before coarse clustering')
        log.info('Selecting %d deterministic coarse MaxMin representatives...', self.n_coarse)
        medoid_idx = select_maxmin_medoids(
            fp_matrix, desc_matrix, valid_ids, self.n_coarse
        )
        medoid_ids = valid_ids[medoid_idx]
        coarse_medoids_fp = fp_matrix[medoid_idx]
        coarse_medoids_desc = desc_matrix[medoid_idx]

        audit['coarse_medoid_index_sha256'] = array_sha256(medoid_idx)
        audit['coarse_medoid_ids_sha256'] = text_sequence_sha256(medoid_ids.tolist())
        audit['coarse_medoid_ids'] = medoid_ids.tolist()
        log.info('HASH coarse_medoid_idx=%s', audit['coarse_medoid_index_sha256'])
        log.info('HASH coarse_medoid_ids=%s', audit['coarse_medoid_ids_sha256'])

        log.info('Assigning molecules to identity-sorted coarse representatives...')
        coarse = assign_to_medoids(
            fp_matrix, desc_matrix, coarse_medoids_fp, coarse_medoids_desc
        )
        coarse = canonicalize_labels(valid_ids, coarse, start=0)
        audit['super_group_partition_sha256'] = canonical_partition_hash(valid_ids, coarse)
        log.info('HASH super_group_partition=%s', audit['super_group_partition_sha256'])

        log.info('Fine partitioning (max=%d, min=%d)...', self.max_group, self.min_group)
        fine = np.full(n_valid, -1, dtype=np.int32)
        next_label = 0

        # Coarse labels are already canonical and are processed in ascending order.
        for coarse_label in sorted(np.unique(coarse).tolist()):
            member_idx = np.flatnonzero(coarse == coarse_label)
            n_local = len(member_idx)
            if n_local == 0:
                continue

            if n_local < self.min_group:
                fine[member_idx] = next_label
                next_label += 1
                continue

            local_fine = partition_fine(
                fp_matrix[member_idx],
                desc_matrix[member_idx],
                valid_ids[member_idx],
                self.max_group,
                self.min_group,
            )
            local_fine = canonicalize_labels(valid_ids[member_idx], local_fine, start=0)
            n_new = int(local_fine.max()) + 1
            fine[member_idx] = local_fine + next_label
            next_label += n_new

        fine = canonicalize_labels(valid_ids, fine, start=0)
        audit['fine_group_partition_sha256'] = canonical_partition_hash(valid_ids, fine)
        log.info('HASH fine_group_partition=%s', audit['fine_group_partition_sha256'])

        log.info('Building deterministic average-linkage HAC hierarchy on coarse representatives...')
        hierarchy, hierarchy_audit = self._build_hierarchy(
            coarse_medoids_fp,
            coarse_medoids_desc,
            medoid_ids,
            coarse,
            valid_ids,
        )
        audit.update(hierarchy_audit)

        result['super_group'] = coarse
        result['fine_group'] = fine
        result['universal_group'] = fine
        for name, values in hierarchy.items():
            result[name] = values

        self._print_summary(result, hierarchy)

        hierarchy_hashes = [
            audit[f'{name}_partition_sha256'] for name in sorted(hierarchy)
        ]
        audit['run_signature_sha256'] = text_sequence_sha256([
            audit['input_signature_valid_rows'],
            audit['fp_matrix_sha256'],
            audit['desc_matrix_sha256'],
            audit['coarse_medoid_ids_sha256'],
            audit['super_group_partition_sha256'],
            audit['fine_group_partition_sha256'],
            *hierarchy_hashes,
        ])
        log.info('RUN SIGNATURE=%s', audit['run_signature_sha256'])

        # Restore the original source order for a convenient output table.
        # fp_idx keeps the correct link to the deterministic internal feature order.
        result = result.sort_values('_source_order', kind='mergesort').reset_index(drop=True)
        result = result.drop(columns=['_source_order'])
        log_memory_usage('End of build_hierarchical')
        return result, coarse, fp_matrix, desc_matrix, valid_mask, desc_scaler, audit

    @staticmethod
    def _prepare_reference_universe(df: pd.DataFrame) -> pd.DataFrame:
        """Validate, identity-sort and deduplicate the reference universe deterministically."""
        required = ['SMILES', 'InChIKey']
        missing = [column for column in required if column not in df.columns]
        if missing:
            raise ValueError(f'Missing required columns: {missing}')
        if len(df) == 0:
            raise ValueError('Empty dataset')

        work = df.copy()
        work['_source_order'] = np.arange(len(work), dtype=np.int64)
        work = work.dropna(subset=required).copy()
        work['SMILES'] = work['SMILES'].astype(str).str.strip()
        work['InChIKey'] = work['InChIKey'].astype(str).str.strip()
        work = work[(work['SMILES'].str.len() > 0) & (work['InChIKey'].str.len() > 0)]

        # Sorting before deduplication makes even an unexpected duplicate deterministic.
        work = work.sort_values(
            ['InChIKey', 'SMILES', '_source_order'],
            kind='mergesort',
        )
        n_before = len(work)
        work = work.drop_duplicates(subset=['InChIKey'], keep='first').reset_index(drop=True)
        removed = n_before - len(work)
        if removed:
            log.warning('Deterministic InChIKey deduplication removed %d rows.', removed)
        else:
            log.info('InChIKey deduplication: no duplicates removed.')

        if work['InChIKey'].duplicated().any():
            raise AssertionError('InChIKey uniqueness check failed')
        if np.any(work['InChIKey'].to_numpy()[:-1] > work['InChIKey'].to_numpy()[1:]):
            raise AssertionError('Internal InChIKey order is not monotonic')

        log.info('Deterministic internal order established by InChIKey and SMILES.')
        return work

    def _build_hierarchy(self, coarse_medoids_fp: np.ndarray,
                         coarse_medoids_desc: np.ndarray,
                         coarse_medoid_ids: Sequence[str],
                         coarse_labels: np.ndarray,
                         molecule_ids: Sequence[str]) -> Tuple[Dict[str, np.ndarray], Dict[str, str]]:
        k_medoids = coarse_medoids_fp.shape[0]
        if k_medoids <= 1:
            hierarchy = {
                f'hier_level_{level}': np.ones(len(coarse_labels), dtype=np.int32)
                for level in HIERARCHY_LEVELS
            }
            audit = {
                f'{name}_partition_sha256': canonical_partition_hash(molecule_ids, labels)
                for name, labels in hierarchy.items()
            }
            return hierarchy, audit

        dist = _pairwise_hybrid_distance_matrix(coarse_medoids_fp, coarse_medoids_desc)
        dist = (dist + dist.T) / 2.0
        np.fill_diagonal(dist, 0.0)
        if not np.all(np.isfinite(dist)):
            raise FloatingPointError('Non-finite value in coarse-medoid distance matrix')
        if np.min(dist) < -TIE_ATOL:
            raise FloatingPointError('Negative distance in coarse-medoid distance matrix')

        condensed = squareform(dist, checks=True)
        linkage_matrix = linkage(condensed, method='average', optimal_ordering=False)

        log.info('HASH hac_distance=%s', array_sha256(dist))
        log.info('HASH hac_linkage=%s', array_sha256(linkage_matrix))

        hierarchy: Dict[str, np.ndarray] = {}
        audit: Dict[str, str] = {
            'hac_distance_sha256': array_sha256(dist),
            'hac_linkage_sha256': array_sha256(linkage_matrix),
        }
        medoid_ids = np.asarray(coarse_medoid_ids, dtype=str)

        for level in HIERARCHY_LEVELS:
            if level > k_medoids:
                medoid_labels = np.arange(1, k_medoids + 1, dtype=np.int32)
            else:
                medoid_labels = fcluster(linkage_matrix, level, criterion='maxclust').astype(np.int32)

            medoid_labels = canonicalize_labels(medoid_ids, medoid_labels, start=1)
            molecule_labels = medoid_labels[np.asarray(coarse_labels, dtype=np.int32)]
            molecule_labels = canonicalize_labels(molecule_ids, molecule_labels, start=1)
            name = f'hier_level_{level}'
            hierarchy[name] = molecule_labels
            audit[f'{name}_partition_sha256'] = canonical_partition_hash(molecule_ids, molecule_labels)
            log.info('HASH %s=%s | groups=%d',
                     name, audit[f'{name}_partition_sha256'], len(np.unique(molecule_labels)))

        return hierarchy, audit

    @staticmethod
    def _print_summary(df: pd.DataFrame, hierarchy: dict):
        log.info('=' * 60)
        clean = df[df['fine_group'] >= 0]
        sizes = clean['fine_group'].value_counts()
        singleton_count = int((sizes == 1).sum())
        log.info('TAXONOMY SUMMARY')
        log.info('  Valid molecules:      %d', len(clean))
        log.info('  super_group count:    %d', clean['super_group'].nunique())
        log.info('  fine_group count:     %d', clean['fine_group'].nunique())
        log.info('  fine_group sizes:     min=%d max=%d mean=%.1f',
                 sizes.min(), sizes.max(), sizes.mean())
        log.info('  fine percentiles:     P1=%.1f P5=%.1f median=%.1f P95=%.1f',
                 sizes.quantile(0.01), sizes.quantile(0.05), sizes.median(), sizes.quantile(0.95))
        log.info('  singleton groups:     %d (%.1f%%)',
                 singleton_count,
                 100.0 * singleton_count / len(sizes) if len(sizes) else 0.0)
        for name in sorted(hierarchy):
            log.info('  %-20s groups=%d', name, df[name].nunique())
        log.info('=' * 60)


# ----------------------------- visualization and diagnostics -----------------------------
def visualize_projection(result_df: pd.DataFrame, fp_matrix: np.ndarray,
                         desc_matrix: np.ndarray, valid_mask: np.ndarray,
                         out_dir: str = OUT_DIR):
    """Create a deterministic diagnostic projection; this does not affect L1 groups."""
    max_vis = 20_000
    clean = result_df[result_df['fine_group'] >= 0]
    sub = (
        clean.sample(min(max_vis, len(clean)), random_state=VISUALIZATION_SEED)
        if len(clean) > max_vis else clean
    )

    x_fp = fp_matrix[sub['fp_idx'].to_numpy(dtype=np.int32)].astype(np.float64)
    x_desc = desc_matrix[sub['fp_idx'].to_numpy(dtype=np.int32)].astype(np.float64)
    x = np.hstack([x_fp, x_desc])

    try:
        from umap import UMAP
        embedding = UMAP(
            n_components=2,
            random_state=VISUALIZATION_SEED,
            n_neighbors=15,
            min_dist=0.1,
            n_jobs=1,
        ).fit_transform(x)
        method_name = 'UMAP'
    except ImportError:
        from sklearn.decomposition import PCA
        embedding = PCA(n_components=2, svd_solver='full').fit_transform(x)
        method_name = 'PCA'

    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(
        embedding[:, 0], embedding[:, 1],
        c=sub['super_group'].values,
        cmap='tab20', s=4, alpha=0.6, rasterized=True,
    )
    plt.colorbar(scatter, ax=ax, label='super_group')
    ax.set_title(f'L1B deterministic hybrid taxonomy – {method_name} (n={len(sub):,})')

    path = os.path.join(out_dir, f'{OUT_PREFIX}_projection.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    log.info('Projection figure -> %s', path)


def log_memory_usage(stage: str):
    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()
    vm = psutil.virtual_memory()
    log.info('[MEMORY] %s: RSS=%.2f GB | Available=%.2f GB | Used=%.1f%%',
             stage,
             mem_info.rss / (1024 ** 3),
             vm.available / (1024 ** 3),
             vm.percent)


# ----------------------------- main -----------------------------
if __name__ == '__main__':
    import sys

    log.info('L1B DETERMINISTIC HYBRID FP+RDKIT8 TAXONOMY BUILDER %s', CACHE_VERSION)
    log.info('Python=%s', sys.version.replace('\n', ' '))
    run_fine_partition_self_test()

    # [1] Load reference universe
    log.info('[1] Loading dataset: %s', DATASET_FILE)
    if DATASET_FILE.endswith('.parquet'):
        df_all = pd.read_parquet(DATASET_FILE)
    elif DATASET_FILE.endswith('.csv'):
        df_all = pd.read_csv(DATASET_FILE)
    else:
        df_all = pd.read_excel(DATASET_FILE)

    if SUBSET_VALUES:
        df_filtered = df_all[df_all[SUBSET_COLUMN].isin(SUBSET_VALUES)].reset_index(drop=True)
        log.info('Rows selected by %s: %d', SUBSET_COLUMN, len(df_filtered))
    else:
        df_filtered = df_all.reset_index(drop=True)
        log.info('Rows (no subset filter): %d', len(df_filtered))

    # [2] Build taxonomy
    builder = TaxonomyBuilder(use_cache=True)
    final_df, coarse, fp_matrix, desc_matrix, valid_mask, desc_scaler, audit = builder.build_hierarchical(
        df_filtered,
        cache_path=CKPT_FEATURES,
    )
    audit['versions']['python'] = sys.version

    # [3] Save outputs
    out_main = os.path.join(OUT_DIR, f'{OUT_PREFIX}_hierarchical_mapping.xlsx')
    final_df.to_excel(out_main, index=False)
    log.info('Hierarchical mapping -> %s', out_main)

    out_scaler = os.path.join(OUT_DIR, f'{OUT_PREFIX}_rdkit8_scaler.json')
    with open(out_scaler, 'w', encoding='utf-8') as handle:
        json.dump(desc_scaler, handle, indent=2, ensure_ascii=False)
    log.info('RDKit8 scaler metadata -> %s', out_scaler)

    out_audit = os.path.join(OUT_DIR, f'{OUT_PREFIX}_determinism_audit.json')
    with open(out_audit, 'w', encoding='utf-8') as handle:
        json.dump(audit, handle, indent=2, ensure_ascii=False)
    log.info('Determinism audit -> %s', out_audit)

    out_signature = os.path.join(OUT_DIR, f'{OUT_PREFIX}_run_signature.txt')
    with open(out_signature, 'w', encoding='utf-8') as handle:
        handle.write(audit['run_signature_sha256'] + '\n')
    log.info('Run signature -> %s', out_signature)

    # [4] Diagnostic visualisation
    visualize_projection(final_df, fp_matrix, desc_matrix, valid_mask, OUT_DIR)

    log.info('L1B COMPLETE -> %s', OUT_DIR)
    log.info('FINAL RUN SIGNATURE: %s', audit['run_signature_sha256'])
