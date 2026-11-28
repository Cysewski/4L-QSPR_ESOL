"""List of the descriptors used by the final models (called at the end of L3_3_final_fit.py).

The list defines the external descriptor tables: ID_COLUMN + exactly these columns, under the training names.

Separate use (e.g. for a stored model):
    from needed_descriptors import write_needed_descriptors
    write_needed_descriptors("FINAL_DIR/final_models.joblib", "external_descriptors_needed.xlsx", pool_file=POOL_FILE)
(dooit2_lib.py must be importable to load the stored model.)

Output sheets:
  needed       descriptors of the stored models (union of the rules) in training column order: Source,
               membership in each rule's model, training median (used for imputation), training min/max
               if pool_file is given
  <source>     names only, one sheet per descriptor source (e.g. COSMO, PaDEL), to filter the external tables
  info         training file, sha256, rules, number of descriptors per rule
"""
import pandas as pd


def _descriptor_source(B):
    if 'descriptor_source' in B:
        return dict(B['descriptor_source'])
    cand = list(B['candidate_features'])
    if 'first_padel_column' in B:                    # models stored before 4L-QSPR-1
        ip = cand.index(B['first_padel_column'])
        return {f: ('COSMO' if i < ip else 'PaDEL') for i, f in enumerate(cand)}
    return {f: 'unknown' for f in cand}


def write_needed_descriptors(bundle, out_file, pool_file=None):
    if isinstance(bundle, str):
        import joblib
        import dooit2_lib  # noqa: F401  (FoldwiseDescriptorCurator must be importable to load the model)
        bundle = joblib.load(bundle)
    B = bundle
    cand = list(B['candidate_features'])
    src = _descriptor_source(B)
    rules = B['rules']
    id_col = B.get('id_column', 'InChIKey')

    need = []
    for b in rules.values():
        need += [f for f in b['features'] if f not in need]
    need = [f for f in cand if f in need]                      # training column order
    missing_from_pool = [f for b in rules.values() for f in b['features'] if f not in cand]
    if missing_from_pool:
        raise ValueError(f'model descriptors not among the candidates: {missing_from_pool}')

    t = pd.DataFrame({'column_order': range(1, len(need) + 1), 'Descriptor': need,
                      'Source': [src.get(f, 'unknown') for f in need]})
    for r, b in rules.items():
        t[f'in_{r}_model'] = t.Descriptor.isin(b['features'])
    t['training_median'] = [B['imputation_medians'][f] for f in need]

    if pool_file is not None:
        X = pd.read_excel(pool_file, sheet_name=B.get('training_sheet', 'L3_input'), usecols=[id_col] + need)
        if list(X[id_col].astype(str).str.strip().str.upper()) != list(B['training_inchikeys']):
            raise ValueError('pool file rows do not match the training compounds of the stored model')
        t['training_min'] = [X[f].min() for f in need]
        t['training_max'] = [X[f].max() for f in need]

    counts = t.Source.value_counts()
    info = pd.DataFrame([
        ('training file', B.get('training_file')), ('training sha256', B.get('training_sha256')),
        ('model created', B.get('created')), ('primary rule', B.get('primary_rule')),
        ('descriptors needed (union of rules)', len(need)),
        ('per source', ', '.join(f'{s} {n}' for s, n in counts.items()))]
        + [(f'{r} model descriptors', len(b['features'])) for r, b in rules.items()],
        columns=['item', 'value'])

    with pd.ExcelWriter(out_file) as w:
        t.to_excel(w, sheet_name='needed', index=False)
        for s in t.Source.unique():
            t.loc[t.Source == s, ['Descriptor']].to_excel(w, sheet_name=str(s)[:31], index=False)
        info.to_excel(w, sheet_name='info', index=False)

    print(f'{len(t)} descriptors needed (' + ', '.join(f'{s} {n}' for s, n in counts.items()) + '); '
          + ', '.join(f'{r}: {int(t[f"in_{r}_model"].sum())}' for r in rules) + f' -> {out_file}')
    if '1se' in rules and 'min' in rules:
        print('one-SE descriptors are a subset of the lowest-inner-MAE descriptors:',
              set(rules['1se']['features']) <= set(rules['min']['features']))
    return t
