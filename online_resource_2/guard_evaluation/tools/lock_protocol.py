"""Write the local protocol and its external digest exactly once, before acquisition."""
from datetime import datetime, timezone, timedelta
from hashlib import sha256
from pathlib import Path
import json

base=Path(__file__).resolve().parents[1]
study=base/'study'
catalog=json.loads((study/'design_catalog.json').read_text(encoding='utf-8-sig'))
assert len(catalog)==3 and len(set(v['doi'] for v in catalog))==3
assert not (study/'input_seal.json').exists()
assert not list(study.rglob('*.zip')) and not list(study.rglob('*.npz'))
when=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
rows='\n'.join('| '+' | '.join(str(v[k]) for k in ('task','name','doi','N','d','K','selection'))+' |' for v in catalog)
text=f"""# Prospective native guard protocol

Local lock time in UTC+08:00: {when}. This is a locally timestamped, hash-locked design. No observations from the three source archives have been acquired in this study. Source selection relied on public UCI catalog descriptions, licensing, expected size and feature type, and a search of the existing study archives. This is not a public preregistration. An external digest records the exact UTF-8 bytes.

## Fixed tasks and inputs

| Task key | Official UCI title | DOI | Expected N | Expected d | Expected K | Selected observations and predictors |
|---|---|---|---:|---:|---:|---|
{rows}

Use all observations from each prespecified member, in published row order. Use published numeric predictors without imputation. Remove class and identifier columns. Preserve raw archive and member hashes, licensing and source attribution. Test shape and finiteness after acquisition. Disclose discrepancies between catalog and actual records, missingness, software failures, or decoding ambiguity. Do not substitute another task, discard zero events, choose seeds by outcome, or silently change the design. A source or technical failure remains visible. Procedural fixes that preserve the design must be timestamped and must leave the original protocol intact.

## Blinding and split allocation

Keep raw source tables under intake custody. Before examining label values, parse only the predictor fields. Treat the target as an opaque field or an unopened column. Give every retained record a stable zero-based ID in original observation order. For exact-feature grouping, convert each predictor to finite binary64, canonicalize signed zero, concatenate big-endian doubles in feature order, and take SHA-256, as in the earlier event study. For each task and seed 20261124, 20261125, 20261126, 20261127 and 20261128, run one unstratified GroupShuffleSplit with test_size=0.5 and n_splits=1 using these group keys. Retain sorted source order within each side. Verify no shared feature-group key between train and query, then seal the allocation for all 15 splits before decoding training labels. Half the groups need not contain half the records. Where collection entities, sessions, or overlapping temporal windows have no usable identifier, this allocation tests only feature-group-held-out prediction. An observation can be training data on one split and a query on another.

Materialize only training labels and unlabeled query inputs for each fitting worker. Use a fixed, deterministic class coding from the source schema or lexical/numeric order of the public class vocabulary. Each split worker receives only its own input. Fit StandardScaler on that training partition and transform both partitions. Keep the complete query batch and training records, one Euclidean nearest neighbor, initial training weight 1.0, one binary64 increment of 1/M per query hit (B1), original record order, and tree random seed 20261123. Use the unmodified Semi-CART 1.0.0 wheel and its frozen reference settings (best, dense, single-output Gini, unrestricted depth, min_samples_split=2, min_samples_leaf=1). Do not optimize either the representation or hyperparameters.

## Native runs and technical gate

Use the historical Windows x64 Python 3.13.2 environment with NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.7.2, Cython 3.1.3 and the recorded MSVC toolchain. Compare the official wheel (A), the unmodified same-toolchain build (C), and the native guarded build (B). Verify the actual loaded binaries and their hashes against original build and environment receipts. Run each split/backend in its own process, warm up, and check shapes, dtypes and byte strings for the native children, split features and thresholds, impurities, raw and weighted sample counts, values, missing-value directions, class arrays and query predictions between A and C for every split. Compare node-array storage and values when available, distinguishing any compiler padding from actual field bytes. Report any mismatch and withhold mechanistic attribution for unaligned fits.

Derive per-node events from routed training membership (float32 feature inputs and stored thresholds), exact positive-weight label support, stored impurity and the original nonimpurity stopping gates, including terminal nodes. A pure opportunity is a node with exactly one positive-weight class passing all nonimpurity gates. The official pure-search endpoint additionally requires impurity greater than binary64 epsilon, whether or not a split was accepted. On B's own trajectory count purity interceptions at the same gate, residual pure searches and accepted splits. Report opportunities separately on the A and B trajectories. These are reconstructed native decisions, not counters inserted into the timed binaries. Check that no admitted mixed-label node is intercepted. A and B opportunity/interception counts are not paired across divergent training trajectories.

## Prediction and timing endpoints

Bind workers to the same available logical processor and restrict numerical thread pools to one. Warm up each of A, C and B on each split. Use all six permutations of the three backends in a fixed order, with only one worker timed at a time. At each backend position in each block measure three fresh full Semi-CART fits and three fresh tree-only fits on the prepared weighted input. Alternate endpoint order with block and repeat as in the historical fitting worker. Exclude loading, standardization performed outside fit, scoring, instrumentation and disk writes from timed calls. Save each perf_counter_ns value, block, backend, position and repeat. Record versions, affinity, runtime thread settings and any interruption. Record failures, retries and invalid timing series; do not choose favorable repetitions.

Before joining any query labels to outputs, hash-seal the complete allocations, 15 units of predictions for all three backends, alignment tests, event ledgers and raw timings. Release query labels only to an independent scoring stage after verification of that seal. Report queries M, raw correct counts and accuracy for A/B, G (official wrong, guarded correct), H (official correct, guarded wrong) and U (both wrong with distinct predictions). Report class and split summaries, pooled within-task percentage-point differences 100(G-H)/M and the minimum and maximum of the five individual split differences. Provide signed direction and task denominators. Do not treat repeated appearances as independent sampling units.

Time contrasts pair matching block and repeat. The primary contrast is 100(B-C)/C, secondary 100(B-A)/A. In each split and endpoint retain the median and linear 25th/75th percentiles of 18 paired percentage changes. For each task report the equal-weight mean of five split medians and the number of split IQRs with Q1 <= 0 <= Q3, separately for full fit and tree-only fit. Primary results are task-level descriptive quantities; show every task including zero events, slower times and accuracy decreases. Keep these three tasks apart from the seven previously examined native-guard tasks and from the earlier prospective single-event experiment. All three new tasks remain after the lock irrespective of observations.
"""
protocol=base/'prospective_guard_protocol.md'
with protocol.open('x',encoding='utf-8',newline='\n') as f:f.write(text)
receipt={'locked_at_utc8':when,'file':protocol.name,'sha256':sha256(protocol.read_bytes()).hexdigest(),
         'catalog_sha256':sha256((study/'design_catalog.json').read_bytes()).hexdigest(),
         'raw_acquired_at_lock':False,'public_registration':False}
with (study/'protocol_lock.json').open('x',encoding='utf-8') as f:json.dump(receipt,f,indent=2)
print(json.dumps(receipt))
