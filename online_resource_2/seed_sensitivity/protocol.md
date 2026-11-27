# Fixed five-seed sensitivity protocol

This post-hoc sensitivity check uses one previously investigated Glass partition and the existing partitions of Robot, WiFi, and Accent. It reuses the original inputs and splits. The previously run Robot, WiFi, and Accent evaluation retains its original prospective status. This additional analysis concerns sensitivity to the tree seed on those fixed records.

Protocol locked before new fits at 2026-11-27T10:50:37.211+08:00 (UTC+08:00).

## Cases, seeds, and role of the reference

Use Glass split 20261127 and all five existing partition seeds 20261124--20261128 for each of Robot, WiFi, and Accent, for sixteen partitions. Use tree seeds 20261123, 17, 37, 73, and 151 in that fixed order. The first is the seed already used in the original paper. The other four are fixed integer literals selected before the new fits. Use all five seeds and all listed partitions, with no substitution or tuning.

Use the stored standardized binary64 training features and query features, training labels, row order, and exact stored B1 weights from their original native fits. B1 uses one Euclidean nearest neighbor, unit initial weight, and an increment of 1/M for each query hit. Reuse the realized array of binary64 weights so changing the seed changes only the tree random state. The tree settings remain the frozen dense single-output Gini best splitter, unrestricted depth, min_samples_split=2, min_samples_leaf=1, and the original unpruned settings. For each partition/seed fit one official and one guarded native tree in the frozen scikit-learn 1.7.2 environment. The two backends are the original official binary and the original compiled positive-weight label-purity guard.

## Seal and verify

A fitting worker uses only that partition's stored features, training labels, weights and row IDs. Verify the native binary and environment fingerprints before fitting. Serialize the raw model states, derived per-node ledgers, and all unscored predictions. Seal the complete outputs before opening any query-label file for this analysis. Verify the seal before the separate scoring stage.

At tree seed 20261123, require the official and guarded predictions and available native field arrays to reproduce their own frozen historical records. The Glass reference is the original native all-node guard comparison on this split. The quantities for the source-replay skip of one search have a separate meaning. Verify the original per-split accuracy and G/H/U counts and the original opportunities, official pure searches, guarded interceptions, residual searches and native splits wherever those counts were archived. For each subsequent seed preserve every fitted result, zero, and failure. If alignment, input integrity, or execution fails, retain the failure and withhold a complete verified sensitivity claim.

## Endpoints

Reconstruct search entries from native arrays and routed training memberships using the original nonimpurity gates and the binary64 impurity threshold 2^-52. Check exact positive-weight label support. Count pure opportunities, official pure searches, guarded interceptions on the guarded trajectory, residual guarded pure searches, and accepted splits. Opportunity and search counts refer to the trajectory on which a node actually occurs. Preserve leaf outcomes even when search produced no accepted split.

After verifying the prediction seal, pair both versions on the same fixed query records. For each task, partition, and tree seed, report M, correct counts, G (official incorrect, guarded correct), H (official correct, guarded incorrect), and U (both incorrect, different predictions), along with the counts above. For each task and tree seed, pool query appearances within that task and compute the accuracy difference as 100(G-H)/M percentage points. Report signed minima and maxima across the five seeds and the range of official pure searches and guarded interceptions. These are descriptive results on fixed partitions with overlapping records and repeated evaluation across tree seeds. Fitting latency is outside this sensitivity analysis.
