# Fixed tree-seed sensitivity evidence

This directory accompanies Table S5. The post hoc analysis uses the previously studied Glass partition (split seed 20261127) and all five archived partitions (split seeds 20261124 through 20261128) of each of Robot, WiFi, and Accent. The five tree seeds were fixed before these fits at 20261123, 17, 37, 73, and 151. For each partition and tree seed, both native builders receive the same archived B1 training features, query features, training labels, and binary64 weights. Only the tree random state varies across seeds. The official and guarded builders are the same scikit-learn 1.7.2 binaries used in the underlying evaluation.

The script below verifies the archived evidence and recomputes Table S5. Run it from this directory with Python 3.11 or later. It uses the standard library and requires no installation, network access, source archives, or model refitting.

```sh
python -B -X utf8 verify_seed_sensitivity.py
```

A successful run prints a JSON result with `status` set to `PASS`, 80 partition–seed pairs, 160 reconstructed native tree trajectories, 97,855 paired predictions, 16 confirmed baseline partitions, and 20 Table S5 rows. An invalid digest, missing row, inconsistent trajectory, or mismatched table entry causes an error.

## Evidence files

- [Protocol](protocol.md) and [protocol lock](protocol_lock.json) give the fixed design, tree settings, endpoints, and archived input digests.
- [Prediction seal](prediction_seal.json) binds the two protocol files, the baseline alignment receipt, and three unscored evidence files. The archived query labels were opened for this analysis after verifying this seal. The [summary](summary.json) records the scoring time and descriptive results.
- [Unscored predictions](unscored_predictions.csv.gz) contain the predictions from both native builders for each query appearance. [Query labels](query_labels.csv.gz) supply its truth label, independent of tree seed. IDs identify the original dataset records, with zero-based indices. The labels were retrieved from the archived Online Resource 2 evidence at SHA-256 `c112cfd8f51f3ab3b8e9532e9841adc7f317a8c0dcc99208da52586a30a6b890`. Its historical native prediction file supplied Glass labels. Its separate prospective evaluation label ledger supplied Robot, WiFi, and Accent labels.
- [Training support](training_labels_weights.csv.gz) contains the label and exact hexadecimal binary64 weight of each training row. The [node ledger](node_ledger.csv.gz) gives native tree fields, routed row memberships, and search and split results. Paths are strings of left (`L`) and right (`R`) steps from the root, which has an empty path.
- [Baseline alignment](baseline_alignment.json) records byte comparisons of stored native field arrays plus exact prediction agreement for both builders on all 16 partitions at tree seed 20261123. [Baseline reference checks](baseline_reference_checks.json) give original per-partition counters and label provenance. The Glass reference uses the historical native all-node guard run. The separate Glass single-search intervention is outside this check. The public verifier checks the alignment receipt and recomputes the archived counters from the provided evidence.
- [Per-partition metrics](split_metrics.csv) cover all 80 pairs. [Table S5](table_s5.csv) pools counts across partitions within each task and tree seed. [Accuracy by task and tree seed](task_seed_accuracy.csv) gives the two integer correct counts and the signed accuracy difference. [SHA-256 manifest](SHA256.json) covers all other files in this directory.

## Counting conventions

A pure node represents exactly one label among its positive-weight training rows. A pure opportunity satisfies the original depth, sample-count, and weight gates before the carried impurity comparison. A pure-node search on the official trajectory also requires that carried impurity exceed the binary64 threshold of 2^-52. The interception count requires the same gates on the guarded trajectory and the direct purity condition that prevents search. Residual searches are pure-node searches still entered on that guarded trajectory. Official searches and guarded interceptions may differ because each count follows its own fitted trajectory. A zero-search split has no official pure-node search for that tree seed.

The change from official to guarded predictions is given by G, the number changing from incorrect to correct, H, the number changing from correct to incorrect, and U, the number changing between two incorrect labels. All zeros are retained. M is the number of paired query appearances pooled over the corresponding task partitions. The guarded-minus-official accuracy difference is 100(G-H)/M percentage points. The same query record can contribute to more than one partition. All tree seeds reuse the same partitions, so the five-seed ranges describe sensitivity on these data.
