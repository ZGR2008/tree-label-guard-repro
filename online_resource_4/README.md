# Online Resource 4. Glass restoration component ablation

It covers only the archived Glass split 20261127, target LLR at reference construction event 29. It uses the fixed source replay, inputs, seed and original controls from Online Resource 3.

## Design

The local protocol was hash-locked before the eight subset runs. Each run rebuilt the tree from the original inputs and seed, kept the target as a class-2 leaf, and executed the reference subtree in isolated shadow state. At its exit the actual tree received the chosen components. The remaining components kept their skip-run values. The pending outside stack and container identities remained intact. The three components are PRNG state, feature permutation with constant-feature slots, and sample-index order.

The no-copy run repeated the ordinary skip result, and the all-copy run repeated the original joint restoration. Before the subset runs, the original A, B, C and undo controls were replayed and matched to the entire archived tree records, boundary states, predictions and routes. The four trees had 65, 63, 63 and 65 nodes. Each subset run retained the target leaf and had 63 nodes. All checks use the fixed unlabeled queries.

A recovered cut requires the same outside path, unordered training-member set, feature and exact stored threshold as reference A. The five anchors are the matched outside cuts changed by B relative to A. The exact features, hexadecimal thresholds, reference/skip construction events and member IDs are in results/anchors.json. Recovery of all 106 predicted classes and all five anchors defines success. Minimality is assessed by inclusion over all eight pre-locked subsets.

## Results on this split

| Components restored | Predictions matching reference (of 106) | Recovered anchored cuts (of 5) | Identical later outside-node traces (of 34) |
|---|---:|---:|---:|
| None | 103 | 0 | 0 |
| PRNG | 104 | 2 | 0 |
| Feature state | 103 | 2 | 0 |
| Sample order | 103 | 0 | 0 |
| PRNG and feature state | 106 | 5 | 34 |
| PRNG and sample order | 104 | 2 | 0 |
| Feature state and sample order | 103 | 2 | 0 |
| All three | 106 | 5 | 34 |

PRNG and feature state form the sole inclusion-minimal successful subset. The underlying feature-state comparison includes the constant-feature slots, whose values were equal at the skip and shadow exits in this case. The observed change in the sample index array was confined to the target interval [50, 55), at zero-based offsets 50, 52, 53 and 54. The recovered traces are the subsequent outside nodes, with construction event numbering omitted when comparing the full recorded fields.

The component result describes this specific Glass intervention and the tested exit boundary. The ten prospective events retain their original joint-restoration results. The recorded experiment comprised twelve source-level replays, including eight subset runs and four regenerated controls. All results use the fixed queries without new native fitting or query-label scoring.

## Verify the saved archive

Use Python 3.10 or later. From this directory, run the checker against the [portable public Online Resource 3 ZIP](../online_resource_3/ESM_3_public.zip).

~~~sh
python -B -X utf8 verify_ablation.py --esm3 ../online_resource_3/ESM_3_public.zip
~~~

The source archive is identified by its recorded SHA-256.

The verifier uses the Python standard library. It checks both manifests and the frozen input/code link, independently reroutes all training and query records through every saved tree, checks all state assignments at the target exit, rederives the five exact anchors and eight outcomes, and recalculates inclusion minimality. It returns a JSON receipt with status PASS upon success and performs no fits.

## Records

| File or directory | Contents |
|---|---|
| protocol_lock.json | Pre-execution design, group definitions, case identity and source fingerprints |
| run_ablation.py | Verified original replay driver invocation and selected-state wrapper |
| verify_ablation.py | Independent archive verifier and scalar tree router |
| results/summary.json | All outcomes, inclusion-minimal subset, timestamps and runtime provenance |
| results/anchors.json | Exact baseline and skip definitions of the five anchored outside cuts |
| results/query_predictions.csv | The 106 unscored predictions under each control and subset |
| results/original_replay/ | New original-control replay outputs, including the sealed query routes and match receipts |
| results/subsets/ | Full trees, verification of selected and retained exit states, and exact endpoints for all eight runs |
| results/file_hashes.json and SHA256.json | Readback manifests, each excluding its own file |

