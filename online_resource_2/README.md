# Online Resource 2

This directory supports *Numerically induced pure-node searches and cross-branch state effects in weighted decision trees*. It contains the earlier seven-task comparison and historical prospective event study as well as the three-task prospective native guard comparison. It retains the material used for the supplementary arithmetic, the recorded predictions and timings, and their provenance.

## Offline verification

Use Python 3.10 or later. Run these standard-library commands from this directory.

```text
python -B verify.py
python -B verify_glass_local.py
```

Each command prints a JSON receipt with status `PASS` on success. `verify.py` checks the public manifest and the mapping to the frozen source. It executes the unchanged historical verifier and recounts the three-task results from original source members, held-out groups, saved tree and prediction arrays, node ledgers and paired timings. The Glass command runs the unchanged nested arithmetic verifier and compares its complete output with the frozen values. Neither command fits a model, regenerates timings, requires a compiled extension, or uses the network.

The [seed-sensitivity addendum](seed_sensitivity/README.md) concerns the additional tree seeds on the same dataset partitions. To recount it separately, change to `seed_sensitivity/` and run `python -B verify_seed_sensitivity.py` with Python 3.11 or later. The addendum verifier requires only the standard library.

## Evidence map

| Location | Contents |
| --- | --- |
| `historical/ESM_2.zip` | The unchanged 68-member earlier supplement. It includes discovery and seven-task native guard results, the earlier prospective event study, Glass controls, its original verifiers and the applicable attribution and software notices. |
| `guard_evaluation/prospective_guard_protocol.md`, `guard_evaluation/study/protocol_lock.json` | The public reading copy of the locally hash-locked three-task protocol and the unchanged original receipt. |
| `guard_evaluation/study/selected_source_members/`, `guard_evaluation/study/download_receipt.json` | The three selected UCI source members in original order and their recorded archive and member digests. |
| `guard_evaluation/study/groups/`, `splits/`, `features/`, `inputs/` | Archived predictor matrices, exact-feature groups, partitions and split-specific inputs. The CSV tables provide stable source-row IDs, groups, allocations and decoded labels for offline verification. |
| `guard_evaluation/study/run/` | Frozen prediction seal, model outputs, native node ledgers, and timing and alignment records. The unchanged scoring authorization and report record when the independent scorer opened the query labels. |
| `guard_evaluation/study/paired_predictions_scored.csv`, `split_metrics.csv`, `split_class_metrics.csv`, `task_class_metrics.csv`, `split_time_metrics.csv`, `summary.json`, `manuscript_metrics.json` | Scored evidence and table inputs. |
| `guard_evaluation/tools/`, `guard_evaluation/provenance/` | Research code, selected build receipts, the native patch and the applicable software notices. |

Within the three-task study A is the official wheel, control is the unmodified same-toolchain build, and B is the guarded build. The primary timing contrast pairs B with control by block and repeat. The comparison with A is secondary. An observation contributes a query appearance each time it appears in the query side of a separate split. The timing summaries use the median and linear-quartile interquartile range within a split, and an equally weighted mean of five split medians per task. Group separation is defined by exact numeric predictor equality. The protocol describes the limits on generalization to collection sessions and repeat observations.

## Public copies and historical receipts

`MANIFEST.csv` records the public members, lengths and SHA-256 values. `ORIGINAL_MEMBER_DIGESTS.csv` retains the original member manifest byte for byte. `PUBLIC_DERIVATIONS.json` lists the source and public byte lengths and digests for every altered source member, along with the reason for each change. The three source members, all numerical arrays and tables, the nested supplement and the original protocol lock, prediction seal, score authorization and scored summary retain their original bytes. The original source archive SHA-256 is `c112cfd8f51f3ab3b8e9532e9841adc7f317a8c0dcc99208da52586a30a6b890`.

The public protocol replaces one workspace name. Public copies of run and build receipts replace host paths with descriptive placeholders and render the local compiler banner details in English. Selected provenance scripts take configurable paths in place of archived directory or toolchain locations. The public verifier checks both original and public digests before using an original receipt to validate its linked public copy. A digest mapping identifies the public derivative and its historical source. The historical lock dates refer to the original records. The originals are retained for editorial verification.

The fitting and build code documents the Windows x64 environment used for the recorded run. Re-executing the historical native comparison requires the separately pinned environment, original binaries, inputs and other source artifacts described in the provenance. The portable commands above verify and recount the supplied records without those assets.

## Attribution

- Freire A, Veloso M, Barreto G (2009). *Wall-Following Robot Navigation Data*. UCI Machine Learning Repository. [Dataset DOI](https://doi.org/10.24432/C57C8W)
- Bhatt R (2017). *Wireless Indoor Localization*. UCI Machine Learning Repository. [Dataset DOI](https://doi.org/10.24432/C51880)
- *Speaker Accent Recognition* (2020). UCI Machine Learning Repository. [Dataset DOI](https://doi.org/10.24432/C52329)

These three datasets are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The derived tables add source-row identifiers, label encodings, grouped partitions and stored model outputs. The earlier dataset citations and licenses appear in `data_and_licenses.csv` in the historical supplement. The scikit-learn BSD-3-Clause and Semi-CART MIT notices are included in `guard_evaluation/provenance/licenses/` and in the historical supplement. Software notices retain their original scope.

## Paired seed comparison

From this directory run `python -B -X utf8 verify_paired_disagreement.py`. The [per-query predictions and calculation script](paired_seed_disagreement/) accompany Table S8 and the main seed comparison. The prediction joins and three recomputed CSVs are checked against the released files. The public protocol receipt labels the earlier inputs by role and records their original digests.
