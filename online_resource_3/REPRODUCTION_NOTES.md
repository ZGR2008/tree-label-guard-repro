> The commands in the historical notes below describe the original journal archive. For the public archive's offline verification command and redacted metadata, see [README_FIRST.md](README_FIRST.md).

# Reproduction notes for the complete Glass training counterfactual

## Read-only checks

Extract the archive into a new directory. From the extracted root, run:

~~~powershell
python -B -X utf8 verify_case.py
~~~

Use a Python installation with NumPy. The verifier independently routes the archived native and replay trees using the supplied training and query features. It checks the archived node memberships, sealed predictions, joint-state records, and labels. The output reports PASS, 65 native nodes and 106 matched predictions, changed query IDs 13, 119 and 128, and the correct count for each model. These checks do not fit a model.

## Complete source replay on the pinned Windows environment

Activate the pinned Windows x64 Python environment described below or set the interpreter explicitly. From the extracted root, choose a directory that does not yet exist:

~~~powershell
$casePython = (Get-Command python -ErrorAction Stop).Source
.\replay_case.ps1 -Python $casePython -OutputDirectory (Join-Path (Get-Location) 'new_replay_output')
~~~

The replay rebuilds A and checks it against the archived native tree before proceeding. It builds B, conditional C, and D (named undo in the files). It seals the predictions before scoring them against the supplied label key. The original files in run/ and score/ remain the reference records. The output directory contains a separate run/ and score/ for the new replay.

### Historical execution sequence

The original study ran the following stages in order. The author-side extraction command prepare.py copied the necessary inputs from the preceding archive and locked the protocol once. All locked inputs are already in the distributed archive. The original scoring stage first opened the previously stored labels for this split after predictions had been sealed. The distribution includes the same label key as score/truth.csv for offline verification.

~~~powershell
# Historical command sequence. $casePython denotes the pinned interpreter.
& $casePython -B prepare.py
& $casePython -B run_case.py baseline
& $casePython -B run_case.py intervene
& $casePython -B score_case.py --key $originalSplitLabelKey
& $casePython -B verify_case.py --write independent_receipt.json
~~~

The historical commands record the design and ordering of the original run. For a new replay from the distributed archive, use replay_case.ps1 above. The archive already includes the recorded stages and outputs.

## Inputs, versions and evidence files

| Check | Location |
|---|---|
| Case scope, three ancestor splits, target member order, and stopping override | [Historical protocol](protocol.md), [English translation](protocol_en.md), and [protocol lock](protocol_lock.json) |
| Training features and labels, unlabeled query features, training-side standardization, stored fractional and integer weights, sealed trees and predictions | [Input manifest](support/case_input/manifest.json), [full tree parameters](support/case_input/provenance.json), and [native environment and binary fingerprints](support/sources/environment.json) |
| Full-tree implementation and its correspondence to the versioned source | [Whole-tree replay](whole_tree.py), [split replay kernel](support/source_replay.py), and [precedent and shared state](PRECEDENT_AND_STATE_BASIS.md) |
| Per-node records of the four runs | [A](run/tree_A.json), [B](run/tree_B.json), [C and shadow records](run/tree_C.json), and [D/undo](run/tree_undo.json) |
| Native B1, source replay, and integer expression | [Alignment of A to native](run/baseline_receipt.json), [structure comparison](run/structure_by_path.csv), [boundary state](run/states.json), and [sealed predictions](run/predictions_sealed.csv) |
| Independent checks and post-seal scoring | [Read-only receipt](independent_receipt.json), [scoring time and both reference comparisons](score/score.json), [nine original disagreements](score/original_9.csv), and [remaining 97 queries](score/remaining_97.csv) |

In path signatures, L denotes left, R denotes right, and the empty path denotes the root. Construction events are numbered from one and the archived native node IDs from zero. Thresholds and carried impurities use lossless hexadecimal representations. The file score/truth.csv holds the archived check labels for this split of the original UCI dataset. The archive can be verified offline and requires no account, credentials or separate research data.

The archived fitting parameters and versions are retained. The four counterfactual builds use the archived B1 weights throughout, with the integer weights and predictions serving as references. No native refit was performed for the single-event counterfactual. A, B, C and D each correspond to a complete source-level tree construction. C's three shadow events are recorded separately from C's output tree.

## Computing environment

The original workstation used Windows x64, CPython 3.13.2, NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.7.2, joblib 1.6.0, and threadpoolctl 3.8.0. Semi-CART 1.0.0 generated the archived weights. The source replay directly reuses those weights.

Before source replay, the scripts check the archived tree inputs, parameters, and dependency fingerprints. Sorting paired arrays and generating the random values use the verified installed helpers. The read-only route, arithmetic, and classification checks can be run with Python and NumPy on other platforms. The full replay's native-binary checks target the pinned Windows x64 environment. Original workstation paths in the sealed provenance record are historical evidence and are not paths readers must recreate.

## Provenance and permissions

B. German (1987), *Glass Identification*, UCI Machine Learning Repository, [dataset DOI](https://doi.org/10.24432/C5WW2P), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The archive contains derived feature tables, memberships, check labels, and computed outputs for one split of this public dataset. The study processed the data locally. The scikit-learn extracts and derived replay retain the [BSD 3-Clause notice](support/sources/sklearn-LICENSE.txt). See also the [Semi-CART MIT license](support/sources/release/semicart-1.0.0.dist-info/licenses/LICENSE).
