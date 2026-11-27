# Five-seed sensitivity analysis source

The source implements the fixed [sensitivity protocol](../online_resource_2/seed_sensitivity/protocol.md) and generates Table S5. The analysis varies the tree seed across five locked values, retaining the same binary64 B1 inputs on one Glass partition and five partitions each of Robot, WiFi, and Accent. Fit outputs are sealed before a separate process reads query labels.

## Recount the released evidence

Run from this directory with Python 3.11 or later. The first command verifies the immutable evidence and computes its metrics in memory. The second uses the analysis scorer to write freshly counted tables to a new directory. Both use the standard library and the files in the public release.

~~~sh
python -B -X utf8 ../online_resource_2/seed_sensitivity/verify_seed_sensitivity.py
python -B -X utf8 score_sensitivity.py --output recounted
~~~

The scorer checks the prediction seal before opening the two label sources in Online Resource 2. It writes the split metrics, Table S5, correct counts and accuracy differences, and historical baseline comparison. The [released sensitivity evidence](../online_resource_2/seed_sensitivity/README.md) defines each count. These commands reuse archived predictions and node records.

## Refit the two native builders

The exact replay uses Windows x64, non-debug CPython 3.13.2 and the official scikit-learn 1.7.2 Windows CPython 3.13 wheel. It separately requires a compatible compiled guard extension with the module name sklearn.tree._tree. Obtain the original guard binary from the retained historical build archive for an exact binary replay. The public release supplies the guard patch and build source. Its SHA-256, the official wheel and extension digests, and the pinned science input digests are in [frozen_bindings.json](frozen_bindings.json).

The table gives the runtime used for the checked replay. NumPy reads the stored inputs, and psutil and threadpoolctl check worker CPU affinity and one-thread numerical libraries. SciPy, joblib and the official extension come from the scikit-learn runtime environment.

| Software | Recorded version |
| --- | --- |
| CPython | 3.13.2 |
| scikit-learn | 1.7.2 |
| NumPy | 2.5.4 |
| SciPy | 1.18.1 |
| joblib | 1.6.0 |
| threadpoolctl | 3.8.0 |
| psutil | 7.1.3 |

The research environment details are in the [archived receipt](../online_resource_2/guard_evaluation/study/environment.json). Rebuilding a guard uses the retained [native patch](../online_resource_2/guard_evaluation/provenance/native_build/purity_guard.diff) and [build source](../online_resource_2/guard_evaluation/provenance/native_build/build_native.py) with Cython 3.1.3 and the recorded MSVC/Windows SDK. Add the new binary's trusted digest with --guard-sha256 when trying an independent build. The sequence first checks the binary against that digest, then compares generated evidence with the release. Fitting reuses the realized B1 weights, so the Semi-CART package and the build toolchain are unnecessary at runtime.

From this directory, provide the guard file and an unused output directory. By default, the script reads Online Resources 2 and 3 from the repository layout and pins workers to logical CPU 0. Use --resource2, --resource3, --seed-evidence, or --cpu to change where those same inputs are located or choose an available CPU.

~~~sh
python -B -X utf8 fit_sensitivity.py fit --output rerun --guard-extension path/to/_tree.cp313-win_amd64.pyd
~~~

The fitting controller checks all file digests and launches one process per backend. Each process fits 80 trees, saves native arrays and reconstructs search entries, interceptions, accepted splits and other node evidence. The output compares uncompressed prediction, node ledger and training weight CSVs with the released evidence and prints a new prediction seal digest. After examining the fit output and verifying the digest, pass that digest as SHA256_FROM_FIT_OUTPUT in the scorer command.

~~~sh
python -B -X utf8 score_sensitivity.py --evidence rerun/evidence --execution-lock rerun/run_receipts/execution_lock.json --expect-seal SHA256_FROM_FIT_OUTPUT --output rerun_scored
~~~

### Exact fitting inputs and historical references

- Robot, WiFi and Accent use the standardized features, training labels, row IDs and exact binary64 weights in the 15 archived official tree_input.npz files. The original prospective prediction seal binds these files and the two backends' reference models. [Online Resource 2](../online_resource_2/README.md)
- Glass uses the original order and training-only standardized features recovered from the recorded rows and scaler, plus the original B1 weights. All six arrays, including training labels and both row ID arrays, are checked against their frozen binary digests. The public predictions provide the baseline prediction check for both backends. When the historical native Glass run is available, add --glass-native-reference pointing to the directory containing factory/tree.npz, guard/tree.npz and the matching predictions.csv in each backend directory to compare the complete archived named fields as well. [Online Resource 3](../online_resource_3/README_FIRST.md)
- The original sensitivity protocol, prediction seal and standalone verifier are unchanged. The parameterized source uses the native fitting and snapshot logic of the original analysis, the same node-ledger reconstruction, and the same scoring and aggregation. [Source hashes and input bindings](frozen_bindings.json), [re-execution receipt](VERIFICATION.json)

