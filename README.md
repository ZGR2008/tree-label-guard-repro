# Equivalent Weight Formulas, Different Decision Trees: How a Label Check Prevents Roundoff-Triggered Searches

Reproducibility materials by Guorui Zeng, Zhengju Li, Jing Luo and Fuxia Luo.

## Verify the archived results

From the root of a complete checkout, use Python 3.11 or later with NumPy installed. The following command runs six offline checks. It reports `PASS` with a zero exit status when every check succeeds. It uses the supplied evidence and temporary space for the earlier records.

```sh
python -B -X utf8 verify_all.py
```

| Evidence | What the verifier does |
| --- | --- |
| [Weighted tree evaluation](online_resource_2/README.md) | Checks the file manifests, inputs, tree and prediction records, splits and paired timing summaries. The [native label-check patch](online_resource_2/guard_evaluation/provenance/native_build/purity_guard.diff) targets scikit-learn 1.7.2. The local Glass check separately recounts exact split gains and the recorded floating-point impurity. |
| [Five-seed sensitivity](online_resource_2/seed_sensitivity/README.md) | Checks the five fixed seeds on the archived partitions. [Fitting and scoring code](seed_analysis_source/README.md) describes the separate native runtime needed for new fits. |
| [Paired disagreement](online_resource_2/paired_seed_disagreement/) | Joins the saved query predictions and recomputes the per-comparison counts, split summaries and task summaries. The three tasks selected before acquisition and seven previously examined tasks retain their separate cohort labels. |
| [Single search in Glass](online_resource_3/README_FIRST.md) | Replays prediction paths through stored trees and checks the skipped search, joint-state restoration and withdrawal of the intervention. |
| [Component restoration in Glass](online_resource_4/README.md) | Checks the component subsets against the reference case and recovers the recorded splits and predictions. |

The portable checks read recorded evidence. Exact native refitting and timing are separate procedures tied to the Windows build and training environment described in the paper. The public metadata substitute descriptive names for workstation paths. The resource provenance records identify the original digests.

[Citation metadata](CITATION.cff) names the four authors. The [MIT license](LICENSE) covers project-authored code. [Third-party notices](THIRD_PARTY.md) retain the software licenses and the UCI dataset attributions and terms.
