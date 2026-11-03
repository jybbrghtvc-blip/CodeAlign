# Independent data-pipeline review: v1 defect preserved

The v1 cohort is superseded and is not approved for training. The new v2 cohort still requires independent projection/execution checks and its fixed25-task SFT semantic audit.

The substantive P1 issue was filtering source vertices before building the lineage graph. Restoring all10,000 official records produces nine connected components spanning multiple v1 roles. The largest contains1,669 raw records; its1,452 eligible members were fragmented into32 v1 groups. A selected preference source (Algorithm_37728_I) and a selected final source (Prefill_5797_I) share this full component through the explicit seed/Jaccard path in the JSON report. Two bridge records on that path were removed only because they lacked a standalone public test. A minimal seed-only example is Leetcode_20052_I → excluded Leetcode_30943_I → Leetcode_11259_I.

This was distinct from a prefix-join failure. All8,334 stored group/role assignments were independently reproduced. Brute scanning128 fixed hash-selected anchors against the corpus checked1,066,624 ordered pairs and found83 qualifying edges, with no missing prefix or length-filter matches. A further183 synthetic sets at three thresholds reproduced brute-force edge counts exactly.

Root accepted rebuilding on full raw groups before eligibility, excluding whole components touching the prior MBPP894 set, and retaining every already-scored dev component as dev-only. Full source grouping and executed-reference consistency remain finite/heuristic evidence rather than proof of specification correctness.

Two additional review requirements were accepted: strengthen new evaluator resume/cache integrity before its first model run, and require every selected mutant's node list to equal both passing reference runs. The full v2 review and blind25-task SFT inspection will be appended after the corrected cohort is frozen. No GPU, new Docker execution, or final model-output reading occurred in this review.
