# Independent coverage-v3 data review

**Conditional approval is granted for the frozen quality-reviewed overlay.** The approved training file contains 1,049 rows: 107 unchanged anchors and 942 expanded source tasks. Its SHA256 is `e4e9cb73956d43f974e0f5464584df6b3cb5049a9374d61cd54025b347ebcca3`; manifest SHA256 is `9a19f9a8b1abf828e39b7ce5be34511a9df79c7c0e48ac93fb5bec663e2e7eb0`. The quality policy SHA256 is `29840bb56da793e893ad0a738b88c7ce2184824442f00078087fef05b1934e37`. This approval concerns data/provenance controls, not a claim that every teacher answer is correct.

## Grouping and execution evidence

Recomputing all 10,000 source records reproduced 6,858 raw groups and 5,474 near-clone edges. Five complete components containing 14 direct MBPP matches were excluded before the eligible projection. The retained 6,882 records match the frozen source file field for field. All 100 previously scored dev tasks map to 100 dev-only raw groups, absent from SFT, preference reserve and final. All 1,600 selected examples occupy distinct raw groups across uses.

The reviewer independently checked 8,000 existing execution requests/results: both complete reference runs, the selected assertion-failing mutant with the same node list, and separately executed standalone public reference/mutant with the same sole node. All digests, interfaces, source identities, prompts and pass flags agree. No dataset code, new Docker execution, GPU or final model output was used by this review.

The v1 defect remains preserved in the JSON: deleting ineligible vertices before grouping split nine raw connected components across roles. A selected preference and final task shared a 20-node seed/Jaccard chain through two removed bridge records. Prefix joining itself passed 1,066,624 brute comparisons and 183 synthetic-set tests. Full-source v2 grouping resolves that defect; v1 is superseded.

## Fixed25-task blind semantic audit

The original 25 lowest hashes of `CodeAlign-v3-blind-review:` plus full task ID are preserved, bound to original v2 SFT1000 SHA `c7e3bb5ce56e9895630bd2014273b04831b0400321f99fac38ab86791354f7ff`. Nineteen cases have no definite contradiction, three have disclosed domain conventions, and three warrant exclusion:

- Apps_16289_I misses standard ace-low A2345 straights. It predicts High Card or Flush rather than Straight or Straight Flush. The [World Poker Tour rules](https://www.worldpokertour.com/learn/poker-hand-rankings/) and [PokerStars straight-flush rules](https://www.pokerstars.com/poker/games/rules/hand-rankings/straight-flush/) confirm the wheel case.
- Docs: Python310_29778_I exposes its complete target code in the instruction and contradicts its quiet2 silence requirement by always printing a status message. Mocked source tests do not check silence.
- Apps_2658_I supplies its complete correct implementation in the instruction. Its arithmetic is correct; its repair answer is already present in the input.

The three full group IDs, source hashes and all 25 per-case decisions appear in the JSON. Bool-as-int behavior, within-list duplicate-id ties and integer-text lexical conventions remain disclosures rather than unsupported automatic exclusions. The original sample is not redrawn after finding problems.

## Verified quality overlay

Root's broader source-only detector was independently rerun on all 10,000 records. It reproduces 357 direct copy flags in 330 raw groups. Together with the poker group, 331 raw groups are blocked. This conservative overlay covers every flag from the reviewer's stricter complete-operation scan: 28 SFT, 3 preference, 3 dev and 5 final tasks, with zero missed flags.

Whole-group filtering retains 942/294/96/192 tasks from the original SFT/preference/dev/final cohorts. SFT removes 57 answer-exposed groups and one poker-error group without replacement. The reviewed training rows and 1,242 source records equal the original artifacts with precisely those groups filtered; all 107 anchors are unchanged. Low/standard recipes preserve their update count, learning-rate choices and 25% replay parameters.

Original dev100/final200 files and raw model journals remain intact. Before new-data optimization, freeze the same primary 96/192 IDs for every baseline and candidate; primary development combines 96 clean KodCode tasks with 119 legacy repairs. Execute all original final200 prompts, use fixed 192 clean IDs for primary scoring/bootstrap, and label full200 as inclusive sensitivity. Existing baselines may be subset-analysed without editing or inventing generations. No mask may change after training outcomes.

## Limits

Finite self-tests can agree with an incorrect or underspecified source teacher, as this audit demonstrates. The exact-copy detector cannot find all paraphrased answer exposure. Hash/seed/shingle groups do not prove semantic or pretraining independence; two sampled SFT tasks both reverse sentence words. These are independent agent/CPU controls, not human expert review or a certificate of all 942 remaining targets. There are no unresolved training blockers once the precise frozen overlay and conditions above are used.
