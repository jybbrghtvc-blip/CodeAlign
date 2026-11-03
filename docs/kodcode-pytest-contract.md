# KodCode source and real pytest execution contract

The official [KodCode Light RL10K dataset](https://huggingface.co/datasets/KodCode/KodCode-Light-RL-10K) supplies question, solution, and pytest module text. Its dataset license is [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/); the [official project's](https://github.com/KodCode-AI/kodcode) Apache code license does not replace that data license. `configs/kodcode_light_source.json` pins the official repository commit, single 73,876,870-byte Parquet, SHA256, attribution and URLs. Dataset bytes are ignored local inputs, not executable host modules.

Core schema, without changing upstream text:

| Field | Type and role |
| --- | --- |
| question_id | Unique upstream string ID; bind to repository/revision in a local task ID |
| question | User-visible task instruction |
| solution | Complete reference Python module; never import on host |
| test | Complete pytest module; save unchanged as test_solution.py only inside Docker |
| test_info | List of declaration records: docstring, function_declaration, function_name, parameter_list |
| metadata | Struct containing original_instruction, prompt_id, row_id and seed_ids; seed_ids is a string, not Python to execute |
| version/style/subset | Dataset provenance and descriptive strata |
| r1_solution/conversations/pass statistics | Separate upstream generations/metadata; do not silently substitute these for solution or use scores to choose the final evaluation cohort |

Example IDs are Filter_36434_I and Filter_28763_I; each has one declared function and a metadata prompt_id/row_id/seed_ids record. Keep original question/solution/test/test_info/metadata hashes in normalized records. Canonical AST fingerprints can support grouping; they must not overwrite original source text.

## Build the pinned execution image

`scripts/prepare_pytest_wheels.py` downloads five inert pure-Python wheels from their official PyPI file URLs, verifying both size and SHA256 from `configs/pytest_wheels.json`. It does not install or execute them on the host. The [pytest 9.0.3](https://pypi.org/project/pytest/9.0.3/) version and all dependencies are exact and hashed. Linux Python >=3.11 is asserted in the Dockerfile so old-Python/Windows conditional dependencies cannot be silently omitted.

```sh
python scripts/prepare_pytest_wheels.py
docker build --network=none --pull=false -f docker/pytest/Dockerfile -t codealign-pytest:9.0.3 .
docker image inspect codealign-pytest:9.0.3 --format '{{.Id}}'
```

The Dockerfile-specific ignore file limits the context to pinned wheels and the lock file. Build uses the original Python base digest and offline `--no-index --require-hashes` installation. Copy `configs/pytest_execution.template.json` to `configs/pytest_execution.json` and replace its placeholder with the verified immutable image ID/digest. A tag alone is refused. Preserve Dockerfile, base digest, wheel manifest/lock, build image ID, architecture, Python version and runner SHA in the qualification protocol. This executor deliberately does not build the image.

## Runtime API

```python
from codealign.pytest_runner import run_pytest
full = run_pytest(code, test_code, config=cfg)
public = run_pytest(code, test_code,
    selected_node_ids=['test_solution.py::test_name'], config=cfg)
```

Both supplied strings travel in stdin JSON. Only the container writes `/tmp/solution.py` and `/tmp/test_solution.py`. Real pytest collects the module, runs its fixtures/parametrization/exception checks, and reports setup/call/teardown using its [documented hooks](https://docs.pytest.org/en/stable/reference/reference.html#hooks). No AST assertion flattening or fixture substitute is used. The original assertion runner and `configs/execution.json` are unchanged.

Runtime retains network none, no host mounts, read-only root filesystem, uid 65534, pids 16, CPU 3s, wall 8s, memory 256MiB, output 64KiB and 16MiB private tmpfs. Plugin autoload is disabled and PYTHONHASHSEED=0 is set before interpreter startup. Pytest's own built-in fixture plugins remain enabled. Source modules are limited to 64KiB each; the default collected-node budget is 64. Unsupported dependencies, excessive resources, collection problems and empty collections receive no passing credit.

Every collected node has node_id/status/passed/phases. Status distinguishes pass, assertion-style test_failure, runtime_error, skipped, xfail, xpass, deselected and incomplete_execution. A pass needs all three phases completed and passed. Module collection failure/skip cannot become a suite pass. Exact selected IDs may include parametrized IDs; missing IDs are invalid_selection. Deselected nodes remain visible and never receive credit.

For full reference qualification require `status == 'pass'` and `all_collected_passed is True`, with nonempty collected nodes and no skips/xfails. For a separate selected public-node execution require `requested_all_passed is True`; do not confuse that scoped result with the entire suite. A selected run can have deselected nodes, so all_collected_passed stays false. Killed or invalid-output workers return nodes=[] and both pass flags false. Runtime/collection/resource failures cannot serve as assertion-failing logical negatives.

The tests have CPU contract cases and opt-in genuine Docker cases:

```sh
python -m unittest discover -s tests -p test_pytest_runner.py -v
CODEALIGN_RUN_PYTEST_DOCKER=1 python -m unittest discover -s tests -p test_pytest_runner.py -v
```

The second command must be run after image construction and config pinning. CPU mocks are not evidence that real pytest tests execute successfully.

## Eligibility and noise controls to freeze before model outputs

Use original source fields and static AST checks to discover supported modules/imports. A stdlib/pytest/solution-only profile has substantial headroom, but static acceptance is not execution qualification. Freeze allowed imports, size/token caps, minimum collected-node/assertion counts, deterministic group selection order, mutation families/limits, and split rules before reference/model results. Group by source seed lineage, exact instruction/reference AST and declared similarity policy before splitting, and deduplicate against all existing training/development/evaluation sources. Do not replace failures with arbitrary later questions unless a bounded replacement order was predeclared.

Run the unchanged reference through the entire real pytest module at least twice, requiring identical collected node IDs/statuses, full completion and no skip/xfail/deselection. Run each mutant on the unchanged full module; require an assertion failure and no runtime/collection/resource failure. Public weak evidence is the first qualifying failed collected node in fixed order, executed separately for both reference and mutant. Keep the whole original module available in the container for genuine imports/fixtures even when selecting a node. Freeze pair selection before independent candidate-audit outcomes.

Full-test reference pass proves agreement with the supplied tests only. Synthetic source instructions, solutions and tests may share the same error; examples can contradict their stated domain, and complexity requirements are usually not established by finite tests. Before accepting a large cohort, draw an ID-hash/random blind audit from the qualified pool, stratify source families if predeclared, compare instruction versus reference and tests, and record exclusions and noise counts. That audit is a separate static check, not a human expert review or a held-out model score. Preserve all preselection and rejection evidence; never infer that 1000 source questions are correct simply because their self-tests passed.
