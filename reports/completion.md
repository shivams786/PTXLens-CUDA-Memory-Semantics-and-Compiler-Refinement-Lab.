# GPU Memory Model Lab 2.0 completion report

**Verdict.** Working experimental platform and preliminary research artifact, ready for independent review. The bounded observation projection and isolated role probes limit the claims. No external compiler or hardware defect was established. This repository is local and unpublished.

## Scope and gates

|Gate|Assessment and evidence|
|---|---|
|A. Preservation|Main remains at bc150dd. Its previously audited 239-test baseline grew to 246 before this mission. The branch began with those uncommitted corrections preserved at 50f4b82. Fresh baseline export reproduced 246 passes.|
|B. Grounding|The literature matrix and bibliography document 14 references, competing approaches and unverified hypotheses. See research-novelty-assessment.md. Priority remains unproven.|
|C. Core|Operational under explicit bounds. Typed generation, NVCC role compilation, strict PTX extraction, Z3 execution enumeration, projection and replay ran. Clang CUDA was absent. Multi-writer and constant RMW checks now cover six additional cases. General control flow remains outside scope.|
|D. Investigation|Metamorphic, mutation, coverage, deterministic and launch reduction, triage and persistence ran. No real compiler diagnostic reduction was validated. Arbitrary branch and compiler-flag reduction remain open.|
|E. Evidence|CPU, formal and single-device comparisons completed. Coverage guidance underperformed. The hardware policy comparison tied. No independent session study, cross-device campaign or held-out efficacy test was completed.|
|F. Artifact|Source and study data, reproduction scripts, reviewed documentation, references, figures and a compiled preliminary manuscript accompany this report. The archive is produced from Git.|
|G. Verification|Internal adversarial review and regression fixes completed. There are no known open critical or high-severity findings within the claimed subset. Independent external review and hosted CI are outstanding.|

## Full catalog at 2b247d5

A clean export passed 344 tests and 5/5 CTest checks. The unpacked source distribution passed 332 host tests with 12 GPU tests deselected. An independent cold build reproduced all 51 PTX digests and all 255 case/tuple combinations. There are 49 direct CUDA refinements plus two CUDA counterparts for PTX-only operations. See [compiler validation](compiler-validation.md) for the five added probes, 4.8 million separate GPU observations, negative controls and restrictions. No general equivalence of red with atom is claimed. The subsequent [Clang comparison](compiler-validation.md) resolved the three compiler requests and checked all 51 cases with both compilers.

## Multi-writer and RMW extension

A clean export of c7350fc passed 316 tests and 5/5 CTest checks. The unpacked source passed 309 host tests with seven GPU tests deselected. The [extension results](compiler-validation.md) cover 46 bounded catalog checks, a weakened release control and 7.2 million measured observations across the six newly supported cases. These measurements are separate from the original study.

## Original study measurements

- Final source comprises 66 Python, CUDA, shell and CAT files with 7,755 physical lines including tests, comments and blanks. The release tree contains 190 tracked files including archived data and reports. There are 51 catalog inputs across eight families. The original CUDA backend handles 49, while the legacy PTX backend handles 51.
- The clean source export at a010a28 passed 289 pytest cases, zero failed and zero skipped. The previous isolated distribution run at dac4aa6 passed 285 tests, 5/5 CTest and 279 unpacked host tests with six GPU tests deselected. Four subsequent tampering tests account for the difference. All 61 completed semantic records replayed in a separate process. Ruff lint and format and clang-format checks passed. Local smoke sanitizer and Nsight Compute checks succeeded. The older shared-memory Racecheck anomaly remains documented and unsuppressed.
- The generator validated 10,000 distinct canonical programs at approximately 540/s with storage. A 50-proposal, three-seed comparison yielded mean sampled feature counts of 68 fixed, 561 random, 549.3 grammar and 337.7 feedback. Removing duplicate filtering left final feedback counts unchanged. One sampled execution is not full semantic coverage.
- The original solver allowed up to ten source events, six loads, one noninitial writer per location and twenty target events. Catalog refinement returned 40 bounded passes and eleven unsupported inputs. Eight selected generated cases also passed. Nine NVCC matrix checks succeeded. These overlap the catalog. Three Clang requests reported unavailable. There were no solver timeouts or native candidate failures in the completed study. All 15 projected metamorphic checks passed.
- Ten expected synthetic violations were detected, three mutants preserved modeled sets, one mapping was incomplete and two target edits were unsupported. Median mutation latency was 11.30 ms. The reducer preserved the projected stale read and eliminated two of six operations. This sample does not estimate general compiler-bug sensitivity. Source enumeration medians ranged from 3.66 to 26.62 ms over the five benchmark programs.
- The RTX 2050 at SM 8.6, driver 610.78, NVCC 13.3.73 completed 5.6 million counted study instances. There were 800,000 generated, 3.6 million paired scheduler and 1.2 million property-filtered observations. The generated cohort averaged 4.86 million instances per summed trial second. No unexpected generated tuple was observed. Both scheduler policies found three SB tuples per seed, with no double-initial target. All four MP benchmark variants returned only the initial pair. An optimization recommendation is unjustified without successful publication opportunities. The earlier audit, pilots and positive controls are excluded from these totals.

## Evidence, reproduction and status

Use [artifact evaluation](artifact-evaluation.md) for installation, bundle creation and exact commands. After activation run `bash scripts/research.sh replay` and `python scripts/check_study.py` to check the recorded evidence. Run `bash scripts/research.sh full` in a fresh directory for new measurements. Read [research evaluation](research-evaluation.md), [GPU validation](gpu-validation.md), [compiler validation](compiler-validation.md), [formal audit](formal-model-audit.md), [adversarial findings](final-technical-audit.md), [publication assessment](publication-readiness.md) and [limitations](limitations.md) before interpreting the results.

The dedicated branch is research/semantic-verification. Local checkpoints are 50f4b82 for the baseline, d5848d1 for the model, 44046ab for campaigns, 75aa501 for evidence integrity, 20047ee for recorded evaluation and paper, dac4aa6 for the release audit and a010a28 for cohort integrity. See c7350fc for the subsequent multi-writer and RMW extension. Use git rev-parse HEAD to identify the packaged revision, git status --short for local changes and git fsck --full for object integrity. No remote was configured or used. Nothing was pushed.
