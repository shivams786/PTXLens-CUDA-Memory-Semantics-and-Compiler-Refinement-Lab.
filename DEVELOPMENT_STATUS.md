# GPU Memory Model Lab — development status

## Current state

## Publication candidate 0.1.0

Prepared for GitHub review. Local verification used fresh Git clones and new virtual environments on Ubuntu 24.04 under WSL2. No remote workflow, tag, upload or public release was performed. See [clean reproduction](docs/reproduction.md) and [the requirements audit](docs/acceptance.md). Historical logs and raw GPU records are intentionally outside the tree.

### Reproducibility fixes

* Added the package description, README, license metadata, Python module entry point and source manifest. Strict Twine checks had failed for both initial archives. The rebuilt wheel and source distribution passed. An isolated core-only wheel install loaded all 51 inputs, verified the packaged template, rules, license and CAT model, and exercised both entry points.
* Removed the hidden dependency on the results directory in the PTX audit. Fresh records are still required. Cold-cache host testing exposed a global subprocess mock that intercepted Matplotlib font discovery. The test now isolates that mock to the runner.
* Added tested Linux x86-64 Python 3.12 constraints, pinned the CI action revisions, and separated host validation from the wheel and source checks. The bootstrap uses Python packaging tools already available on the system. Git excludes generated results, profiles, local environments and distributions.

### Clean verification evidence

* Fresh host environments on Python 3.11.18, 3.12.3 and 3.13.18 passed lint, formatting, compilation, CMake host checks and strict documentation builds. Each host-only run passed 174 tests with 61 live Herd checks skipped and four GPU tests deselected. The unpacked source archive produced the same host result.
* With Herd7 7.59 and the RTX 2050 available, pytest passed 239 tests and the GPU CMake preset passed 5/5 CTest entries. Both smoke binaries passed memcheck. Both collectors passed memcheck, Racecheck, synccheck and initcheck. Nsight Compute collected both profiles. The dashboard opened a fresh report with one GPU record. The separate MP_shared Racecheck caveat below still applies.
* The clean PTX-only campaign ran 10,200,000 catalog instances and 8,600,000 separate-warp instances, with zero historical inputs. All 323 model decisions agreed. The catalog had zero target hits and the placement run had 6,057 hits, all within the predicted sets. Counts from the earlier campaign remain historical.
* The separate 100-case collection campaign ran 2,000,000 valid instances with zero alerts. Verification matched 564 binary batches and used exact host fallback for 36 batches. The two fresh campaigns total 20,800,000 valid instances. Smoke, diagnostic and unit-test launches are excluded from that total.

## Project requirements audit — completed for the recovered brief

The complete original brief was available. The expanded planning drafts were limited to their first 20,000 characters. The [requirements audit](docs/acceptance.md) maps the visible requirements to code, test evidence and limitations. No missing component was identified in the original user brief after the changes below. This is a local assessment on the RTX 2050.

### Changes and acceptance evidence

* Added optional GPU aggregation after the measured kernel. Per-block histograms reduce binary tuples. A nonbinary value forces an exact host recount of the entire batch. Verification mode compares counts, invalid rows and same-SM totals with the raw rows. Host aggregation remains the default.
* Ran all **100 supported backend/input combinations**, 49 CUDA and 51 inline PTX, for 200 trials and **2,000,000 valid instances**. GPU and host counts matched on 564 binary batches. The other 36 batches used the host fallback. Zero invalid rows, incomplete executions or observed forbidden outcomes. All 51 fresh PTX state sets were checked against live Herd7 and the independent enumerator. The separate v3 replay also rechecked 55,600,000 previously saved instances.
* Added checks on saved trials, tuple values, alerts, timing, frequencies, collector accounting and companion CSV files. Replayed the original 147 records, the 51 v3 cases and 43 variants, eight shared records, 100 new verification records and two new timing records. Six v3 SC targets changed from unknown to forbidden. Each had zero observations. No historical records were rewritten.
* Added a regression comparison export, logarithmic rare-event plot, convergence panel, order heatmap, scope, placement and backend comparisons, and a matrix of stored classifications versus observations. PNG and SVG figures, interactive HTML, CSV and Markdown were regenerated. Streamlit loaded 147 historical records.
* The separate SB_different_blocks performance comparison covered another 4,000,000 valid executions. Across two million instances per mode, collection took 16.11 ms with GPU aggregation and 66.11 ms on the host. This short sequential comparison does not establish a general speedup. Nsight Systems and Nsight Compute observations are documented in the audit.

### Final checks

* 237 pytest tests passed. GPU-preset CTest passed 5/5 and host-only CTest passed 1/1. The first CTest run caught a test counting barriers in the new collector. The revised assertion checks the actual measured kernel and verifies collection follows device synchronization.
* Memcheck, Racecheck, synccheck and initcheck passed on the collector smoke runs on both backends. The fresh MP_shared diagnostics reproduced the documented 10 warnings and 10 separate-warp errors per backend. No suppression was applied. The RMW and ordered controls were clean.
* Doctor, SB inspection across CUDA/PTX at O0/O3, both basic profiles, full collector profile, Ruff checks and formatting, clang-format, compileall, pip check and strict MkDocs passed. The initial non-isolated wheel build lacked setuptools. A standard isolated build succeeded. The installed wheel listed 51 tests, ran Herd7, replayed 100 records and executed a 1,031-instance CUDA collector test.
* Primary local evidence is in reports/acceptance, build/acceptance and reports/acceptance-evidence.zip. The fresh run procedure is in docs/acceptance.md. Use a new output directory when repeating a campaign. The audit script rejects duplicates. Remote CI, additional GPUs and native Linux remain unverified.

## Independent Racecheck classification — complete

**The reported MP_shared conflicts are false positives for CUDA C++ and PTX data races on the inspected binaries.** The unsuppressed diagnostic still exits 9. Both words have full-width atomic accesses between threads in the same block. Plain initialization precedes the block barrier. Both operations on each word have scope covering their peer and use the same proxy. These facts exclude a data race under [CUDA C++ 13.3 section 5.7.4](https://docs.nvidia.com/cuda/archive/13.3.0/cuda-programming-guide/05-appendices/cuda-cpp-memory-model.html) and [PTX ISA 9.3 sections 8.7–8.7.1](https://docs.nvidia.com/cuda/archive/13.3.0/parallel-thread-execution/index.html#memory-consistency-model). This conclusion is specific to these accesses. NVIDIA has not confirmed an internal tool defect.

### Independent evidence

* Added experiments/racecheck_min.cu, a standalone one-word, one-block CUDA reproducer. Both atomic readers saw the only release store in the diagnostic matrix. Compute Sanitizer 2026.2.1.0 still reported four byte warnings for reader 2 and four byte errors for reader 32. The separate default analysis run aggregated four byte hazards into one error.
* The five-program comparison in scripts/reproduce_racecheck.py produced identical kernel instruction encodings for race-free relaxed CTA PTX and deliberately racy weak PTX on sm_86. Racecheck flagged both and also flagged the distinct release/acquire implementation. Adding a second barrier to the weak control produced clean reports and both readers saw 1. See [analysis and reproduction](docs/racecheck-minimal.md) and build/minrace/summary.json. Source, logs, PTX and SASS are preserved under build/minrace. No suppression was introduced.
* Repeated both full shared audits. The original still gives 10 same-warp warnings and 10 separate-warp errors per backend in analysis mode. Memcheck, initcheck and synccheck passed. The RMW control passed all 20 invocations and both ordered controls passed Racecheck and synccheck. Evidence is in build/shared-aligned and build/recheck-*.log.

### Verification

Both python -m pytest and direct pytest passed 225 tests. Fixed the new test module's import path after direct pytest initially failed collection. All three CTest entries passed. Both smoke memchecks and both Nsight Compute profiles succeeded. Ruff checks, formatting and strict MkDocs passed. The standalone source and evidence are bundled in reports/racecheck-reproducer.zip. The complete Herd7 audit rechecked 51 cases against saved samples and regression checked 147 original, 51 v3, 43 placement and eight shared records. The minimal reproducer and shared sanitizer runs were fresh. No native campaign totals were changed.

## Historical shared-memory Racecheck follow-up

**Partial resolution.** Fixed a shared-word layout issue and added a clean concurrent diagnostic. The original MP_shared load/store experiment still triggers Compute Sanitizer 2026.2.1.0 on the RTX 2050. No suppressions or forced synchronization were added to the experiment.

* Reproduced the historical 10 CUDA and five PTX warnings. Isolated sm_86 disassembly showed that ptxas combined the two adjacent shared words into LDS.64 and STS.64 in the inline PTX kernel. Shared words now have 16-byte alignment. I verified separate 32-bit accesses and a block barrier after initialization. Byte traces identify only the two measured words at offsets 0–3 and 16–19.
* With the new layout, Racecheck reported **10 same-warp warnings and 10 separate-warp errors per backend** over 513 instances per placement. The original diagnostic returns exit 9. The accesses meet the [PTX 9.3 section 8.7](https://docs.nvidia.com/cuda/archive/13.3.0/parallel-thread-execution/index.html#memory-consistency-model) criteria for mutually strong accesses. The evidence suggests a difference between instruction-level hazard reporting and PTX data-race semantics. No tool defect is confirmed.
* Added experiments/MP_shared_rmw.yaml outside the 51-case campaign. It uses release exchanges and acquire zero-adds with no extra rendezvous. Racecheck reported zero errors and zero warnings on both backends in both placements. Memcheck, initcheck with all address spaces and synccheck passed on the original and RMW programs. Ordered warp controls passed Racecheck and synccheck, returning 11 throughout.
* Herd7 7.59 and the independent PTX reference matched source interleavings for the RMW control. Its three permitted reader tuples match MP_shared. Eight fresh native records cover 1,600,000 valid instances with no forbidden tuple. The observed distributions differ substantially. The RMW control cannot replace load/store measurements.

### Verification and reproduction

Passed 222 pytest cases, all three CTest entries, Ruff checks and formatting, and strict MkDocs. Both smoke memchecks passed and Nsight Compute collected both profiles. Regression rechecked 147 original, 51 v3 catalog, 43 v3 placement and eight fresh records. The 51-case formal audit rechecked the saved v3 GPU data. Only the shared programs needed new GPU measurements.

See [the shared-memory investigation](docs/shared-racecheck.md) for trace interpretation, raw counts and commands. Run python scripts/shared_audit.py rmw for clean concurrent checks, python scripts/shared_compare.py for the native comparison and python scripts/shared_audit.py original separately for the outstanding diagnostic. Evidence is in build/shared-aligned/{original,rmw}/summary.json, build/shared-native, reports/shared-formal, build/shared-final.log, build/shared-cmake.log, build/shared-ordered.log and build/shared-docs.log. Pre-alignment evidence remains under build/shared-audit.

## PTX catalog validation v3 — 51 of 51

All seven remaining inputs now compile and run on the RTX 2050. The six seq_cst programs follow the [CUDA 13.3 Atomics ABI](https://docs.nvidia.com/cuda/archive/13.3.0/ptx-writers-guide-to-interoperability/atomic-abi.html). Each access has a leading same-scope SC fence followed by an acquire load or relaxed store. CO_thread uses relaxed CTA scope for an isolated single-role word. This widening relies on having no other participants. SC RMWs and general thread-scope mappings remain unsupported outside this catalog.

### Independent validation

* Herd7 7.59 and the independent PTX 9.3 reference agreed on all 323 candidate case/tuple decisions, including 255 permitted and 68 excluded. The default oracle resolved 265 decisions with no discrepancies and left 58 unknown. The catalog has 18 permitted and 33 excluded targets.
* For the seven additions, a separate search of original source interleavings matched both lowered models on 46 decisions. All seven targets were excluded. The CAT constraints were sufficient without adding case-specific exceptions. A negative test removed the SB fences and exposed 00. A displaced fence preserved the instruction counts but failed the new adjacency check.
* The fresh GPU audit covered 51 catalog records (10,200,000 instances) and 43 multi-role separate-warp records (8,600,000). The seven additions accounted for 2,600,000 instances and zero target hits. CO_thread always read 1. Separate warps exposed seven IRIW_seq_cst tuples but MP_seq_cst never observed a set flag. No claim about unobserved behavior follows from these counts.
* The audit also checked 66 historical PTX records (36,800,000 instances). All 55,600,000 audited instances fell within the model. Historical SB_different_blocks had seven permitted hits. Fresh separate-warp RMW_red had 6,118 permitted hits. The v2 supplementary samples are excluded from these totals.

### Verification and reproduction

Passed 219 pytest cases and all three CTest entries via make gpu. Ruff checks, formatting and strict MkDocs passed. Regression checked 147 original, 51 fresh and 43 supplementary records. The CLI compared IRIW_seq_cst to its fresh PTX result. Compute Sanitizer memcheck found zero errors on both smoke binaries. Nsight Compute collected metrics on both. The separate shared-memory Racecheck investigation below was not repeated.

See [catalog validation](docs/catalog-validation.md) for reproduction and per-case results. Run python scripts/validate_pairs.py to recheck saved samples. Evidence includes reports/v3-validation/summary.json, the adjacent 51 sets of litmus, Herd and JSON files, build/v3-gpu, build/v3-warps, build/v3-final.log, build/v3-cmake.log, build/v3-audit.log, build/v3-docs.log and build/tool-check. Previous campaign directories are preserved.

## Historical PTX catalog validation v2

Expanded the opt-in Herd7 model from 11 to all 44 inline PTX configurations across eight families. The separate finite checker and Herd7 agree on 277 bounded case/tuple decisions, with 216 permitted and 61 excluded. The default oracle resolved 219 of those decisions with no conflicts. The other 58 remain unknown in that oracle.

The fresh campaign produced 8,800,000 valid instances. A separate placement experiment added 7,400,000. The audit also checked 36,800,000 matching historical PTX instances. All observed tuples were within the corresponding predicted sets. See reports/catalog-validation/summary.json. Of 44 designated targets, 18 are permitted and 26 excluded under this projection.

### Findings

* The CAT model and the independent local-history enumerator now cover SB, LB, MP, IRIW, WRC, RWC, coherence and RMW. The previous target and two-register assumptions missed important checks. Tests now compare hand-derived complete sets and detect six deliberately weakened rules, including loss of the IRIW observation prefix and the release sequence through an RMW.
* Herd rejected the original CAS expected-operand syntax. Private initialized expected cells now recover the old values. Competing CAS and exchange return only 01 or 20. Scoped opcode inventories matched all 44 fresh and 37 supplementary kernels.
* The fresh catalog had zero target hits. All 37 same_block inputs produced one tuple each. Moving roles to separate warps within the same CTA increased distinct case/tuple pairs from 37 to 101 and yielded 6,090 permitted RMW_red hits in 200,000 instances. This is a sequentially possible result. Placement affects coverage and absent hits cannot rule out weak outcomes. The historical sample contained seven permitted cross-block SB hits.
* The historical 66 PTX records are a subset of the original campaign. Neither fresh campaign changes the original results totals. The separate-warp audit checks its own exact digests and retains the canonical formal guard.

### Verification and reproduction

Passed 196 pytest tests, three CTest entries via make gpu, Ruff checks and formatting, and strict MkDocs. Regression checked 147 original, 44 fresh and 37 separate-warp records. Both CLI options --catalog and --pairs ran successfully. Compute Sanitizer memcheck reported zero errors on both smoke binaries and Nsight Compute collected metrics on both. The separate shared-memory Racecheck finding below was not rerun.

See [catalog validation](docs/catalog-validation.md) for assumptions, the NVIDIA ISA reference and commands. Run python scripts/validate_pairs.py to recheck the existing data without adding trials. Evidence includes build/catalog-final-tests.log, build/catalog-cmake.log, build/catalog-audit.log, build/catalog-docs.log, build/tool-check and reports/catalog-validation. The original 11-case report is retained separately.

## Historical validation v1 — SB and MP

Herd7 7.59 and the independent PTX ISA 9.3 enumerator agreed on **44 of 44 case/tuple decisions**. Eleven reviewed inputs reduce to four distinct programs. The checker found 41 permitted and three excluded case/tuple combinations. The SC-fenced SB test excludes (0,0). Both release/acquire MP variants exclude (1,0). Relaxed SB and MP each admit all four tuples under the reviewed assumptions.

The comparison used the [NVIDIA CUDA 13.3 PTX ISA archive](https://docs.nvidia.com/cuda/archive/13.3.0/parallel-thread-execution/index.html#memory-consistency-model) matching the compiler's .version 9.3. The reference in gmml/ptx_reference.py enumerates read sources and both SC fence orders from operations, independently of CAT, expected labels and observations. It shares the input schema. This validates the restricted projection within the stated assumptions. It provides no third-party certification or general PTX proof.

### Findings and fixes

* No disagreement required changing the original CAT. Its fence-cycle constraint matches explicit fence-order enumeration here. The omitted observation-prefix relation adds no relevant same-location constraint for these four programs. See [derivation and limitations](docs/ptx-validation.md).
* The prior comparison inspected only the target. The pairs adapter now checks exact state membership, register ownership, predicate and observed non-target tuples. Temporary removal of either NoStale or FenceOrder produced the expected discrepancies. The unmodified model passed. Output includes per-choice rejection reasons.
* A fresh build checked instruction qualifiers and counts in all 11 inline PTX kernels. Two 100,000-instance trials per test produced 2,200,000 valid executions. All observed tuples in these and 33 matching historical PTX records (30,200,000 instances) fell within the model. Seven historical cross-block SB (0,0) hits were permitted. The fresh runs saw none. The separate fresh records under build/pairs-gpu are excluded from the original campaign totals.
* Full verification passed 113 pytest cases, all three CTest entries, Ruff and strict MkDocs. The focused 25-test rerun passed after import sorting. Regression checked 147 campaign records and 11 separate fresh records. Both CUDA and inline PTX smoke memchecks reported zero errors. Nsight Compute collected metrics on both. This rerun did not repeat the separate shared-memory Racecheck investigation below.

### Reproduction and evidence

The scripts now reproduce v2. For the archived v1 results see reports/ptx-validation/summary.json and the adjacent per-case .litmus, .herd and .json files. Raw verification logs include build/isa-tests.log, build/isa-cmake.log and build/pairs-audit.log.

## Post-enable verification — 20 December 2026, Windows local time

**Both Windows access blockers are resolved.** The Windows GPUDebugger EnableInterface DWORD read back as 1. The RTX 2050 on driver 610.78 provided actual counters inside Ubuntu WSL2. The owner enabled access. This rerun did not change host policy. Previous failure logs were retained in build/pre-enable.

| Check | CUDA | Inline PTX |
|---|---|---|
| Compute Sanitizer memcheck, MP_ar | 513 instances, 0 errors | 513 instances, 0 errors |
| Nsight Compute basic, first MP_ar launch | 8 passes, 7.01 µs | 8 passes, 7.17 µs |
| Registers per thread | 18 | 16 |
| Achieved occupancy | 24.58% | 25.10% |
| Separate LaunchStats run | Metrics collected | Metrics collected |
| MP_shared memcheck, initcheck, synccheck | 0 errors each | 0 errors each |
| MP_shared Racecheck | 10 warnings, 0 errors | 5 warnings, 0 errors |
| Ordered control Racecheck and synccheck | 0 warnings, 0 errors | 0 warnings, 0 errors |

The previously blocked compiler-instrumented CUDA memcheck binary also completed 1,024 instances with zero errors. Each basic profile ran the first 512-block launch with 128 threads per block. Occupancy and partial-wave recommendations concern this tiny smoke kernel. These measurements cannot rank the backends or explain the earlier store-buffering frequencies.

### Historical Racecheck finding

The extended MP_shared checks each covered 513 instances over five batches. Racecheck returned exit 9 on both backends under --error-exitcode 9. The reports identify overlapping reads and writes on the two shared locations during the measured region. The generated PTX for both backends shows bar.sync after initialization and block-scoped acquire loads and release stores. All 513 readers on each unmodified run returned (0,0), so none observed the published flag. These were concurrent accesses by design. The warning counts are aggregated reports, not counts of prohibited outcomes.

A separate control inserted __syncwarp(0x5u) between the writer and reader on lanes 0 and 2. All 513 instances per backend returned (1,1) under both checkers. The warnings disappeared. This isolates the finding to the unordered access window. It does not prove a sanitizer false positive or validate every possible schedule. No warning was suppressed. The original experiment remains unchanged because adding that rendezvous would force publication and change the question being tested. See [NVIDIA Racecheck severity levels](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html).

### Regression and evidence

* Doctor launched the smoke kernel and found Herd7. Pytest passed 102 tests with no skips. CTest passed all three entries. CMake found the build current. Ruff passed.
* Regression rechecked 147 stored records. The separate audit rechecked 44 follow-up records covering 64,000,000 instances. Reports were regenerated. The historical total of 107,000,012 valid instances is unchanged. This verification did not repeat the full campaign.
* Run bash scripts/check-tools.sh for the primary tool checks and python scripts/racecheck_control.py for the isolated ordered comparison. Primary logs are in build/tool-check. Extended logs, the local extended runner, ordered sources, doctor output, CMake log and pytest log are in build/post-enable. Generated artifacts are ignored by Git.

## Prior store-buffering investigation

Installed herdtools7 7.59 in the existing Ubuntu OPAM switch herdtools7. The CLI now discovers the executable there or on PATH. Ran the experimental PTX pairs CAT model through Herd7 on 11 digest-checked SB and MP tests. The live checks distinguish the four outcomes of relaxed SB from the three outcomes of paired SC fences and release/acquire MP. The translator uses C syntax for event tags and a dedicated model. The subsequent independent check above covers these four program shapes. The default general formal command still reports unsupported without a validated binding. See [model boundaries](docs/models.md).

The original 101 main records had 50 forbidden, 37 unknown and 14 allowed targets according to the local checker. All 87 records placing roles in the same warp returned a single tuple each. All 14 cross-warp or cross-block records returned multiple tuples. The earlier lack of hits cannot establish impossibility.

Added equal-size padded layouts, uniform mirrored SB dispatch, a 32-record sweep and two matched replication sets. The original compact path remains available. Checked the generated SASS for the relaxed and fenced paths. In the sweep there was one PTX (0,0) in 500,000 separated uniform cross-block instances. In the separate four-million-instance cells using this placement and dispatch, the measured counts were as follows.

|Target|CUDA 4 bytes|CUDA 128 bytes|PTX 4 bytes|PTX 128 bytes|
|---|---:|---:|---:|---:|
|Relaxed (0,0)|0|2|0|6|
|Nonzero initial (9,7)|0|1|0|3|
|SC fences (0,0)|0|0|0|0|

All 13 new hits used separated addresses. The nonzero controls rule out untouched zero-filled slots as a complete explanation. The rare-event samples do not identify a specific cache mechanism. The new sweep and replications total 64,000,000 valid GPU executions. A template change during the adjacent run caused a stale compiler process to fail before the CUDA half. Reran that half from a fresh process. No duplicate records were counted.

* **147 records and 107,000,012 valid instances** including controls. Zero invalid, zero incomplete, zero oracle alerts. Regression checked all records. The independent CSV/trial audit checked all 44 follow-up records. Source results are under results/probe, results/replication and results/adjacent. The audit is reports/sb-audit.csv.
* Pytest passed 102 cases including 11 live Herd checks and two GPU integrations. Rebuilt with CMake and Ninja. All three CTest entries passed. Doctor found Herd7 and executed the GPU smoke test. Regenerated the combined report and loaded 147 records in Streamlit AppTest.
* The initial NVIDIA tools failures were resolved in the post-enable verification above.
* See [follow-up analysis and reproduction](docs/followup.md). Use python scripts/audit_sb.py to recheck counts. Run bash scripts/check-tools.sh to verify host access. Raw logs are in build/tool-check. A process exit of 1 indicates failed verification.

## Initial verification before the follow-up

* Ubuntu 24.04.5 on WSL2, Python 3.12.3, GCC 13.3, CMake 3.28.3, Ninja 1.11.1, CUDA 13.3.73, NVIDIA driver 610.78, SM 8.6 with 4096 MiB.
* Generated and validated 51 catalog cases. Compiled 49 CUDA and 44 inline PTX variants. The other combinations are explicitly unsupported. Both backends executed the initial CO_rr smoke run with 1,024 valid instances. Doctor executed a single-thread atomic check.
* CMake/Ninja built two additional smoke executables. CTest passed host, CUDA and PTX. Pytest progressed from 78 to 85 to 88 passing tests including GPU integration. After the final CLI annotation change, reran the three record tests and checked all 103 records with the positional regression command.
* Ruff, strict MkDocs, pip check and wheel build passed. A test install listed 51 cases. The corrected Streamlit AppTest loaded 103 records. Local CI equivalents ran, hosted GitHub Actions did not.
* Generated PTX, cuobjdump SASS and nvdisasm output. Compared SB_relaxed on both backends at levels 0 and 3, corrected an instruction matcher that counted std and regenerated the comparison in build/inspection.txt. Nsight Systems captured two MP_ar launches in build/profile.nsys-rep.
* Main campaign generated 93 records of 200,000 instances and eight of 3,000,000. None of the designated targets occurred. The separate Control_chain returned (-7,2,5,5,5,0) on 200,006 instances per backend. Total including controls is **43,000,012 valid**, zero invalid, zero incomplete and zero oracle alerts. Zero observations cannot establish impossibility.

Read [findings](docs/findings.md), [method](docs/index.md) and [classification limits](docs/models.md). Local artifacts are excluded from Git. The results directory contains per-run JSON and CSV. Reports include reports/report.md, reports/statistics.json, reports/summary.csv, reports/pairs.png and reports/interactive.html. Build logs and compiled artifacts remain in build.

## External blockers and limits

* Herd7 is now available. The bounded model covers all 51 digest-pinned inputs. CO_thread relies on isolated storage. General NVIDIA semantics and third-party review remain outside this validation.
* The original shared load/store diagnostic retains same-warp warnings and separate-warp errors classified above as false positives for this specific atomic test. The independent RMW control and primary smoke tool checks pass.
* Only the local WSL2 GPU was verified. Additional architectures, native Linux, CPU to GPU handoffs and multi-GPU behavior remain unverified. System scope uses GPU participants. SM placement is sampled. Same-warp branch serialization limits coverage.
* GPU histograms support binary tuples. Other values use a full host recount. The measured kernel stays free of collection atomics. No claim of exhaustive weak-memory enumeration or isolated performance benchmarking. The bounded oracle leaves unresolved cases unknown.
* Recreate the project environment using scripts/bootstrap.sh after moving the checkout or clearing a temporary environment.

## Resume in WSL

```bash
export PATH="/usr/local/cuda/bin:$PATH"
bash scripts/bootstrap.sh
source ~/.venvs/gmml/bin/activate
gmml doctor
python -m pytest -q
make gpu
gmml regression results
gmml report results
```

To repeat the measurements run python scripts/campaign.py and python scripts/controls.py. Each run adds new records. Keep original data separate when comparing totals.


## Independent review of bc150dd

Fresh tracked export and isolated Python 3.12 installation reproduced 239 passing tests. Separate synthetic probes exposed an impossible literal read missed by regression, a relabelled result accepted in analysis and a successful exit on a live model alert. The corrected local tree closes those paths, checks trial arguments and executable identity, and rejects malformed native arguments. See reports/final-technical-audit.md for A1–A15.

* Full local pytest passed 246 cases. With Herd hidden and GPU tests deselected, 179 passed, 62 skipped and 5 were deselected. CTest passed 5/5. Formatting, lint, compileall, strict docs, both distributions, isolated core wheel and unpacked source checks passed.
* Both backend catalogs ran on the RTX 2050 using NVCC 13.3.73. The 100-record catalog covered 20 million instances. 752 batches matched raw host aggregation and 48 fell back to host. The PTX model matched all 255 permitted states across 323 candidates. The separate-warp pass observed 5,516 RMW_red targets.
* Delayed cross-block publication produced 25,510 successful flag observations with no stale payload. Separated uniform SB produced rare initial-value pairs including nonzero controls. See reports/gpu-validation.md for separate runs and evidence hashes.
* Smoke Compute Sanitizer and Nsight Compute checks passed. The original shared test still reports hazards on both backends. One-word relaxed and deliberately weak controls have the same kernel instructions here. Ordered and RMW controls passed. No suppression was added.
* reports/publication-readiness.md gives a conditional experimental release recommendation. reports/research-gap-analysis.md reviews overlap. Raw evidence is private under build/final-audit. No commit, remote, push or publication was made in this review.
## Semantic verification branch

Preserved the audited local corrections in 50f4b82 on research/semantic-verification. A fresh export of that revision passed all 246 tests in WSL. Main remains bc150dd. Ubuntu 24.04.5, Python 3.12.3, GCC 13.3, CMake 3.28.3, Ninja 1.11.1, CUDA 13.3, driver 610.78, RTX 2050 sm_86 with 4096 MiB. Installed Z3 4.13.4.0 in the isolated Python environment. The first role probes are compiling and being checked against the existing PTX history model. Scope is straight-line global single-writer programs, separate from the concurrent measurement kernel.
### Generation, compilation and triage

The 40 supported catalog probes compiled, matched the independent per-location PTX histories and passed target inclusion. Eleven configurations were explicitly outside the new source subset. The NVCC matrix yielded nine bounded passes and Clang CUDA was unavailable. Fifteen projected transformations passed. The synthetic run returned ten violations, three equivalent results, one incomplete mapping and two unsupported cases. Recompiling a padded synthetic MP violation reduced six operations to four. The final generator run validated and persisted 10,000 distinct candidates. Hardware campaign and independent evidence checks are in progress. Use bash scripts/bootstrap.sh and activate ~/.venvs/gsv when GMML_ENV points there.
### Verification and study snapshot

Final generator settings produced 10,000 unique programs in 18.518 seconds including database writes. The eight selected generated cases completed 800,000 valid observations. The matched scheduler study ran 3.6 million instances and the property-filtered MP benchmark 1.2 million. Feedback lost on sampled feature coverage. Adaptive scheduling tied the fixed policy. Evidence replay accepted 40 catalog, 13 completed synthetic and eight generated bundles. The revised reducer rechecked the projected violation. Local full pytest passed 285 cases, CTest passed 5/5, smoke sanitizer and Nsight Compute checks passed, and the dashboard loaded the existing 147 records plus the research database. See research/results.json and reports/research-evaluation.md.
## Final research verification

Automatic approval review temporarily hit a session usage limit. The requested local commits resumed after availability returned. The first separate wheel environment failed because pip found source metadata through PYTHONPATH. The corrected check unsets that variable and forces installation. The isolated wheel loaded its 51 inputs and replayed 61 completed records after installing the solver. Strict Twine and MkDocs checks and 279 unpacked host tests passed at dac4aa6. A further review found the archive checker could accept changed summary labels or a duplicated cohort. Four tampering regressions and stronger binding checks landed in a010a28. A clean export passed all 289 tests and offline replay. Tectonic produced paper/main.pdf. See reports/completion.md for measured gates, reports/artifact-evaluation.md for exact reproduction and reports/limitations.md for open scope. The main branch was preserved and no repository was published.
## Multi-writer and RMW extension in progress

Inspected NVCC probe output for add, CAS and exchange. Added a separate symbolic event-order encoding for repeated stores and RMWs and extended PTX parsing. Differential, replay and hardware checks pending.
### Differential validation

46 NVCC O3 sm_86 probe checks completed, including CO_rw, CO_ww, RMW_add, RMW_compare, RMW_exchange and RMW_release_sequence. Source and parsed PTX matched Herd7 7.59 with the reviewed CAT and separate finite histories on all projected tuples. Weakening the release store admitted two extra tuples in both target Z3 and the separate Herd input. The first comparison helper attempted to compare tuples with strings. Normalized the Herd output before rerunning. All 26 new focused tests passed. GPU trials in progress.

### GPU and integration checks

The RTX 2050 completed 36 runs covering six cases, two backends and three placements. All 7,200,000 measured observations were valid and within the compared register sets. Of 288 batches, 96 had verified GPU reductions and 192 required exact host recounts. The full suite passed 315 tests before the archive consistency test was added. All 27 focused tests including that test passed. CTest passed 5/5. CUDA and PTX smoke checks passed under Compute Sanitizer and both Nsight Compute runs collected metrics. The original 61 completed bundles replayed. See reports/compiler-validation.md for exact commands and qualifications. Clean archive verification pending.

### Extension verification complete at c7350fc

A clean Git export passed 316 pytest tests with no skips, compiled both GPU smoke executables and passed 5/5 CTest checks. Strict MkDocs, wheel and source builds, Twine and installed wheel checks passed. The unpacked source distribution passed 309 host tests with seven GPU tests deselected. The installed distribution replayed all 61 completed original records after solver installation. Ruff lint and format, clang-format, pip check, research replay and the standalone versioned negative replay passed.

Repeated the live comparison with PYTHONPATH=. python scripts/validate_versions.py --out build/live-final. All 46 cases reproduced the archived state sets, schema, spec, PTX and litmus hashes with 243 case/tuple combinations. The synthetic release weakening admitted 1,1,0 and 1,2,0. Append --gpu to rerun the concurrent measurement campaign. The six new positive bundles, negative control, Herd output and portable trial histograms are under research/versions. The original study remains separate.

The current bound is ten source operations, six returned values and twenty target events. CO_thread, LB_dependency, MP_shared, RMW_red and SB_membar remain unsupported by refinement. Failed CAS version identity is an assumption and the local Herd CAT only checks reviewed projections. Inspection found a predicated aggregate add sequence in probe SASS. No PTX-to-SASS equivalence or hardware proof is claimed. No push or publication.

## Remaining five configurations under investigation

Diagnostic NVCC 13.3 probes emitted CTA-scoped relaxed operations for the isolated thread, a direct register copy for LB and generic addresses converted from dynamic shared memory for MP. The two PTX-only catalog operations require explicit CUDA counterparts. Discarded fetch-add emitted atom.add and a CUDA SC device fence emitted fence.sc.gpu. Preserve the exact PTX catalog and the earlier 46-case snapshot. No new validation claimed yet.

### Five-case implementation and measurements

Implemented three direct CUDA checks and two explicitly labeled CUDA counterparts, all restricted to the reviewed specification digests. NVCC, PTX extraction, replay, local CAT/Herd7 and separate finite histories agreed on all 255 projected case/tuple combinations across 51 inputs. The 53 focused tests passed. Negative controls weakened shared publication and removed SC fences.

Measured 24 runs on the RTX 2050, with 4,800,000 valid instances and 192 exact GPU/host batch comparisons. Twelve new case/tuple combinations were modeled and eleven observed. LB_dependency (1,1) remained unobserved. Original inline red and membar.gl instructions were present in the measured PTX build. The CUDA reduction harness additionally recorded the old value and checked it was zero before projection. Raw Herd outputs and trial counts are retained under research/remaining. Full verification in progress.

### Full verification complete at 2b247d5

A clean Git export passed 344 pytest tests with no skips and 5/5 CTest checks. Strict MkDocs, wheel and sdist builds, Twine, isolated wheel installation, original 61-bundle replay and unpacked source host tests (332 passed, 12 GPU deselected) succeeded. Ruff lint and format, clang-format, pip check, CUDA and PTX smoke sanitizer checks and both Nsight Compute smoke measurements succeeded. The original shared Racecheck warning remains a separate open diagnostic. These smoke checks do not clear it.

A second clean export without the compiler cache reproduced all 51 specification, litmus and PTX hashes and register sets. The compiler study passed nine NVCC configurations and 15 metamorphic checks. All 16 mutation classifications matched expectations, with ten violations, three equivalent cases, two unsupported edits and one incomplete mapping. The reducer retained the violation with four of six operations. All three optional Clang attempts reported compiler unavailable.

Current coverage is 49 direct CUDA checks plus two explicit counterparts, not a claim that NVCC emitted red or membar.gl. See reports/compiler-validation.md and docs/research/semantics.md for interpretation. Reproduce from the research environment with PYTHONPATH=. python scripts/validate_versions.py followed by PYTHONPATH=. python scripts/validate_remaining.py. Run python -m pytest -q -ra, make gpu and bash scripts/check-tools.sh for regression gates. No remote was configured or used.

## LB_dependency exposure study in progress

The target requires the constant x store to feed the other role's x load, then its dependent y store to feed the first role's y load. Ordinary interleaving order closes a cycle. The data-dependency graph does not. Planned tests compare separate warps and CTAs, word spacing, timing skew, a delayed y address, two copies, independent stores and explicit writer-first controls. Control events are never counted as target hits.

### LB_dependency measurements and model sensitivity

The first CUDA disassembly showed ptxas folding the constant multiply chain. Retained that treatment and added a zero-preserving nonlinear chain. The final 56 trials across seven variants measured 14,680,064 instances including controls. The four target-preserving treatments had zero (1,1) in 8,388,608. The explicitly reordered control had 9,046 (1,1) in 2,097,152, with hits in all eight control trials. The independent-store and two-copy controls each ran 2,097,152 instances.

Herd7 7.59 ran four separately written tests under four models. The catalog CAT and c11_orig allowed the target. SC and RC11 excluded it. c11_orig returned a symbolic S8=S8 row on the two-copy control. The initial integer parser rejected this row. Preserve its raw output and leave that model/control combination unresolved. Verification and evidence audit in progress.

### LB integration checks

All 13 focused tests passed including fresh CUDA and PTX builds and non-warp-sized tails. The nonlinear address kernel retained 32 dependent IMAD operations in SASS for both placements and backends. Each of the four combinations passed memcheck and initcheck on 4,099 instances with three verified batches. CTest passed 5/5. Standard sanitizer and Nsight Compute smoke checks passed. All 448 measured batches matched host recounts with no fallback. Full clean export and catalog checks pending.

### LB study verification complete at cf288c1

Clean export results were 357 pytest passes, 5/5 CTest passes, strict MkDocs and Twine checks, installed wheel checks, 61 original evidence replays and 343 unpacked host passes with 14 GPU tests deselected. Live validation reproduced 51 PTX hashes and all 255 catalog case/tuple combinations. Nine NVCC matrix checks, 15 metamorphic comparisons and all 16 expected mutation classifications passed. Three optional Clang CUDA attempts reported compiler unavailable. Ruff, clang-format, pip check and offline LB replay succeeded.

See docs/research/load-buffering.md for trial and model tables. Run PYTHONPATH=. python scripts/lb_study.py --replay research/lb for offline replay or PYTHONPATH=. python scripts/lb_study.py --gpu for fresh Herd and GPU trials. The RTX 2050 disassembly retained B's load before its store. Delaying the load address also reduced the observed frequency of (1,0), consistent with holding up B's store. Issue and visibility order were not directly measured. No hardware impossibility or general PTX proof follows. Historical studies, warmups and the pilot are excluded from these measured counts. No push or publication.

## LB_dependency model disagreement investigation

Reviewed NVIDIA CUDA 13.3 scope and atomic ABI documentation, PTX ISA 9.3 §§8.9–8.10, C++20 draft N4861 and the installed Herd7 model files. The installed RC11 checks acyclicity of sequenced-before plus reads-from. A diagnostic run skipping only its no-thin-air check admitted (1,1). This diagnostic is not a baseline model result. Reciprocal control, independent candidate checks and full verification pending.

### Reciprocal rule test and language derivations

Six fresh diagnostic comparisons matched. RC11 with its named no-thin-air check skipped admitted 11 for the one-copy and two-constant inputs. A temporary local CAT using all program-order edges instead of data edges removed 11 from both. Neither intervention changed the writer-first control. The baseline CAT and installed models were left intact. Independent CUDA read selection and PTX local orders each gave four histories with three projected tuples (00, 10, 11). Six SC schedules gave only 00 and 10. An empty-cache NVCC sm_86 build matched the archived source and PTX hashes. Added a digest-bound oracle decision for the reviewed case, with regression checks and broader verification pending.

### LB regression checks

The first SC multiplicity assertion incorrectly expected a 3/3 split. Explicitly listed all six schedules and corrected the test. Only CDAB puts D before A, so five produce 00 and one produces 10. The allowed sets were unchanged. All 11 focused tests passed on rerun, including live perturbations and evidence tampering. Across 323 PTX candidate tuples the current default oracle returned 239 allowed, 53 forbidden and 31 unknown. Every definite decision agreed with the finite PTX enumerator. This run includes earlier oracle improvements beyond the original catalog report.

### Model disagreement verification complete at f800655

For the exact relaxed device-scoped LB_dependency, the CUDA C++20 and PTX 9.3 checks admit (1,1) and exclude (0,1). The RC11 rule checks the entire sequenced-before relation together with reads-from. Its extra edge closes the cycle that is absent from the value-dependency graph. Neither the model disagreement nor the absence of a hardware hit establishes an implementation defect. This pass replayed the archived timing study and ran new GPU integration and sanitizer tests. It did not repeat the full timing campaign.

A clean Git export passed 368 pytest tests and 5/5 CTest checks. The unpacked source passed 354 host tests with 14 GPU tests deselected. Wheel installation, strict Twine and MkDocs checks, 61 original evidence replays, Ruff lint and format, clang-format and pip check passed. Fresh catalog verification matched all 51 PTX hashes and 255 case/tuple combinations. All nine NVCC matrix checks, 15 metamorphic checks and 16 expected mutation classifications matched. Three Clang CUDA requests reported compiler unavailable. Eight targeted Compute Sanitizer checks passed. The standard CUDA and PTX smoke sanitizer and Nsight checks also succeeded. The earlier shared-memory Racecheck diagnostic is outside this investigation.

Run PYTHONPATH=. python scripts/audit_lb.py for fresh compilation and Herd7 checks or PYTHONPATH=. python scripts/audit_lb.py --replay for offline validation. See docs/research/load-buffering.md and research/lb/disagreement.json for derivations, controls and limitations. No remote or publication action was taken.

## Clang CUDA comparison in progress

The three Clang matrix requests previously failed at executable discovery. WSL has no Clang binary in the research PATH. CUDA 13.3 installs cuda/atomic under include/cccl. Investigating an isolated NVPTX-capable compiler and actual emitted PTX before adjusting parser coverage.

### Clang toolchain and first successful runs

Reproduced three missing-compiler failures. Installed Clang 23.1.8 in an isolated WSL user directory from LLVM packages verified against the signed package index. Its runtime libz3.so.4 dependency is private to the compiler launcher in the research virtual environment. System alternatives were unchanged. Fixed CUDA 13 CCCL discovery and added constrained parsing of PTX 9.2, generic pointer annotations and bit-typed scalar instructions. The system CUDA 13.3 headers produce a Clang version warning. Separately installed NVIDIA 13.2.86 components and cuRAND headers in user-local storage. Both compilers completed the three O3 refinement checks with that toolkit. Full catalog comparison and release checks pending.

### Matched compiler sweep

Completed 51 O3 probes per compiler and toolkit on sm_86, including assembly, disassembly, bounded refinement, evidence replay and live Herd7 comparison. Both toolkits matched all 255 case/tuple combinations and all modeled event sequences. The two differences in SASS hashes involve shared address registers and Clang's private CAS slot. Added tracking of shared addresses before conversion and a constrained recognizer for the nonescaping zero initialization. The system matrix now passes all 12 compiler rows, 15 metamorphic checks and 16 mutation expectations. Regression and distribution checks pending.

### Regression and reproduction

At 2b2c147 a clean Git archive passed 390 tests. All 22 new tests passed, including offline replay of ten bundles, rejection of malformed LLVM forms and fresh compilation of the original three pairs. A second fresh CUDA 13.2 installation using the six packages listed in reports/compiler-validation.md also passed the three live pairs. Both gmml differential MP_ar and the three-case Herd7 comparison succeeded with 13.2. The workspace GPU build passed 5/5 CTest, the CUDA and PTX smoke sanitizer checks and Nsight metric collection succeeded, and the six LB diagnostic comparisons replayed. No Clang role was launched on hardware. The earlier shared-memory Racecheck limitation is unchanged.

### Clang CUDA verification complete

All three original blockers are resolved in the configured WSL research environment. The 13.2 comparison completed without diagnostics. Clang 23.1.8 warns on all 51 system CUDA 13.3 builds, so use CUDA 13.2 for the primary result. The 51 pairs include two explicit CUDA counterparts. No extra register tuples were found in the bounded comparison. Research summaries and ten replayable bundles are in research/clang. See reports/compiler-validation.md for setup, commands, disassembly differences and interpretation limits.

Clean export 2b2c147 also passed 5/5 CTest, strict MkDocs, wheel and sdist builds, strict Twine, isolated wheel checks and 61 historical bundle replays from both the export and installed wheel. Unpacked sdist passed 373 host tests with 17 GPU-marked tests deselected. Ruff lint and format, clang-format, pip check, the updated strict docs build, Git integrity and source archive screening passed. Later commits only document the results. No remote, push or publication.

## Engineering quality refactor

Branch `refactor/engineering-quality` started from clean `main` at ff62eed. Baseline passed 390 tests on the WSL RTX 2050. The README was consolidated, and `docs/ownership.md` and `reports/maintainer-review.md` record implementation boundaries and measured scope. Review found a numeric input validation gap in the lazy run generator. Added early integer, boolean, range and finite-timeout checks plus ten regression cases. No CUDA ordering, PTX mapping, model, or evidence format changed. Full verification passed 400 tests, 5/5 CTest, strict MkDocs, Ruff, formatting, compileall, pip check, and CUDA/PTX Compute Sanitizer and Nsight smoke checks. No general performance gain is claimed. See `reports/maintainer-review.md` for metrics and remaining review limits. The refactor branch has not been pushed.
