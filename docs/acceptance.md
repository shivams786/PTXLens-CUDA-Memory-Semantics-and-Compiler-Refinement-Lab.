# Requirements and verification audit

The original GPU Memory Model Lab brief calls for five litmus families, scoped atomics and fences, two executable backends, outcome collection, documented reasoning, regression tests and visualization. This audit covers the recovered project scope. The expanded planning material was incomplete. The lab uses independent code and public references.

## Coverage

| Requirement | Implementation and verification | Boundary |
| --- | --- | --- |
| Declarative inputs and generator | Strict YAML, checked Pydantic operations and role order, dependency validation, hashes, bounded candidates and generated kernels. The host tests cover catalog hashes, invalid inputs and a golden MP translation. | Aligned int32, one to four roles, at most eight output registers. General arithmetic enumeration remains bounded. |
| Litmus coverage | SB, LB, MP, IRIW and WRC plus RWC, coherence and RMW. Includes relaxed, acquire, release, SC, fence, dependency, scoped and shared-memory variants. | 51 inline PTX programs and 49 CUDA programs. Reductions and legacy membar have dedicated PTX-only examples. |
| Compilation and inspection | C++20 CUDA atomics and inline PTX, CMake/Ninja smoke targets, NVCC, cuobjdump and nvdisasm inspection. The doctor checks device and runtime availability. | Local verification used WSL2 and one RTX 2050. The same system-scope GPU tests do not demonstrate CPU or peer-device handoff. |
| Scheduling and execution | Bounded batches, seeded delays, warmups, repeated trials, timeouts and per-role completion. Same warp, different warps and different blocks are selectable via specifications. | Hardware SM IDs are sampled. A particular interleaving cannot be forced. The runner preserves completed trials after a failure. |
| Collection | Host aggregation is the default. A separate GPU kernel reduces rows after synchronization. Verification compares counts and SM accounting against the original rows. | Nonbinary batches use exact host fallback. A fallback is recorded separately and gives no GPU/host comparison for that batch. |
| Oracle and formal checks | Stored labels include assumptions, provenance, confidence and explanation. Herd7 and the independent enumerator check all 51 reviewed PTX cases. Regression replays every recorded observation and target. | General unknowns stay unknown. See [the bounded model](catalog-validation.md) and [its limitations](models.md). |
| Statistics and visualization | Per-outcome frequencies, Wilson and exact intervals, trial variability, convergence, zero-hit bounds, Plotly, PNG, SVG, Markdown and Streamlit. The dashboard loaded 147 historical records. | Rates are descriptive. Neither zero hits nor repeated correlated trials establish impossibility. |
| Build, package and CI | Host and GPU CTest presets, pytest, formatting, Ruff, strict MkDocs and an installed wheel smoke test. The workflow checks CPU tasks and conditionally compiles CUDA when NVCC exists. | Hosted CI was not executed in this session. Local GPU checks are separate from the host workflow. |
| Sanitizers and profiling | Compute Sanitizer, Nsight Systems and Nsight Compute on the local device. | The unsuppressed MP_shared reports remain reproducible. See [one-word controls](racecheck-minimal.md) for why the reviewed atomic accesses are race-free. |

## Collector acceptance run

Use an empty output directory for each new run. The auditor expects exactly one JSON and CSV pair per supported backend and specification. It rejects missing or duplicated cases, mismatched digests and accounting errors. It reruns Herd7 and checks every recorded PTX tuple. Store reports outside the input directory.

```bash
gmml run-suite --backend ptx --aggregation verify --batch 4093 --trials 2 --iterations 10000 --output build/acceptance/runs
gmml run-suite --backend cuda --aggregation verify --batch 4093 --trials 2 --iterations 10000 --output build/acceptance/runs
python scripts/audit_catalog.py build/acceptance/runs
gmml regression build/acceptance/runs --out reports/acceptance/regression.csv
gmml report build/acceptance/runs --out reports/acceptance
```

The fresh run produced 100 records and 200 measured trials. Each trial had two batches of 4,093 and a tail of 1,814. All 2,000,000 instances were valid. The 564 binary batches agreed exactly. Another 36 batches used the host fallback. No observed PTX state fell outside the 255 permitted case/tuple combinations. The local summary is reports/acceptance/audit.json. These records are separate from the historical campaign.

## Historical decisions

The replay compared stored decisions with today's rules without modifying the original JSON. Six targets in build/v3-gpu changed from unknown to forbidden under the reviewed SC lowering. These were the SB, LB, MP, IRIW, WRC and RWC seq_cst targets. All six counts were zero. No observed outcome triggered an alert. See reports/acceptance/v3-labels.csv for those comparisons.

## Collector performance

A second run used SB_different_blocks, compact inline PTX, batches of 32,768 and two one-million-instance trials per mode. GPU mode ran first. Both procedures reset identical layouts. The GPU collector consumed no fallback batches.

| Mode | Valid instances | Collection time over both trials | End-to-end instances/s |
| --- | ---: | ---: | ---: |
| Host | 2,000,000 | 66.11 ms | 12.59 million |
| GPU | 2,000,000 | 16.11 ms | 14.18 million |

Collection time covers copies back to the host and histogram processing, including the extra kernel in GPU mode. End-to-end time also covers resets, input copies, litmus launches and synchronization. This is one short comparison with variable scheduling. It does not establish a general speedup. Neither sample observed 00.

## Profiling observations

Nsight Systems traced four CUDA MP_ar batches of 100,001 total instances. The four measured launches occupied 670.2 microseconds of summed GPU time and the four collection launches 127.9 microseconds. The eight launch API calls took 870.6 microseconds on the host, and four device synchronizations took 805.2 microseconds. These API and GPU times can overlap and must not be added as independent costs.

Nsight Compute profiled a separate 8,192-instance MP_ar PTX launch and the following verification collector. Metrics below are instrumented observations. The collector processes one row per thread in 256-thread blocks. The measured kernel uses only two roles per 128-thread block.

| Metric | MP_ar | Collector |
| --- | ---: | ---: |
| Registers per thread | 16 | 40 |
| Achieved occupancy | 34.17% | 40.57% |
| Branch efficiency | 75.00% | 98.77% |
| Memory throughput | 31.21 GB/s | 63.97 GB/s |
| L1/TEX hit rate | 26.12% | 70.76% |
| L2 hit rate | 73.13% | 9.25% |

A concentrated outcome histogram causes threads to contend for a shared bin within each block. The per-block scheme avoids one global counter for every instance. Neither the cost of individual atomics nor the causal contribution of each cache was isolated. SIMT role divergence, idle lanes and profiling replays limit comparisons. See build/acceptance/timeline.nsys-rep, nsys.log and full-ncu.log.

```bash
make gpu
bash scripts/check-tools.sh
ncu --set full --launch-count 2 ./build/gpu/smoke_ptx 0 8192 8192 128 42 0 32 verify
nsys profile --stats=true ./build/gpu/smoke_cuda 0 100001 32768 128 42 0 32 gpu
```
