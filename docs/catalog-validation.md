# PTX catalog validation

Herd7 7.59 and a separate finite enumerator agreed on the complete register sets for all **51 catalog tests**. Of 323 candidate case/tuple combinations, 255 had witnesses and 68 were excluded. The candidate domains include impossible return values to exercise atomicity and coherence checks. Among the 51 targets, 18 had witnesses and 33 were excluded. The original oracle made 265 definite decisions with 58 unknowns. After subsequent updates including the [LB review](research/load-buffering.md), the current PTX oracle classified 239 as allowed and 53 as forbidden. These 292 definite decisions agreed with the separate enumerator. The remaining 31 are unknown.

## What the model checks

The reference is [NVIDIA PTX ISA 9.3, chapter 8](https://docs.nvidia.com/cuda/archive/13.3.0/parallel-thread-execution/index.html#memory-consistency-model), matching the emitted PTX. Sections 8.5 through 8.10 define the scope, synchronization, causality, coherence and atomicity rules used here.

* Herd consumes C syntax to construct tagged events. The CAT file generates coherence orders and explicit SC fence orders. It checks per-location order, dependencies, synchronization, and causal contradictions with reads and writes. A chain through an RMW can carry an observation. An observation can prefix a causal path. Arbitrary chains of observations and program order do not automatically synchronize.
* The Python reference independently permutes local histories, tracking write identities even for equal values. Each RMW consumes the immediately preceding value. It evaluates the one directed copy in LB_dependency from x to y. It then checks cross-location conflicts under each possible SC fence order. The two implementations share the specification schema and interpretation of the ISA. Neither takes the measured counts as input.
* The adapter checks reviewed hashes, exact state membership, register owners and the printed target predicate. Tests supply hand-derived state sets and deliberately weaken six CAT rules. Each mutation admits an unexpected tuple in its corresponding test.
* All participants are within the declared scopes. The mixed-scope example shares a CTA. Shared memory is private to each CTA and system scope is tested only on one GPU. The CAT projection elides these distinctions under those assumptions. The audit compares emitted opcode inventories including scope, space, ordering and width. It does not check compiled operand addresses, control flow or SASS equivalence.

## Seven additional mappings

The [CUDA 13.3 Atomics ABI](https://docs.nvidia.com/cuda/archive/13.3.0/ptx-writers-guide-to-interoperability/atomic-abi.html) specifies a leading SC fence for each SC access. We use an acquire load and a relaxed store, with the fence at the access scope. Each pair shares one inline assembly block. The PTX audit checks adjacency in addition to counting instructions. Herd receives separate fence and access events. The reference independently expands the operations before computing histories and enumerates up to six SC fences in orders consistent with program order.

PTX has no thread qualifier for these operations. CO_thread uses relaxed CTA-scope operations on an isolated per-instance word. Only role zero participates. Widening the scope cannot introduce a competing access in this test. The backend rejects thread scope with multiple roles, stronger orders or RMWs. It also rejects SC RMWs, which are absent from this catalog.

An independent interleaving search on the original specifications agreed with the lowered PTX reference and Herd on all 46 candidate tuples. The seven targets were excluded. Removing the SC fences from the SB translation in a negative test admitted 00. A second negative test moved a fence after its store while preserving the opcode counts. The PTX audit rejected the change.

| Input | Excluded target | Permitted tuples | Distinct tuples observed across fresh placements |
| --- | --- | ---: | ---: |
| SB_seq_cst | 00 | 3 | 3 |
| LB_seq_cst | 11 | 3 | 2 |
| MP_seq_cst | 10 | 3 | 2 |
| IRIW_seq_cst | 1010 | 15 | 7 |
| WRC_seq_cst | 110 | 7 | 3 |
| RWC_seq_cst | 100 | 7 | 2 |
| CO_thread | 0 | 1 | 1 |

The new mappings account for 2,600,000 of the fresh GPU instances. In MP_seq_cst the first load never saw the flag set in either placement, so those samples did not exercise successful publication. CO_thread always read 1. The separate-warp repeat omits this single-role case.

## Family checks

Digits follow register order. Each exclusion is specific to the listed program.

| Family | Cases | Distinguishing check |
| --- | ---: | --- |
| SB | 9 | Two SC fences or paired legacy membar.gl exclude 00 on sm_86. A single fence still permits it. |
| LB | 5 | Acquire/release and SC fences exclude 11. The one-sided copy excludes 01 and permits 11 because the other store is unconditional. |
| MP | 15 | Publication excludes 10 through release/acquire or matching fence patterns. The PTX emitter uses acq_rel for a one-sided fence. |
| IRIW | 4 | Acquire/release admits all 16 outcomes. SC fences exclude 1010 through the observation prefix and fence order. |
| WRC | 5 | Chained publication excludes 110 in the ordered cases. |
| RWC | 4 | Acquire/release permits 100. SC fences exclude it. |
| CO | 4 | Repeated reads cannot go backwards. Two ordered writes allow 00, 01, 02, 11, 12 and 22 in CO_ww. |
| RMW | 5 | Adds return 01 or 10. CAS and exchange return 01 or 20. The release sequence excludes 120 even when the intermediate add is relaxed. |

Herd rejected a register address for the CAS expected operand. The translator uses a separate zero-initialized cell per role and reads it after the strong comparison to recover the old value. Modeling a failed comparison as a read preserves the observed returns in this two-contender case. Relaxed red uses an add with a hidden result in a two-role test with no acquire pattern. These translations are restricted to the pinned programs.

The results give bounded evidence for these inputs, with no general PTX certification.

## GPU comparison

| RTX 2050 sample | Records | Valid instances | Distinct case/tuple pairs | Target hits |
| --- | ---: | ---: | ---: | ---: |
| Historical matching PTX | 66 | 36,800,000 | 57 | 7 |
| Fresh catalog | 51 | 10,200,000 | 60 | 0 |
| Separate warps | 43 | 8,600,000 | 118 | 6,118 |

No observed tuple fell outside the predicted sets. The historical hits were SB_different_blocks 00. The fresh repeats used two trials of 100,000, base seed 3031, 128 threads per block, compact layout and batches of 32,768.

All 43 multi-role same_block cases produced one tuple each with role threads 0, 2, 4 and 6 as applicable. Repeating those programs at stride 32 in the same CTA increased the total from 43 to 118 distinct case/tuple pairs. Now 32 cases produced multiple tuples. RMW_red returned 1 in 6,118 of 200,000 instances. This outcome is possible under sequential interleaving. The results support a scheduling explanation for limited coverage. They cannot establish that an unseen outcome is impossible. The supplementary records have distinct digests checked against a placement-only transformation.

## Reproduction

From the repository root in WSL with CUDA and Herd7 available, run the following once for new data. Both collection commands append timestamped records. Use fresh output directories to reproduce the sample sizes. To recheck existing records, start with the third command.

```bash
python scripts/pairs_gpu.py
python scripts/pairs_gpu.py --warps
python scripts/validate_pairs.py
gmml formal IRIW_seq_cst --catalog
python -m pytest -q
```

The audit requires build/v3-gpu and includes build/v3-warps when present. Historical JSON files under results are optional. A clean checkout has none, so the historical totals above apply only to the archived run. It saves reports/v3-validation/summary.json and per-case inputs, raw Herd output, hashes, local histories and reasons for exclusions. See the [archived first comparison](ptx-validation.md) for the earlier SB and MP subset.
