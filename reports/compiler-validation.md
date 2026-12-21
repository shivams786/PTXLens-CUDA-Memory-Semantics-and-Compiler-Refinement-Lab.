# Compiler validation

## Multi-writer and RMW extension

The NVCC 13.3.73 O3 sm_86 run covered 46 of 51 cases. CO_thread, LB_dependency, MP_shared, RMW_red and SB_membar remain outside the CUDA refinement fragment. For every accepted case the complete CUDA and extracted PTX register sets agreed with the separate PTX history enumerator and Herd7 7.59 running the project's restricted CAT. See the [model contract](../docs/research/semantics.md), [raw Herd output and measured histograms](../research/versions/summary.json) and [seven replayable bundles](../research/versions/).

|New case|Projected tuples|Distinct tuples observed on GPU|
|---|---:|---:|
|CO_ww|6|3|
|CO_rw|3|3|
|RMW_add|2|2|
|RMW_compare|2|2|
|RMW_exchange|2|2|
|RMW_release_sequence|8|7|

The SM 86 role disassembly showed ATOM.E.CAS.STRONG.GPU and ATOM.E.EXCH.STRONG.GPU. In RMW_add, the PTX atom.add corresponds to a sequence with VOTEU.ANY, POPC, a predicated ATOM.E.ADD.S32.STRONG.GPU and SHFL.IDX. This is consistent with warp aggregation. The logical role assumes one participating thread. The disassembly gives no basis for assuming one physical atomic per lane or identical lowering in the separately generated concurrent harness. No SASS refinement was attempted.

A synthetic release-to-relaxed mutation admitted both (1,1,0) and (1,2,0) in the PTX solver and a separately weakened Herd input. The second tuple reads the value published by the relaxed increment after the release. The unmodified release sequence prevents that stale payload. This control tests sensitivity. No compiler defect was observed. Herd uses a C-event projection with a local CAT. Agreement covers register observations only, including for failed CAS.

The concurrent kernels ran on an RTX 2050 with driver 610.78 using CUDA and inline PTX, compact layout, same block, different warps and different blocks. Each combination used one warmup and two 100,000-instance trials with seeds 42 and 43, batch 32,768, block 128 and delay setting 200. All 7,200,000 instances were valid. No observed tuple fell outside its case set. All six designated targets are model-excluded and had zero hits. CO_ww never sampled the intermediate value 1. The release sequence missed (1,0,0). Scheduling and timing may limit coverage. Trials share hardware and seeds, so these counts do not establish independence, impossibility or frequency bounds. The collector compared 96 binary batches with host counts and used exact host recounts for 192 nonbinary batches.

Run `PYTHONPATH=. python scripts/validate_versions.py --gpu` from the repository root. The script checks all 46 probes and the control before measurement. It retains full local output under build/versions. Keep private logs local. Run `gmml reproduce research/versions/negative.json` for offline counterexample replay.

## Original study snapshot

The analysis compiled independent role modules with NVCC 13.3.73 targeting SM 86, then assembled the same PTX with ptxas and disassembled the cubin with cuobjdump. Exact commands, tool digests, diagnostics, duration, source, PTX and output hashes are retained in research/executions.json. The module inspector accepts PTX ISA 9.3. Recompile locally to regenerate device binaries and SASS in build/translation. The concurrent harness is generated separately. No PTX-to-SASS semantic refinement is asserted.

|Experiment|Completed result|
|---|---|
|Catalog at O3|40 bounded passes, 11 unsupported source cases, zero extra tuples|
|SB_relaxed, MP_ar, IRIW_seq_cst at NVCC O0, O2, O3|Nine bounded passes, including three repeats of the main configuration|
|Clang CUDA at O3|Three unavailable compiler results. No Clang compilation.|
|Generated subset|Eight bounded passes|
|Metamorphic|15 projected comparisons passed|
|Mutation|Ten synthetic violations, three equivalent outcomes, two unsupported targets, one incomplete mapping|

The excluded inputs in that snapshot were CO_rw, CO_thread, CO_ww, LB_dependency, MP_shared, the five RMW cases and SB_membar. Some still run in the older PTX catalog. SMT and the earlier independent PTX per-location histories agreed for the 40 supported catalog entries. No general claim covers other compiler versions, LTO, unrecognized instructions, alternate devices or shared-memory lowering.

The MP_ar probe decodes x and y pointer parameters and release stores in role zero. Role one loads y then x with acquire, maps the output base and stores registers at offsets 0 and 4. The lose-release control weakens the release stores in the analysis copy. Its extra tuple (1,0) has no source witness. No injected module is launched. For the concurrent kernel observations see [GPU validation](gpu-validation.md).
