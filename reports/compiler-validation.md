# Compiler validation

The analysis compiled independent role modules with NVCC 13.3.73 targeting SM 86, then assembled the same PTX with ptxas and disassembled the cubin with cuobjdump. Exact commands, tool digests, diagnostics, duration, source, PTX and output hashes are retained in research/executions.json. The module inspector accepts PTX ISA 9.3. Recompile locally to regenerate device binaries and SASS in build/translation. The concurrent harness is generated separately. No PTX-to-SASS semantic refinement is asserted.

|Experiment|Completed result|
|---|---|
|Catalog at O3|40 bounded passes, 11 unsupported source cases, zero extra tuples|
|SB_relaxed, MP_ar, IRIW_seq_cst at NVCC O0, O2, O3|Nine bounded passes, including three repeats of the main configuration|
|Clang CUDA at O3|Three unavailable compiler results. No Clang compilation.|
|Generated subset|Eight bounded passes|
|Metamorphic|15 projected comparisons passed|
|Mutation|Ten synthetic violations, three equivalent outcomes, two unsupported targets, one incomplete mapping|

The excluded inputs are CO_rw, CO_thread, CO_ww, LB_dependency, MP_shared, the five RMW cases and SB_membar. Some still run in the older PTX catalog. SMT and the earlier independent PTX per-location histories agreed for the 40 supported catalog entries. No general claim covers other compiler versions, LTO, unrecognized instructions, alternate devices or shared-memory lowering.

The MP_ar probe decodes x and y pointer parameters and release stores in role zero. Role one loads y then x with acquire, maps the output base and stores registers at offsets 0 and 4. The lose-release control weakens the release stores in the analysis copy. Its extra tuple (1,0) has no source witness. No injected module is launched. For the concurrent kernel observations see [GPU validation](gpu-validation.md).
