# Compiler validation

## Clang and NVCC on SM 86

The three missing results shared one initial cause. The research environment lacked clang++. Installing Clang exposed the CUDA 13 CCCL include layout and differences in LLVM's emitted PTX. The driver now selects the CUDA root from the resolved nvcc path and adds include/cccl when present. The parser tracks generic pointer parameters, bit-typed instructions, shared address conversion and the reviewed private CAS initialization. See the [parser contract](../docs/research/semantics.md).

|O3 role probes|NVCC PTX|Clang 23.1.8 PTX|Pairs matching modeled events and complete tuples|Identical SASS dumps|
|---|---|---|---|---|
|[CUDA 13.2.86](../research/clang/132/comparison.json)|9.2|9.2|51/51|49/51|
|[CUDA 13.3.73](../research/clang/133/comparison.json)|9.3|9.2 with CUDA version warning|51/51|49/51|

Use 13.2 for the primary comparison. All 51 Clang builds with 13.3 warned that 13.2 is the newest supported CUDA version. No warning was suppressed. Both compilers used the same generated CUDA text per pair, toolkit-specific ptxas and the system cuobjdump. No pair had identical raw PTX or cubin hashes. On 13.2 the shared reader used R4 instead of R2 for the base, preserving offsets 16 and 0. Clang's RMW_compare included stack adjustment and STL before ATOM.E.CAS.STRONG.GPU. NVCC omitted the private store. These are inspection results, without a SASS equivalence proof.

Each compiler passed bounded inclusion for SB_relaxed (4 tuples), MP_ar (3) and IRIW_seq_cst (15). Across 51 inputs each source and target set matched the independent catalog enumeration and live Herd7 7.59 comparison on 255 case/tuple combinations per sweep. The local PTX 9.3 CAT serves as a cross-check on this common fragment, without validating the complete 9.2 ISA. Both compilers use NVIDIA headers with inline PTX, the same assembler and shared modeling assumptions. These checks cannot establish general compiler correctness. No isolated role was launched. The separate GPU harness uses NVCC.

### Reproduction

Use the Linux research environment with Herd7, the system CUDA toolkit on PATH and an NVPTX-enabled clang++ from [LLVM's signed Ubuntu packages](https://apt.llvm.org/). The measured WSL installation used the Ubuntu Noble LLVM 23 packages in a private prefix with libz3-4 and a virtual environment launcher. With packaged clang++-23, expose it as clang++ in a fresh virtual environment. For the supported comparison use a fresh target with the [CUDA 13.2 components and cuRAND headers](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/index.html). The measured setup linked separately installed cuRAND headers into the same include directory.

```bash
# When only the versioned executable exists
ln -s "$(command -v clang++-23)" "$VIRTUAL_ENV/bin/clang++"
clang++ --print-targets | grep nvptx64
export PYTHONPATH=.
python scripts/compare_compilers.py --all --out build/comparison133
dest="$(mktemp -d)"
python -m pip install --target "$dest" --no-deps --only-binary=:all: \
  nvidia-cuda-runtime==13.2.86 nvidia-cuda-nvcc==13.2.86 \
  nvidia-cuda-crt==13.2.86 nvidia-cuda-cccl==13.2.86 \
  nvidia-nvvm==13.2.86 nvidia-curand==10.4.2.51
export PATH="$dest/nvidia/cu13/bin:$PATH"
python scripts/compare_compilers.py --all --out build/comparison132
gmml differential MP_ar
python -m pytest tests/test_clang.py -m 'not gpu'
```

Omit --all for the three matrix probes. Use a clean export for cold compilation. The cache fingerprints selected tools and headers, without tracking all transitive dependencies. The [ten archived bundles](../research/clang/132/) cover both compilers for the original three cases and the two SASS differences. The other cases retain summaries and hashes. The offline tests replay the ten bundles and compare both summaries to prior catalog states. The original study snapshot below remains historical.

## Full catalog comparison

NVCC 13.3.73 targeting sm_86 at O3 produced 49 direct CUDA probes and two explicitly mapped CUDA counterparts. Every probe passed bounded register-set inclusion. CUDA and extracted PTX also matched the separate history enumerator and Herd7 7.59 on 255 case/tuple combinations. Herd uses the local restricted CAT and C event syntax. Its catalog input is generated from the specification independently of the PTX parser. It does not execute emitted PTX or provide an NVIDIA-certified model. The [model contract](../docs/research/semantics.md) describes shared assumptions. See [all Herd outputs](../research/remaining/summary.json), [five probe bundles](../research/remaining/) and [GPU trial histograms](../research/remaining/remaining-gpu.json).

|Case|Checked lowering|Modeled tuples|Observed tuples|
|---|---|---|---|
|CO_thread|Relaxed thread scope to CTA, isolated role|1|1|
|LB_dependency|Same loaded register passed to store|00, 10, 11|00, 10|
|MP_shared|CTA release and acquire through converted shared addresses|00, 01, 11|00, 01, 11|
|RMW_red|CUDA discarded fetch-add to atom.add, compared with PTX red|0, 1|0, 1|
|SB_membar|CUDA device SC fence to fence.sc.gpu, compared with PTX membar.gl|01, 10, 11|01, 10, 11|

The RTX 2050 campaign ran 24 configurations with CUDA and inline PTX, same block for all five, separate warps for multi-role tests and separate blocks for the three multi-role global cases. Each used one warmup, two trials of 100,000 instances, seeds 42 and 43, block 128, batch 32,768 and delay setting 200. All 4,800,000 observations were valid and inside the compared sets. All 192 batches matched raw host counts. The inline PTX build contained red.relaxed.gpu.global.add.u32 and membar.gl. The CUDA reduction harness recorded the extra fetch-add return, verified zero and projected it away. That output can affect optimization. The probe itself discarded it.

LB_dependency requires the load of x to supply the store to y. The same-block SASS on both backends showed R5 flowing from the load at 0x360 into the store at 0x370. The other role loaded y at 0x310 before its independent store of 1 at 0x330 in instruction order. Observing 11 would require visibility beyond an ordinary interleaving of those sequences. No such sample occurred across 1.2 million instances. Neither static disassembly nor this finite sample establishes impossibility. The shared-memory check assumes correct initialization and aligned words. It leaves the historical Racecheck warning open.

Reproduce with `PYTHONPATH=. python scripts/validate_versions.py` followed by `PYTHONPATH=. python scripts/validate_remaining.py`. The first command checks all 51 and saves build/versions/summary.json. The second uses that reference for the five GPU cases. Run `python -m pytest tests/test_remaining.py` for replay, live Herd, fresh compiler probes and negative controls. Dropping the SC fences admits SB 00. Weakening the shared releases admits MP 10.

## Earlier multi-writer and RMW extension

The NVCC 13.3.73 O3 sm_86 run covered 46 of 51 cases. That snapshot preceded the five mappings above. For every accepted case the complete CUDA and extracted PTX register sets agreed with the separate PTX history enumerator and Herd7 7.59 running the project's restricted CAT. See the [model contract](../docs/research/semantics.md), [raw Herd output and measured histograms](../research/versions/summary.json) and [seven replayable bundles](../research/versions/).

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

Run `PYTHONPATH=. python scripts/validate_versions.py --gpu` from the repository root. The current script checks all 51 probes and the control before measurement. It retains full local output under build/versions. Keep private logs local. Run `gmml reproduce research/versions/negative.json` for offline counterexample replay.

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
