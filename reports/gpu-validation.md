# GPU validation for the semantic engine

The [LB_dependency study](../docs/research/load-buffering.md) observed zero (1,1) in 8,388,608 target instances on the RTX 2050. The deliberately reordered control produced 9,046 hits. The results are separate from the historical measurements below. See [measured histograms](../research/lb/trials.json) and [model comparison](../research/lb/models.json).

## Original semantic engine campaign

The original campaign used the same RTX 2050, Ubuntu WSL2, driver 610.78 and NVCC 13.3.73. Three disjoint measured sets contribute **5,600,000 valid CUDA observations**, excluding pilots, diagnostics, warmups, earlier audit data and reduction trials. The selected generated cohort changed after fixing a load reservation in generation. Only the final eight cases are counted.

|Set|Instances|Finding|
|---|---:|---|
|Generated probes executed using the native harness|800,000|Eight programs, two trials each. All observed tuples had a source witness in the bounded model.|
|Paired scheduler comparison|3,600,000|Six trials per policy and seed, 100,000 each. Both policies found three tuples and no SB 00.|
|MP property-filtered alternatives|1,200,000|Four alternatives, three trials each. All observed 00. None exercised a successful flag read.|

The GPU scheduler records complete trial summaries and compiler identities in research/executions.json. See [research evaluation](research-evaluation.md) for rates, times and censoring. The separate RMW_red positive control continued to produce its allowed value after reducing to a 33-thread block, 512 batch and 4096 instances per trial. That reduction is a sensitivity screen only.

The new verification reran make gpu and scripts/check-tools.sh. All five CTest entries, CUDA and PTX memcheck, both collector sanitizer matrices and both Nsight Compute smoke profiles succeeded. The original shared-memory diagnostic was not rerun as part of this stage. Its prior detailed investigation follows. No fresh Nsight Systems trace was collected.

## Earlier audit measurements at 50f4b82

## Environment and provenance

Fresh tracked baseline export and a separate corrected source tree in Ubuntu 24.04 under WSL2. The corrected Python package was installed editable in a dedicated Python 3.12 environment. One NVIDIA GeForce RTX 2050, compute capability 8.6, driver 610.78, NVCC 13.3.73, PTX 9.3, SM 86, C++20, host and ptxas optimization level 3. Compute Sanitizer and Nsight Compute both reported 2026.2.1.0. Herd7 reported 7.59. Compilation, tool runs and some experiments overlapped. Timing and rates are unsuitable for performance ranking.

The executable SHA-256 values below were checked against all 100 catalog records. Source generation, independent PTX output, executable cuobjdump SASS and separate cubin disassembly came from scripts/check.py. The two index-zero smoke invocations in that script alone would not establish catalog coverage.

|Backend|Catalog executable SHA-256|
|---|---|
|CUDA|d44df41e376e1917493e27d23e5737ca01468148c146c515c24ed8339d8c5eab|
|Inline PTX|7fdc9527a0c06610fa86afa963ad1d9d78a076c1efc94d4d6d98f0af22dccdbc|

Private raw files are retained outside version control in build/final-audit/local-evidence.tar.gz, SHA-256 68a4940375ca937a340c61f50e056ac71055edf3ee8aaa2c8db84dbf7ed9fb3c. The archive contains machine identifiers and local paths. Do not publish it without review. It includes the measured records, generated source, PTX, SASS, checksums, formal transcripts and tool logs. Individual verification logs are alongside it. Synthetic failure probes are excluded.

## Measured catalog

Run from an empty output directory after installation. Each measured trial had a fresh process. A separate warmup preceded the two trials. The 128-thread default, compact rows, branched dispatch, seeds 42 and 43, and zero requested delay were retained. With delay zero these seeds do not vary execution.

```bash
python scripts/check.py
for backend in cuda ptx; do
  gmml run-suite --backend "$backend" --iterations 100000 --batch 32768 --trials 2 --aggregation verify --output results
done
python scripts/audit_catalog.py results
gmml regression results
python scripts/dashboard_check.py
```

|Backend|Programs|Valid instances|Cases with one tuple|Distinct case/tuple pairs|Target hits|
|---|---:|---:|---:|---:|---:|
|CUDA|49|9,800,000|44|58|0|
|PTX|51|10,200,000|46|60|0|

All 200 measured trials completed. There were no invalid rows, unaccounted instances or rule alerts. Of 800 batches, 752 GPU reductions agreed with the exact recount. The 48 nonbinary fallback batches were counted only by the host. The dashboard loaded all 100 records. CUDA target labels from the local rules were 28 forbidden, 10 allowed and 11 unknown. PTX labels from those rules were 27 forbidden, one allowed and 23 unknown. The formal model below is a separate analysis.

## Did the programs exercise the intended behavior?

Default SB_relaxed yielded (1,0) and MP_ar yielded (0,0) in all 200,000 instances per backend. IRIW_ar returned (1,1,1,1), WRC_ar returned (1,0,1) and LB_dependency returned (1,0) throughout. A lane assignment in a single divergent warp can give little opportunity to interleave. Even SB_different_blocks, with 191,653 CUDA and 192,614 PTX instances sampling different SM IDs, never gave (0,0) in the compact configuration. Sampled SM IDs do not prove overlap.

MP_cross_release with no delay produced only (0,0) and (0,1). The flag was never read as 1. Repeating with `gmml run MP_cross_release --backend BACKEND --delay 1000 --iterations 200000 --trials 2 --aggregation verify --output build/publication-probe` gave the following counts. These are requested delay bounds, not measured sleep times.

|Backend|00|01|11|10 forbidden|
|---|---:|---:|---:|---:|
|CUDA|43,851|341,828|14,321|0|
|PTX|46,929|341,882|11,189|0|

Thus 25,510 observations exercised successful publication. No stale payload accompanied those observations. This is finite evidence on one device.

### Matched store buffering

For each cell use `gmml run SB_different_blocks --backend BACKEND --layout LAYOUT --iterations 1000000 --trials 4 --batch 32768 --seed 901 --aggregation verify --output build/review-sb`, adding `--uniform` for common dispatch. Layouts use 256-byte rows. Each cell represents four million instances. Counts refer to both reads returning zero.

|Backend|Adjacent branched|Adjacent uniform|Separated branched|Separated uniform|
|---|---:|---:|---:|---:|
|CUDA|0|0|0|0|
|PTX|0|0|0|4|

The four PTX separated uniform trial counts were 0, 2, 1 and 1. All eight records passed regression. Repeating with `python scripts/replicate.py` used a separate three-program executable per backend, uniform dispatch, 128-byte separation and host aggregation. Again each cell comprises four million instances.

|Backend|Relaxed 00|Nonzero initial pair 9,7|SC fence per role 00|
|---|---:|---:|---:|
|CUDA|1|2|0|
|PTX|5|1|0|

The nonzero observations cannot be explained by untouched zero output slots alone. No fenced hits occurred in eight million instances. This neither proves a universal ban experimentally nor identifies a particular cache mechanism. Repeated observations share batches, process conditions and scheduling. The number of launches and trial clustering matter. The separate signed control from scripts/controls.py returned (-7,2,5,5,5,0) in all 200,006 instances per backend.

## Formal and hardware comparison

Executed scripts/pairs_gpu.py with default settings and then with --warps, followed by scripts/validate_pairs.py. Each used 100,000 instances per trial and two trials per case. The default pass added 10.2 million host-counted PTX instances with zero target hits. The warp pass changed 43 eligible programs, producing 8.6 million instances and 121 distinct case/tuple pairs. All 5,516 warp target hits were the ordinary allowed value 1 in RMW_red. The remaining 194,484 reduction reads returned 0. These are not SB hits. No unexpected tuple appeared.

The validator calls preexisting results historical, including this review's earlier runs. Its 52 matched records include the catalog PTX run and a separated SB replication. They are not additional independent observations. Reviewed PTX inputs gave exact agreement for 255 permitted tuples across 323 candidate decisions. The local oracle resolved 290 of those candidates. The CAT and reference classified 33 targets forbidden and 18 allowed. Warp derivatives reuse the reviewed event model under the same inclusive CTA assumptions. They are not 43 new independently proven models.

## Representative disassembly

Examined function bodies in lab.ptx and executable lab.sass. The [atomic ABI](https://docs.nvidia.com/cuda/archive/13.3.0/ptx-writers-guide-to-interoperability/atomic-abi.html) and [PTX ISA §8](https://docs.nvidia.com/cuda/archive/13.3.0/parallel-thread-execution/index.html#memory-consistency-model) govern interpretation. SASS mnemonics are observations for this compiler and target.

|Case|PTX and SASS observations|
|---|---|
|SB_relaxed|CUDA generic st.relaxed.gpu.b32 and ld.relaxed.gpu.b32 became ST.E.STRONG.GPU and LD.E.STRONG.GPU. Explicit global inline operations became STG.E.STRONG.GPU and LDG.E.STRONG.GPU at opposing offsets 0 and 4. No MEMBAR between them. STRONG alone does not imply SC.|
|SB_seq_cst|Leading fence.sc.gpu for each store and load. Four MEMBAR.SC.GPU sites across the two branch bodies and CCTL.IVALL instructions.|
|MP_ar|Reader loads offset 4 then 0. Inline ld.acquire.gpu.global and st.release.gpu.global lower with strong global accesses, CCTL.IVALL after reads and MEMBAR.ALL.GPU before writes.|
|MP_shared|Shared initialization at 0 and 0x10 followed by BAR.SYNC.DEFER_BLOCKING. Inline measured loads use separate LDS and writes use STS with MEMBAR.ALL.CTA. CUDA uses generic LD.E.STRONG.SM and ST.E.STRONG.SM. No fused 64-bit measured pair in the reviewed bodies.|
|LB_dependency|CUDA SASS carries the load result in R5 into the y store. The opposite role stores a constant.|
|IRIW_fences and WRC_ar|Two reader fence sites in IRIW, each between strong loads. In WRC the relay path loads x before releasing y. Role order in the disassembly listing is not dynamic execution order.|
|RMW_compare|CUDA ATOM.E.CAS.STRONG.GPU and inline ATOMG.E.CAS.STRONG.GPU. Both retain the old value for output.|

## Diagnostics

Ran make gpu, bash scripts/check-tools.sh, python scripts/shared_audit.py original --out build/audit-original, the same command with rmw and build/audit-rmw, and python scripts/reproduce_racecheck.py. The two generated MP_ar smoke programs passed memcheck. Both collector runs passed memcheck, racecheck, synccheck and initcheck. Nsight Compute basic sections were collected for one smoke launch per backend. No full-suite profiling claim follows.

MP_shared passed the other three sanitizers but Racecheck exited 9 with ten warnings for lanes 0 and 2 and ten errors for distinct warps per backend. The RMW diagnostic control passed both placements on both backends. The one-word CUDA, scoped PTX, relaxed PTX and deliberately weak PTX probes each returned four warnings or four errors respectively, with child status 9. Ordered controls passed. Relaxed and weak kernel instruction hashes matched. The [Racecheck documentation](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html#racecheck-tool) describes shared-memory hazard detection. Identical diagnostics alone cannot establish source-level race equivalence. The original aligned atomic accesses meet the reviewed scope conditions. The evidence points to limited discrimination in this configuration. The precise tool implementation and vendor disposition remain unverified.
