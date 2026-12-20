# GPU Memory Model Lab

The lab asks which register tuples occur, which rules justify them, and how launch placement affects the sample. An experiment tests one compiled program on one machine.

## Follow a message

In MP_cross_release, the writer publishes x=1 followed by y=1. Both stores use release ordering. The reader uses acquire loads of y and then x. Seeing y=1 and x=0 would violate the publication guarantee under the stated scope and initialization assumptions. Seeing y=0 and x=1 is different. The reader can run between the two writes. Use `gmml describe MP_cross_release` to inspect the predicate, orders, scopes, candidates and backend availability.

## Specification and compilation

YAML is decoded with duplicate-key detection. The strict Pydantic types in spec.py also form the intermediate representation. A program has one to four roles, up to eight aligned int32 locations and one to eight final registers. Registers appear in source order. A store or RMW value can name an earlier local register. CAS returns the observed old value, including on failure. Scope checks conservatively require all participants to be included. Thread scope is restricted to single-role programs. Mixed block/device scopes require a common block. Shared locations require block scope. The system tests use GPU participants on one device.

The examples under gmml/litmus are executable specifications. Each includes its initial state, threads, target and placement. Use `gmml run NAME` or supply a YAML path. The generator maps names to positional variables and emits one kernel per case. CUDA uses cuda::atomic_ref over aligned int storage. PTX uses volatile assembly, explicit address conversions and a memory clobber. A compiler barrier alone cannot provide hardware ordering. PTX uses acq_rel for one-sided fences, which strengthens those experiments. SC loads and stores follow the [CUDA 13.3 Atomics ABI](https://docs.nvidia.com/cuda/archive/13.3.0/ptx-writers-guide-to-interoperability/atomic-abi.html) with a leading SC fence and an acquire load or relaxed store. The PTX backend widens isolated single-role relaxed thread-scope loads and stores to CTA scope. It rejects other thread-scope operations and SC RMWs. Only PTX accepts red and membar. The toolkit assembler validates instructions for the selected target.

Inspect the generated lab.cu, lab.ptx, lab.sass, cubin, nvdisasm output, logs and commands.jsonl under build. Matrix mode compares host and ptxas optimization levels 0 and 3 across both backends. Summaries count selected mnemonic spellings and include harness instructions. Inspect the raw files before inferring compiler mappings.

## Launch and collection

A host-filled 96-byte row holds locations, output slots and per-role completion and SM samples. Every batch resets its rows before launch. Shared tests use a block barrier before the measured region. A role writes only its own outputs. Collection waits for kernel completion. There is no device-wide spin barrier. Batches are capped at one million rows and half the available device memory. The explicit MiB budget includes device rows and optional partial histograms.

* `--aggregation host` copies all rows and counts exact signed tuples on the host. It remains the default.
* `--aggregation gpu` launches a separate kernel after device synchronization. Groups of 256 threads count binary register vectors, same-SM observations and invalid rows using block-local counters. The host merges the partial histograms. One nonbinary value causes a full raw-row recount of that batch. No values are truncated or dropped.
* `--aggregation verify` compares each binary batch with a raw-row recount of exactly the same executions. A mismatch fails the run. Inspect reduced_batches, fallback_batches and collection_ms per trial. See the [requirements audit](acceptance.md) for results.

The collector uses one 1,036-byte partial histogram per group of 256 rows. A high-cardinality histogram can still consume host memory.

|Placement|Role i|
|---|---|
|same_warp|Lane i|
|same_block|Lane 2i in warp zero|
|different_warps|Lane zero in warp i|
|different_blocks|Thread zero of block i within an instance|

Same-warp branches can serialize. Even different blocks need not overlap. The smid sample precedes the role's operations. Same-SM and different-SM counts describe these samples. They cannot establish simultaneous residency. Delays are seeded nanosleep requests with no precise timing guarantee. The scheduler remains nondeterministic.

Each trial starts a process. Warmups run separately and can warm the device but do not retain a CUDA context. The host clock covers batch initialization through histogram updates. launch_sync_ms includes launch and synchronization. Throughput excludes process startup and file I/O. Use --timeout per process or Ctrl+C. Failed runs preserve finished trials and mark the unaccounted remainder incomplete. Check diagnostic files before interpreting anomalies.

## Reading the data

Report frequencies divide by valid executions. Trial standard deviation and cumulative rates describe variability. Exact and Wilson intervals assume independent binomial sampling. After zero hits in n trials the illustrative one-sided 95% upper limit is 1 minus 0.05 raised to 1/n. Correlation from scheduling, shared batches, power state or other work can invalidate these intervals. Repeat across fresh processes, seeds, placements and architectures. See [classification rules](models.md).
