# Why the dependent load-buffering target was missed

**Finding.** On one RTX 2050, no target-preserving run produced (1,1) in 8,388,608 measured pairs. A changed program that stores first and waits before loading produced it 9,046 times. These control hits establish that the measurement path can record both ones. They do not count as witnesses for LB_dependency.

## What the outcome requires

Both global int32 words start at zero. All four accesses are relaxed and device scoped.

|Role A|Role B|
|---|---|
|r0 = load(x)|r1 = load(y)|
|store(y, r0)|store(x, 1)|

For (1,1), B's store feeds A's load. A must copy that value to y, which must feed B's load. If all four operations fit in a single interleaving respecting both threads' program orders, this would require B's store to precede its own earlier load. No such interleaving exists.

The data flow alone has no cycle. B stores a constant independent of its load. The [PTX ISA 9.3 no-thin-air discussion, §8.10.4](https://docs.nvidia.com/cuda/archive/13.3.0/parallel-thread-execution/index.html#memory-consistency-model) contrasts copies on both sides with independent stores on both sides. The mixed case here is an inference from the modeled relations. A permitted tuple need never be exhibited by a particular implementation.

## Independent checks and disagreement

Herd7 7.59 ran a separately authored C litmus for each row below with four CAT files. C syntax supplies events to the project's restricted PTX projection. The other three CAT files ship with Herd and serve as comparisons across memory models. None is an independently certified NVIDIA model. The original catalog translation, finite histories and bounded CUDA and PTX solvers agreed with the separate target input under the local CAT.

|Program|Local PTX projection|Original C11|RC11|SC|
|---|---|---|---|---|
|One copy, one constant|00, 10, 11|00, 10, 11|00, 10|00, 10|
|Two constants|00, 01, 10, 11|00, 01, 10, 11|00, 01, 10|00, 01, 10|
|Two copies|00|Unresolved|00|00|
|B stores first|00, 10, 11|00, 10, 11|00, 10, 11|00, 10, 11|

The local CAT checks acyclicity of data dependencies combined with reads-from. The installed rc11.cat instead includes all sequenced-before edges in its no-thin-air cycle check. It therefore rejects the cycle containing B's independent program-order edge. A separate interleaving enumerator reproduced the SC sets. For two copies, c11_orig.cat printed an unresolved equal-register symbol S8 alongside 00. The archive retains that raw output and records no concrete state set for this cell. The local CAT outside the reviewed catalog is diagnostic only.

## Resolving the disagreement for the exact input

Use A for the load of x, B for the store of its value to y, C for the load of y, and D for the constant store of 1 to x. In the target execution, D supplies A and B supplies C. The only direct data dependency is A → B. The chain D → A → B → C is grounded in a literal. The additional sequencing edge C → D closes a cycle only when the model includes that edge in its cycle check.

### CUDA C++20

The [CUDA 13.3 memory model](https://docs.nvidia.com/cuda/archive/13.3.0/cuda-programming-guide/05-appendices/cuda-cpp-memory-model.html) extends the ISO model with scopes. The probe uses aligned, initialized, disjoint int32 objects, only device-scoped atomic_ref accesses during the test, and two threads on one device in a common synchronization domain. There are no other conflicting accesses. The relaxed reads establish no synchronizes-with edges. Within the four operations the happens-before edges are A → B and C → D.

Under [N4861 intro.races](https://timsong-cpp.github.io/cppwp/n4861/intro.races), initialization precedes D in x's modification order and B in y's. Neither A nor C happens before the write it reads in the proposed execution. No intervening same-location modification forces a different value. The [C++20 ordering recommendation](https://timsong-cpp.github.io/cppwp/n4861/atomics.order) discourages self-justifying value computations. D needs no value from C, so 1 is independently supplied. The source rules checked here admit 11. They do not require a compiler to realize it. Original C11 CAT agreement is corroboration only.

### Emitted PTX 9.3

A fresh NVCC 13.3.73 C++20 O3 compilation for sm_86 matched the archived probe hashes. Both roles use ld.relaxed.gpu.b32 followed by st.relaxed.gpu.b32, consistent with the [CUDA atomic ABI](https://docs.nvidia.com/cuda/archive/13.3.0/ptx-writers-guide-to-interoperability/atomic-abi.html). The first store uses the loaded register. The second uses a register set to 1. All accesses use the same proxy and inclusive scopes. There are no fences or acquire/release patterns.

The [PTX causality and coherence rules, §§8.9–8.10](https://docs.nvidia.com/cuda/archive/13.3.0/parallel-thread-execution/index.html#memory-consistency-model) permit the local orders D before A on x and B before C on y. Base causality consists of A → B and C → D. Prefixing a base edge with an observation adds D → B and B → D. These last edges connect writes to **different** words. Neither reverses communication on the same word. The combined causality relation is not transitively closed. Imposing a global acyclicity check on it would introduce an extra restriction.

The independent checker enumerates the following choices without invoking Z3 or Herd. Each model has four candidates and three register tuples because the initial y value and a copy of zero can look identical.

|Source of A|Source of C|Local order on x|Local order on y|Tuple|
|---|---|---|---|---|
|Initial x|Initial y|A before D|C before B|00|
|Initial x|B|A before D|B before C|00|
|D|Initial y|D before A|C before B|10|
|D|B|D before A|B before C|11|

The pair 01 has no source for the 1 in y. Under SC only CDAB puts D before A. It yields 10. The other five interleavings yield 00. Schedule counts carry no probability interpretation.

### Reciprocal Herd7 experiments

[RC11, Lahav et al., §2.3](https://plv.mpi-sws.org/scfix/paper.pdf) deliberately strengthens the cycle check. In Herd7 7.59 the installed RC11 rule checks sequenced-before plus reads-from, while the local CAT uses data plus reads-from. To isolate the rule, the audit kept each litmus fixed, skipped only RC11's named no-thin-air check in a diagnostic invocation and separately replaced data with program order in a temporary copy of the local CAT. The installed and repository models are unchanged.

|Input|Baseline RC11|RC11 check skipped|Baseline local CAT|Stricter local copy|
|---|---|---|---|---|
|One copy|00, 10|00, 10, 11|00, 10, 11|00, 10|
|Two constants|00, 01, 10|00, 01, 10, 11|00, 01, 10, 11|00, 01, 10|
|Writer first|00, 10, 11|00, 10, 11|00, 10, 11|00, 10, 11|

These are sensitivity checks, not alternative specifications. The stricter rule explains the difference on the tested inputs. No equivalence of the models outside these inputs is implied. The symbolic two-copy control is kept outside the diagnostic matrix.

Run `PYTHONPATH=. python scripts/audit_lb.py` for the cold compilation, live Herd comparisons and independent derivations. Run `PYTHONPATH=. python scripts/audit_lb.py --replay` for offline validation using the pinned research solver. The artifact includes research/lb/disagreement.json and the matching probe in research/remaining/LB_dependency.json. External CAT hashes cover the top-level files. Reproduction also depends on the installed Herd libraries.

## GPU experiment

The final campaign used CUDA 13.3.73 at O3, SM 86, driver 610.78, CUDA atomic_ref and explicit inline PTX. Each variant ran on both backends in two placements with two timing settings, giving eight measured trials per row. Each trial used 262,144 fresh pairs in eight batches of 32,768. Each backend and variant placement had a separate uncounted warmup. All 448 measured batches agreed between device aggregation and raw host recount. There were no invalid rows or fallback batches. The earlier pilot is excluded.

|Variant|00|01|10|11|
|---|---:|---:|---:|---:|
|Adjacent words, 4 bytes apart|713,399|0|1,383,753|0|
|Separated words, 128 bytes apart|705,314|0|1,391,838|0|
|Separated, B address from scratch|1,608,269|0|488,883|0|
|Separated, B address with longer calculation|2,069,558|0|27,594|0|
|Control with two constants|216,441|453,696|1,427,015|0|
|Control with two copies|2,097,152|0|0|0|
|Control with B store before load and delay|1,333,074|0|755,032|9,046|

Two full warps execute 32 pairs per group, either within one CTA or across two CTAs. Each lane uses a distinct 256-byte row. No inter-role barrier or polling is used. Separate CTAs need not run on separate SMs. The first timing setting uses seed 137 and no skew. The other uses seed 911 and selects one role per group for a requested 1–512 ns sleep before its accesses. The delay setting is a request, not a measured latency. Timing settings are fixed in order, and lanes share warp scheduling. The counts describe these runs only. No independent-trial confidence bound is inferred.

The address probes add a read of immutable zero-filled scratch outside x and y. They include a completion check for zero offset. The formal comparison projects away that scratch read, sleep and collection operations. For the longer calculation the zero-preserving recurrence is u = u*u + u modulo 2^32. The top bit selects the displacement. No operation in B's tested pair consumes the result of B's y load except the later register output.

## Disassembly and interpretation

Inspection of the measured binaries showed the following.

* All 16 target kernels retained the y load before the independent x store in B's static instruction stream. A's x load supplied the register used by its y store.
* The assembler folded repeated constant multiplies in the first address treatment. The nonlinear treatment retained 32 consecutive dependent IMAD operations in each of its four kernels. For example, in the same-CTA CUDA kernel, B's strong load and store appeared at 0x500 and 0x530. A's load and store at 0x580 and 0x5a0 both used R5. The equivalent inline PTX kernel used offsets 0x4e0, 0x510, 0x560 and 0x580, with R7 carrying A's value.
* Delaying B's load address reduced the share of 10 from 66.37% with separated words to 1.32% with the nonlinear chain. This is consistent with the following store also being delayed, allowing A to read zero earlier. Removing A's dependency produced 01 but still no 11. B's reordered control requested a 2,000 ns sleep between store and load and produced 11 in all eight trials, split into 4,596 CUDA and 4,450 inline PTX instances.

The evidence favors an execution-order or timing limitation on this setup. Static instructions do not establish the order in which stores become visible. The control changes both order and timing, and no trace directly measures issue or visibility. These experiments cannot identify a unique microarchitectural cause or rule out the target on another build or device.

## Reproduction

Run from the project root with the research environment active. Offline replay checks the complete trial matrix, generated source hashes, register histograms, CAT projection and archived Herd output. The next command runs fresh formal checks. The last also generates and executes the GPU workload.

```bash
PYTHONPATH=. python scripts/lb_study.py --replay research/lb
PYTHONPATH=. python scripts/lb_study.py
PYTHONPATH=. python scripts/lb_study.py --gpu
python -m pytest -q tests/test_lb_study.py
```

New outputs go to build/lb-study. The GPU command prints the build directories containing lab.cu, lab.ptx and lab.sass. The binary and SASS hashes describe the recorded run and are not cross-machine reproducibility requirements. Inspect the fresh disassembly when changing architectures or compilers.
