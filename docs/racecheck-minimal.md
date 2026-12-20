# One-word Racecheck reproducer

**Finding.** The aligned MP_shared atomic accesses are race-free under CUDA C++ and PTX. Compute Sanitizer 2026.2.1.0 flags them as shared-memory hazards. Treating those reports as evidence of a language-level data race would be a false positive. This conclusion is specific to the inspected accesses and scopes. A deliberately racy control produces the same diagnostic.

## Reproduce without the lab

Only experiments/racecheck_min.cu, CUDA and Compute Sanitizer are needed. Run each invocation separately because a reported hazard returns status 9.

```bash
mkdir -p build/minrace
nvcc -std=c++20 -O3 -lineinfo -arch=sm_86 experiments/racecheck_min.cu -o build/minrace/repro
compute-sanitizer --tool racecheck --error-exitcode 9 build/minrace/repro 32
compute-sanitizer --tool racecheck --error-exitcode 9 build/minrace/repro 2
```

The kernel initializes one shared int to zero and synchronizes all 64 threads. Thread 0 stores 1 with block-scoped release semantics. Thread 2 or 32 loads with block-scoped acquire semantics. No other thread accesses the word after initialization. There is no payload, second location, loop, delay or lab runtime. The host checks the CUDA calls and returns the loaded value in the output.

Run `python scripts/reproduce_racecheck.py` for the full comparison. It uses only the Python standard library, NVCC, cuobjdump, nvidia-smi and Compute Sanitizer. The runner keeps exit 9 when it detects findings on the race-free atomic probes. An unexpected hazard location, missing participant, failed control or malformed summary fails the diagnostic separately.

## Why the atomic tests are race-free

1. [CUDA C++ Programming Guide 13.3, section 5.7.4](https://docs.nvidia.com/cuda/archive/13.3.0/cuda-programming-guide/05-appendices/cuda-cpp-memory-model.html) requires at least one conflicting access to lack atomicity at a scope covering its peer for a data race. Both post-barrier operations use block-scoped atomic references in one block. The plain initialization happens before both. A load of 1 additionally observes the only release store. A load of 0 does not require a release/acquire handoff for atomicity.
2. [PTX ISA 9.3, sections 8.4–8.7.1](https://docs.nvidia.com/cuda/archive/13.3.0/parallel-thread-execution/index.html#memory-consistency-model) classifies relaxed, release and acquire operations as strong. Here the conflicting accesses cover the same four bytes, use the same generic proxy and have mutually inclusive CTA scope. They are morally strong under the ISA. This excludes a PTX data race even when the accesses lack a causal ordering.
3. In the weak PTX control, the conflicting accesses are weak and lack a synchronization edge between them. The earlier initialization barrier orders neither against the other. The ordered control adds a second block barrier between the weak store and load, removing the race.

The same argument applies separately to each atomic word in MP_shared. Both the payload and flag are atomic there. A non-atomic payload accessed without a successful handoff would need a different analysis. The classification uses the documented rules and actual instructions independently of the lab oracle, Herd model and outcome frequencies.

## Observations

RTX 2050, sm_86, driver 610.78, NVCC 13.3.73, Compute Sanitizer 2026.2.1.0. Each column represents one launch in byte-level hazard mode. A single four-byte conflict produces four reports. The default analysis mode aggregated the standalone thread-32 run into one error.

| Program | Reader 2 | Reader 32 | Values read by 2 and 32 |
| --- | --- | --- | --- |
| CUDA atomic_ref release/acquire | 4 warnings | 4 errors | 1, 1 |
| PTX release/acquire | 4 warnings | 4 errors | 1, 0 |
| PTX relaxed CTA | 4 warnings | 4 errors | 1, 0 |
| PTX weak, deliberately racy | 4 warnings | 4 errors | 1, 1 |
| PTX weak with intervening barrier | Clean | Clean | 1, 1 |

Both CUDA atomic readers observed the release and Racecheck still reported the conflict. The relaxed and weak PTX variants differ in the qualifiers visible in their emitted PTX. Their **entire kernel instruction encodings matched** on this machine. The SHA-256 over both halves of every instruction in cuobjdump display order was `7aade38c4aedb53e16da671ec7b74090745ebf4f47a3c8c5d90bacc03e1bd9db`. This comparison excludes source paths, host code and debug metadata. The instruction stream alone cannot distinguish those two cases. Release/acquire has a different encoding and was checked separately.

[Racecheck](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html) reports the shared access hazard. These experiments demonstrate a diagnostic limitation for the tested binaries. They establish neither the internal implementation of the detector nor a vendor-confirmed defect. Keep unsuppressed checks for new addresses, partial overlaps, other proxies, insufficient scopes, unsynchronized initialization and non-atomic accesses.

The local build/minrace directory contains summary.json and the generated sources, emitted PTX, disassemblies, device outputs and raw hazard logs for all five cases. The return values can vary across runs. See the [two-word lab experiment](shared-racecheck.md) for the original trace and the separate RMW control.
