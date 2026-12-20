# Adaptive hardware campaign

The research question is whether sampling based on observed outcomes discovers a wider range of register pairs under the same instance budget. The experiment uses the existing CUDA relaxed store-buffering (SB) kernels. It changes scheduling conditions without adding coordination between roles. Each thread stores 1 to its own location and then reads its peer's location. All words start at zero. The target pair is (0, 0). Distinct outcome coverage counts unique ordered register pairs, up to four. No unique execution graph is inferred.

## Portable evaluation

Use a host with one GPU in the NVIDIA inventory, a compatible CUDA toolkit and driver, an installed lab and an empty or matching output folder. Run this from the repository root.

```python
import json
from pathlib import Path
from gmml.adaptive import run

config = json.loads(Path("configs/hardware.json").read_text())
for seed in config.pop("seeds"):
    result = run(Path("build/paired") / str(seed), seed, **config)
    print(seed, result["summary"])
```

Each policy receives the same number of steps and instances per step. Four arms are defined in gmml/adaptive.py.

| Placement | Layout | Dispatch | Threads per block | Batch limit | Delay bound (ns) |
|---|---|---|---:|---:|---:|
| Same warp | Compact | Branched | 64 | 8192 | 0 |
| Different warps | Compact | Branched | 128 | 16384 | 100 |
| Different blocks | Adjacent | Uniform | 128 | 32768 | 0 |
| Different blocks | Separated | Uniform | 128 | 32768 | 0 |

The launch widths and batch sizes change available parallelism and resource pressure. Occupancy and contention are not measured directly. Locations are private to each pair, so there is no extra writer to either word. Most arms differ along several axes. Only the last pair isolates spacing within equal-sized rows. Each measurement is one fresh process, no warmup, with collector verification, a 64 MiB allocation budget and 60-second process timeout. Only the delayed arm consumes the seed for sleep selection.

## Policy and interpretation

A seed-specific permutation sets the initial four trials of each policy. Fixed repeats the permutation. Adaptive then maximizes mean reward plus sqrt(2 log(total trials) / arm visits), breaking ties by permutation order. Reward equals a quarter of trial tuple diversity plus the number of tuples new to the policy plus two for any target hit. Replaying the same ordered histograms and seed reconstructs choices. Real GPU schedules can differ. The two policies alternate first position by trial and seed. Budgets of four steps or less cannot test the feedback phase.

Report valid instances, counts, distinct tuple growth, per-trial target rates, sample standard deviation across trials and time to the end of the first trial with a target. Missing discovery times are right-censored. Times use the runtime measurement interval including transfer and collection, excluding compilation and process startup. Trial rates mix configurations and adaptive choices. Do not interpret these as IID Bernoulli samples. No formal impossibility or compiler defect follows from a frequency difference.

## Resuming and importing

Each successful trial replaces campaign.json atomically. Interrupt with Ctrl+C and repeat the same call to resume. Only one writer may use a directory. An interrupted trial is retried. Use a new directory for a different device, compiler version or budget. The manifest carries device model, compute capability, driver, NVCC, PTX ISA, binary digest, specification hashes, compiler command, launch settings and histograms. PTX file table paths are redacted before hashing. Keep the manifest and sibling digest-named PTX and SASS files together when transferring. Raw private device identifiers from the existing runner remain in temporary storage only.

Call `gmml.adaptive.load(Path("copied-folder"))` to read an imported checkpoint without executing its contents. Call `gmml.adaptive.compare(Path("first"), Path("second"))` for complete campaigns with matched seeds, specs and budgets. These operations verify artifact digests, reconstruct plans, check histogram accounting and recompute summaries. They cannot authenticate an untrusted producer. Compare device and compiler metadata alongside the number of matched launch pairs. Diverging adaptive trajectories confound architecture effects. This infrastructure alone establishes no multi-architecture result.
