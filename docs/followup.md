# Why the initial campaign saw no targets

The original 101 experiment records comprised 50 targets classified as forbidden, 37 as unknown and 14 as allowed by the local checker. These categories describe the target, not the observed outcomes. Expecting a positive count from every case would misinterpret the suite.

All 83 default same-block records put the roles in warp zero. These and the four explicit same-warp records each returned just one register tuple. All 14 records using distinct warps or blocks produced multiple tuples. The original compact row kept x and y four bytes apart. Separate switch branches also gave different roles separate instruction sequences. These facts suggested testing both placement and address layout.

## Controlled comparison

The probe used 256-byte rows in both padded layouts, with x and y either 4 or 128 bytes apart. The uniform variant selects pointers by role and then executes a common store and load. This preserves each role's operations. The generated PTX-backend SASS for separated cross-block SB shows STG.E.STRONG.GPU followed by LDG.E.STRONG.GPU. The SC fence variant includes MEMBAR.SC.GPU between them.

The first sweep varied backend, layout, dispatch and placement. Of 32 records with 500,000 instances each, one PTX separated uniform cross-block instance returned (0,0). On the same warp, relaxed uniform dispatch always returned (1,1) and the branched version always returned (1,0). That difference shows how the harness can affect the distribution.

The subsequent cross-block trials used 128 threads per block, batches of 32,768, no sleep, four million instances per cell in four processes and seeds 901–904. The table gives the number of times both readers saw initial values.

|Variant|CUDA 4 B|CUDA 128 B|PTX 4 B|PTX 128 B|
|---|---:|---:|---:|---:|
|Relaxed, target (0,0)|0|2|0|6|
|Relaxed, target (9,7)|0|1|0|3|
|SC fence per role, target (0,0)|0|0|0|0|

The second test initializes x to 7 and y to 9. Each role stores 1 and then reads the other location. Seeing (9,7) rules out untouched zero-filled result slots as a sufficient explanation. The fenced control tested the same placement. No fenced target was observed in 16 million instances. The hardware experiment alone cannot establish a prohibition.

All 13 follow-up target hits occurred with the 128-byte separation, uniform dispatch and different blocks. These are rare observations on a single RTX 2050. The original absence is consistent with scheduling, close placement and limited sampling. We cannot isolate a specific cache mechanism, prove the adjacent layout excludes this outcome, or rank backends from these counts. The probe and replication ran in a fixed order and overlapped other development work. The original sweep had no performance-counter evidence. Subsequent profiles cover only the message-passing smoke kernel.

## Reproduction

Run from the repository in the configured WSL environment. The original records are kept. Archive an existing probe directory before repeating that sweep.

```bash
python scripts/probe.py
python scripts/replicate.py
python scripts/replicate.py --layout adjacent
python scripts/audit_sb.py
gmml regression results
gmml formal SB_different_blocks --pairs --result results/replication/SB_different_blocks_ptx_*.json
```

Use one matching JSON file for the formal command. The audit recomputes hits from raw trials, compares CSV and JSON counts and checks the fenced predicate. The combined report includes both the original campaign and controls. See [model limits](models.md) for the interpretation of Herd results.

## Windows host prerequisites

The initial runs lacked Windows host access. After the owner enabled access, both CUDA and PTX passed memcheck and produced Nsight Compute metrics. The following notes describe the original troubleshooting steps. The lab does not change machine-wide policy.

* Compute Sanitizer reported WDDM debugger initialization failure, including with compile-time memcheck instrumentation. A Windows administrator can review the [NVIDIA WSL debug interface prerequisite](https://docs.nvidia.com/nsight-visual-studio-code-edition/latest/install-setup/) for the EnableInterface DWORD under HKLM\\SOFTWARE\\NVIDIA Corporation\\GPUDebugger.
* Nsight Compute reported ERR_NVGPUCTRPERM even for LaunchStats. NVIDIA specifies that [WSL performance counter access](https://docs.nvidia.com/nsight-compute/ProfilingGuide/) is controlled from the Windows NVIDIA Control Panel. The host administrator must decide whether broader counter access is acceptable.

After authorized host changes, run `make gpu` and `bash scripts/check-tools.sh`. Check build/tool-check for separate per-backend logs. An application exit code alone cannot certify a tool run.
