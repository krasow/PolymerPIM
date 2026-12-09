# Reproducibility Errors

## DPU rank timeout at 2048 DPUs

**When:** rarely, during `benchmarks/run_paper_results.sh`, almost always on a 2048-DPU case.
Not specific to a benchmark or programming model; once it happens, every later 2048-DPU trial fails.

**Symptom:** each trial fails at DPU allocation (`real=0.05`), before any kernel runs:

```
File ../../../../backends/ufi/src/ufi.c Func ufi_bit_config Line 95
File ../../../../backends/ufi/src/ufi_config.c Func dpu_bit_config Line 238
File ../../../../backends/ufi/src/ufi_config.c Func ci_reset_rank Line 1024
File ../../../../backends/api/src/dpu_config.c Func dpu_reset_rank Line 37
.../opt/SimplePIM/lib/management/Management.c:10(table_management_init): DPU Error (result timeout)
Command exited with non-zero status 1
APP_TIME real=0.05 user=0.03 sys=0.02 maxrss=6192
```

The run then ends with:

```
error: failed trials (rerun with --resume):
  multitask_classifier/simplepim/2048/524288/trial-1: runtime_timed_out (exit 124)
  multitask_classifier/simplepim/2048/524288/trial-2: runtime_failed (exit 1)
  red/polymerpim/2048/1048576/trial-1: runtime_failed (exit 1)
  red/julia/2048/1048576/trial-1: runtime_failed (exit 1)
  red/baseline/2048/1048576/trial-1: runtime_failed (exit 1)
  red/simplepim/2048/1048576/trial-1: runtime_failed (exit 1)
  ...
```

`dmesg` around the failure:

```
[ 4098.860332] perf: interrupt took too long (2887 > 2500), lowering kernel.perf_event_max_sample_rate to 69250
[ 4991.109002] perf: interrupt took too long (3739 > 3608), lowering kernel.perf_event_max_sample_rate to 53250
[ 6474.589204] perf: interrupt took too long (4728 > 4673), lowering kernel.perf_event_max_sample_rate to 42250
[ 7627.087307] perf: interrupt took too long (5927 > 5910), lowering kernel.perf_event_max_sample_rate to 33500
[ 9291.730056] conntrack: generic helper won't handle protocol 47. Please consider loading the specific helper module.
[11175.633459] perf: interrupt took too long (7772 > 7408), lowering kernel.perf_event_max_sample_rate to 25500
[40322.709918] perf: interrupt took too long (9769 > 9715), lowering kernel.perf_event_max_sample_rate to 20250
[51432.330620] perf: interrupt took too long (12239 > 12211), lowering kernel.perf_event_max_sample_rate to 16250
```

**Fix:** reboot the machine; rerunning without a reboot fails the same way. Then resume:

```bash
cd benchmarks
./run_paper_results.sh
```

Every step in `run_paper_results.sh` passes `--resume`, so only failed or unfinished trials rerun.
