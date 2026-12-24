# PolymerPIM

PolymerPIM is a C++ and Julia library for programming UPMEM DPUs with vector
expressions. Operations are automatically fused and JIT-compiled into DPU
kernels.

## Build

```bash
source /usr/upmem_env.sh
make install BACKEND=hw PIPELINE=1 JIT=1
make test PIPELINE=1 JIT=1
```

`make` installs the repository-local dependencies on first use. Use
`BACKEND=simulator` when DPU hardware is unavailable.

JIT-compiled kernels are written to `build/jit` under the working directory
and removed at `shutdown()`. Set `POLYMERPIM_JIT_DIR` to put them elsewhere:
each process then uses its own `polymerpim-jit-<pid>` subdirectory and removes
only that.

### Legion runtime

`RUNTIME=legion` runs the same front end on
[upmem-legion](https://github.com/PrescienceLab/upmem-legion) instead of the
UPMEM SDK directly. Vectors become Legion regions partitioned over DPU ranks,
and the Legion mapper decides where they live.

```bash
make test RUNTIME=legion PIPELINE=1 JIT=1
```

The first build clones upmem-legion into `opt/upmem-legion` and builds its
shared libraries in `legion/`. Legion allocates whole ranks (up to 64 DPUs
each), so the requested DPU count is rounded up to whole ranks. Pass extra
Legion flags through `POLYMERPIM_LEGION_ARGS`, for example
`-ll:dpu_granule 256`.

Rank memory uses upmem-legion's blocked layout (`-ll:dpu_layout blocked`), so
each DPU holds one contiguous shard of every vector, as with the native
runtime. Eager mode, fusion and JIT all work, and each rank loads a JIT binary
only when a launch on it needs one.

To profile, set `POLYMERPIM_LEGION_ARGS="-lg:prof 1 -lg:prof_logfile prof_%.gz"`
and open the result with `legion_prof view prof_0.gz` (`legion_prof trace`
writes a file for ui.perfetto.dev). `scripts/install_legion_prof.sh` builds
`legion_prof` into `opt/legion_prof/bin`. `scripts/legion_overlap.py prof_0.gz`
reports how much rank-to-rank copy time ran while another rank computed.

Known limitation: nothing moves data between DPUs of one rank, since Legion
treats a rank as a single memory. Every kernel operand must give a DPU the same
elements; a mismatch aborts instead of computing wrong results. Intra-rank
copies are a TODO (see `check_aligned` in
`host/backends/legion/legion_backend.cc`).

## C++ API

Include `<polymerpim.h>` and link against `libpolymerpim`:

```cpp
#include <polymerpim.h>

using namespace polymerpim;

init(64);
{
  std::vector<int32_t> host_a{1, 2, 3, 4};
  std::vector<int32_t> host_b{10, 10, 10, 10};
  int32_t centroid = 3;

  DPUVector<int32_t> a(host_a);
  DPUVector<int32_t> b(host_b);
  auto result = sqr(a - centroid) + b;
  auto total = sum(result);             // lazy reduction

  std::vector<int32_t> values = result.to_cpu();
  auto scalar = total.get();
}
shutdown();
```

Expressions remain lazy until a read, `fence(vector)`, or `sync()`. Small indexed
reductions can stay local to each DPU until read:

```cpp
DPULocalVector<int32_t> bins(256);
bins[index] += 1;
std::vector<int32_t> histogram = bins.to_cpu();
```

The public header is installed under `include/polymerpim`; implementation
headers under `host/detail` are private.

## Julia API

PolymerPIM.jl provides the same lazy execution model through Julia arrays,
broadcasts, reductions, and local accumulators:

```julia
using PolymerPIM

a = DPUVector(Int32[1, 2, 3, 4])
b = DPUVector(fill(Int32(10), 4))

result = abs2.(a .- 3) .+ b
total = sum(result)

Array(result)
total[]
```

See the [Julia API guide](julia/README.md) for installation, supported
operations, synchronization, JIT inspection, and tests.

## Benchmarks

The self-contained benchmark suite and runner are documented in
[benchmarks/README.md](benchmarks/README.md).
