#pragma once
// Shared DaPPA harness: DPU count, DPU-side source, and the timing loop.

#include <benchmark.h>
#include <dappa.h>
#include <device.h>

#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>

// Use exactly the requested DPUs; DaPPA otherwise caps at DAPPA_MAX_DPU_COUNT.
static inline void dappa_init(uint32_t dpus) {
  DaPPA::Device::dpuCountAvailable = dpus;
}

// Declares code on the host and keeps its text for Pipeline::addHeader.
#define DAPPA_SHARED(name, ...) \
  __VA_ARGS__                   \
  static const char* name = #__VA_ARGS__;

#define DAPPA_STR(...) #__VA_ARGS__
#define DAPPA_XSTR(...) DAPPA_STR(__VA_ARGS__)

static inline std::string dappa_define(const char* name, uint64_t value) {
  return "#define " + std::string(name) + " " + std::to_string(value) + "\n";
}

// Reads a shared benchmark header so the DPU program can include it.
static inline std::string dappa_bench_source(const char* name) {
  std::ifstream in(std::string(BENCH_DIR) + "/" + name);
  std::stringstream text;
  text << in.rdbuf();
  return text.str();
}

// Times warmup and measured iterations. Pipeline::execute() covers write,
// launch, and read, so each iteration is charged to the kernel stage.
template <typename Iteration, typename Reset>
static void dappa_run(Iteration iteration, Reset reset_state,
                      BenchStages* stages, BenchStages* warm_stages,
                      uint32_t warmup, uint32_t measured) {
  BenchTimer timer;
  BenchStats warmup_stats;
  bench_stats_init(&warmup_stats);
  for (uint32_t i = 0; i < warmup; i++) {
    reset_state();
    bench_start(&timer, 0);
    bench_stage_begin(warm_stages, BENCH_STAGE_KERNEL);
    iteration();
    bench_stage_end(warm_stages);
    bench_stop(&timer, 0);
    bench_stats_update(&warmup_stats, timer.time[0]);
  }
  if (warmup > 0) bench_stats_print("dappa_warmup", &warmup_stats);

  reset_state();
  BenchStats stats;
  bench_stats_init(&stats);
  for (uint32_t i = 0; i < measured; i++) {
    bench_start(&timer, 0);
    bench_stage_begin(stages, BENCH_STAGE_KERNEL);
    iteration();
    bench_stage_end(stages);
    bench_stop(&timer, 0);
    bench_stats_update(&stats, timer.time[0]);
  }
  bench_stats_print("dappa", &stats);
  bench_stages_report("dappa", stages);
  bench_stages_report("dappa_cold", warm_stages);
}
