#include <dappa_bench.h>

#include <cstdlib>
#include <iostream>
#include <vector>

#include "Param.h"

int main() {
  BenchStages stages, warm_stages;
  bench_stages_init(&stages);
  bench_stages_init(&warm_stages);
  bench_stage_begin(&stages, BENCH_STAGE_INIT);
  dappa_init(dpu_number);
  bench_stage_end(&stages);

  bench_stage_begin(&stages, BENCH_STAGE_ALLOC);
  std::vector<T> a(N);
  std::vector<uint32_t> hist(BINS);
  bench_stage_end(&stages);
  bench_stage_begin(&stages, BENCH_STAGE_LOAD);
  if (load_ref) {
    bench_load_bin((std::string(ref_path) + "/ref_t1.bin").c_str(), a.data(),
                   N * sizeof(T));
  } else {
#pragma omp parallel for
    for (uint64_t i = 0; i < N; i++) a[i] = (T)(i % (1u << DEPTH));
  }
  bench_stage_end(&stages);

  const std::string header = "typedef int32_t T;\n" +
                             dappa_define("BINS", BINS) +
                             dappa_define("DEPTH", DEPTH);

  auto iteration = [&]() {
    std::fill(hist.begin(), hist.end(), 0);
    DaPPA::Pipeline p(N);
    p.addHeader(header);
    p.stage(REDUCE(([](uint32_t* hist, T* x) { hist[(*x * BINS) >> DEPTH]++; }),
                   REDUCE_OUT(uint32_t, hist.data(),
                              ([](uint32_t* out, const uint32_t* in) {
                                for (uint32_t i = 0; i < BINS; i++)
                                  out[i] += in[i];
                              }),
                              BINS * sizeof(uint32_t)),
                   INPUT(T, a)));
    p.fetch(hist);
    if (!p.execute()) std::exit(EXIT_FAILURE);
  };
  dappa_run(iteration, [] {}, &stages, &warm_stages, warmup_iterations,
            iterations);

  if (check_correctness) {
    std::vector<uint32_t> expected(BINS, 0);
    if (load_ref) {
      bench_load_bin((std::string(ref_path) + "/ref_res.bin").c_str(),
                     expected.data(), BINS * sizeof(uint32_t));
    } else {
      for (uint64_t i = 0; i < N; i++) expected[(a[i] * BINS) >> DEPTH]++;
    }
    for (uint32_t i = 0; i < BINS; i++) {
      if (expected[i] != hist[i]) {
        std::cout << "Mismatch at index " << i << ": got " << hist[i]
                  << ", expected " << expected[i] << std::endl;
        return EXIT_FAILURE;
      }
    }
    std::cout << "the result is correct" << std::endl;
  }
  return 0;
}
