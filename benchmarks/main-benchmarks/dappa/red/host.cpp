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
  bench_stage_end(&stages);
  bench_stage_begin(&stages, BENCH_STAGE_LOAD);
  if (load_ref) {
    bench_load_bin((std::string(ref_path) + "/ref_t1.bin").c_str(), a.data(),
                   N * sizeof(T));
  } else {
#pragma omp parallel for
    for (uint64_t i = 0; i < N; i++) a[i] = (T)(i % 1000);
  }
  bench_stage_end(&stages);

  T sum = 0;
  auto iteration = [&]() {
    sum = 0;
    DaPPA::Pipeline p(N);
    p.addHeader("typedef int32_t T;\n");
    p.stage(REDUCE(([](T* sum, T* x) { *sum += *x; }), REDUCE_OUT(T, &sum),
                   INPUT(T, a)));
    p.fetch(&sum);
    if (!p.execute()) std::exit(EXIT_FAILURE);
  };
  dappa_run(iteration, [] {}, &stages, &warm_stages, warmup_iterations,
            iterations);

  if (check_correctness) {
    T expected = 0;
    if (load_ref) {
      bench_load_bin((std::string(ref_path) + "/ref_res.bin").c_str(),
                     &expected, sizeof(T));
    } else {
      for (uint64_t i = 0; i < N; i++) expected += a[i];
    }
    if (expected != sum) {
      std::cout << "Mismatch: got " << sum << ", expected " << expected
                << std::endl;
      return EXIT_FAILURE;
    }
    std::cout << "the result is correct" << std::endl;
  }
  return 0;
}
