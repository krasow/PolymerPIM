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
  std::vector<T> a(N), b(N), res(N);
  bench_stage_end(&stages);
  bench_stage_begin(&stages, BENCH_STAGE_LOAD);
  if (load_ref) {
    bench_load_bin((std::string(ref_path) + "/ref_a.bin").c_str(), a.data(),
                   N * sizeof(T));
    bench_load_bin((std::string(ref_path) + "/ref_b.bin").c_str(), b.data(),
                   N * sizeof(T));
  } else {
#pragma omp parallel for
    for (uint64_t i = 0; i < N; i++) {
      a[i] = (T)(i % 10);
      b[i] = (T)((i / 10) % 10);
    }
  }
  bench_stage_end(&stages);

  const std::string header =
      "#include <stdlib.h>\ntypedef int32_t T;\n#define OPERATION(a, b) " +
                             std::string(DAPPA_XSTR(OPERATION(a, b))) + "\n";

  auto iteration = [&]() {
    DaPPA::Pipeline p(N);
    p.addHeader(header);
    p.stage(MAP(([](T* c, T* a, T* b) { *c = OPERATION(*a, *b); }),
                OUTPUT(T, res), INPUT(T, a), INPUT(T, b)));
    p.fetch(res);
    if (!p.execute()) std::exit(EXIT_FAILURE);
  };
  dappa_run(iteration, [] {}, &stages, &warm_stages, warmup_iterations,
            iterations);

  if (check_correctness) {
    std::vector<T> expected(N);
    if (load_ref) {
      bench_load_bin((std::string(ref_path) + "/ref_res.bin").c_str(),
                     expected.data(), N * sizeof(T));
    } else {
      for (uint64_t i = 0; i < N; i++) expected[i] = OPERATION(a[i], b[i]);
    }
    for (uint64_t i = 0; i < N; i++) {
      if (expected[i] != res[i]) {
        std::cerr << "Mismatch at index " << i << ": CPU result = "
                  << expected[i] << ", DPU result = " << res[i] << std::endl;
        return EXIT_FAILURE;
      }
    }
    std::cout << "All results match after " << iterations << " iterations."
              << std::endl;
  }
  return 0;
}
