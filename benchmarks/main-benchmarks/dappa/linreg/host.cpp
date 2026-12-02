#include <dappa_bench.h>

#include <cstdlib>
#include <iostream>
#include <vector>

#include "Param.h"

// Rows match cpu-verification's AoS file: DIM features, label, 8-byte padding.
constexpr uint32_t ROW_ELEMS = ((DIM + 1) * sizeof(T) + 7) / 8 * 2;

DAPPA_SHARED(kTypes, typedef struct { T v[ROW_ELEMS]; } Row;
             typedef struct { int64_t g[DIM]; } Grad;)

int main() {
  BenchStages stages, warm_stages;
  bench_stages_init(&stages);
  bench_stages_init(&warm_stages);
  bench_stage_begin(&stages, BENCH_STAGE_INIT);
  dappa_init(dpu_number);
  bench_stage_end(&stages);

  bench_stage_begin(&stages, BENCH_STAGE_ALLOC);
  std::vector<Row> rows(N);
  bench_stage_end(&stages);
  bench_stage_begin(&stages, BENCH_STAGE_LOAD);
  if (load_ref) {
    bench_load_bin((std::string(ref_path) + "/AoS/rows.bin").c_str(),
                   rows.data(), N * sizeof(Row));
  } else {
#pragma omp parallel for
    for (uint64_t i = 0; i < N; i++) {
      for (uint32_t j = 0; j <= DIM; j++) {
        rows[i].v[j] = (T)((i * (DIM + 1) + j) % 256);
      }
    }
  }
  bench_stage_end(&stages);

  const std::string header =
      "typedef int32_t T;\n" + dappa_define("DIM", DIM) +
      dappa_define("ROW_ELEMS", ROW_ELEMS) +
      dappa_define("scaling_shift", scaling_shift) + kTypes + "\n";
  std::vector<T> weights(DIM, 0);
  Grad grad;

  auto iteration = [&]() {
    grad = Grad{};
    DaPPA::Pipeline p(N);
    p.addHeader(header);
    p.stage(REDUCE(([](Grad* grad, Row* r, T* w) {
                     T err = -r->v[DIM];
                     for (uint32_t j = 0; j < DIM; j++) err += r->v[j] * w[j];
                     err >>= scaling_shift - scaling_shift / 2;
                     for (uint32_t j = 0; j < DIM; j++)
                       grad->g[j] += (r->v[j] >> (scaling_shift / 2)) * err;
                   }),
                   REDUCE_OUT(Grad, &grad, ([](Grad* out, const Grad* in) {
                                for (uint32_t j = 0; j < DIM; j++)
                                  out->g[j] += in->g[j];
                              })),
                   INPUT(Row, rows), PARAMETER(T, weights.data(), DIM * sizeof(T))));
    p.fetch(&grad);
    if (!p.execute()) std::exit(EXIT_FAILURE);
  };
  dappa_run(iteration, [] {}, &stages, &warm_stages, warmup_iterations,
            iterations);

  if (check_correctness && load_ref) {
    std::vector<int64_t> expected(DIM);
    bench_load_bin((std::string(ref_path) + "/ref_grads.bin").c_str(),
                   expected.data(), DIM * sizeof(int64_t));
    for (uint32_t j = 0; j < DIM; j++) {
      if (expected[j] != grad.g[j]) {
        std::cerr << "Mismatch at gradient " << j << ": got " << grad.g[j]
                  << ", expected " << expected[j] << std::endl;
        return EXIT_FAILURE;
      }
    }
    std::cout << "All results match after " << iterations << " iterations."
              << std::endl;
  }
  return 0;
}
