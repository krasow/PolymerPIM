#include <dappa_bench.h>

#include <climits>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "Param.h"

#ifndef RED_T
typedef int32_t RED_T;
#endif

DAPPA_SHARED(kTypes, typedef struct { T x[DIM]; } Point;)

int main() {
  if (K != 1) {
    std::cerr << "dappa knn supports K = 1 only" << std::endl;
    return EXIT_FAILURE;
  }
  BenchStages stages, warm_stages;
  bench_stages_init(&stages);
  bench_stages_init(&warm_stages);
  bench_stage_begin(&stages, BENCH_STAGE_INIT);
  dappa_init(dpu_number);
  bench_stage_end(&stages);

  bench_stage_begin(&stages, BENCH_STAGE_ALLOC);
  std::vector<Point> points(N);
  std::vector<T> query(DIM);
  bench_stage_end(&stages);
  bench_stage_begin(&stages, BENCH_STAGE_LOAD);
  if (load_ref) {
    bench_load_bin((std::string(ref_path) + "/AoS/rows.bin").c_str(),
                   points.data(), N * sizeof(Point));
    bench_load_bin((std::string(ref_path) + "/ref_query.bin").c_str(),
                   query.data(), DIM * sizeof(T));
  } else {
#pragma omp parallel for
    for (uint64_t i = 0; i < N; i++) {
      for (uint32_t d = 0; d < DIM; d++) {
        points[i].x[d] = (T)((i * (DIM + 1) + d) % 256);
      }
    }
    for (uint32_t d = 0; d < DIM; d++) query[d] = (T)(d * 17 % 128);
  }
  bench_stage_end(&stages);

  const std::string header = "typedef int32_t T;\ntypedef int32_t RED_T;\n" +
                             dappa_define("DIM", DIM) + kTypes + "\n";
  RED_T nearest;

  auto iteration = [&]() {
    nearest = INT32_MAX;
    DaPPA::Pipeline p(N);
    p.addHeader(header);
    p.stage(REDUCE(([](RED_T* nearest, Point* p, T* q) {
                     RED_T dist = 0;
                     for (uint32_t d = 0; d < DIM; d++) {
                       T diff = p->x[d] - q[d];
                       dist += diff * diff;
                     }
                     if (dist < *nearest) *nearest = dist;
                   }),
                   REDUCE_OUT(RED_T, &nearest,
                              ([](RED_T* out, const RED_T* in) {
                                if (*in < *out) *out = *in;
                              })),
                   INPUT(Point, points),
                   PARAMETER(T, query.data(), DIM * sizeof(T))));
    p.fetch(&nearest);
    if (!p.execute()) std::exit(EXIT_FAILURE);
  };
  dappa_run(iteration, [] {}, &stages, &warm_stages, warmup_iterations,
            iterations);

  if (check_correctness) {
    RED_T expected = INT32_MAX;
    if (load_ref) {
      bench_load_bin((std::string(ref_path) + "/ref_res.bin").c_str(),
                     &expected, sizeof(RED_T));
    } else {
      for (uint64_t i = 0; i < N; i++) {
        RED_T dist = 0;
        for (uint32_t d = 0; d < DIM; d++) {
          T diff = points[i].x[d] - query[d];
          dist += diff * diff;
        }
        if (dist < expected) expected = dist;
      }
    }
    if (nearest != expected) {
      std::cout << "Mismatch: got " << nearest << ", expected " << expected
                << std::endl;
      return EXIT_FAILURE;
    }
    std::cout << "the result is correct" << std::endl;
  }
  return 0;
}
