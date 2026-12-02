#include <dappa_bench.h>

#include <cstdlib>
#include <iostream>
#include <vector>

#include "Param.h"

DAPPA_SHARED(kTypes, typedef struct { T x[DIM]; } Point;
             typedef struct {
               int64_t sum[K * DIM];
               int64_t count[K];
             } Stats;)

static int divRoundClosest(int n, int d) {
  return ((n < 0) ^ (d < 0)) ? ((n - d / 2) / d) : ((n + d / 2) / d);
}

int main() {
  BenchStages stages, warm_stages;
  bench_stages_init(&stages);
  bench_stages_init(&warm_stages);
  bench_stage_begin(&stages, BENCH_STAGE_INIT);
  dappa_init(dpu_number);
  bench_stage_end(&stages);

  bench_stage_begin(&stages, BENCH_STAGE_ALLOC);
  std::vector<Point> points(N);
  std::vector<T> centroids_init(K * DIM);
  bench_stage_end(&stages);
  bench_stage_begin(&stages, BENCH_STAGE_LOAD);
  if (load_ref) {
    bench_load_bin((std::string(ref_path) + "/AoS/rows.bin").c_str(),
                   points.data(), N * sizeof(Point));
    bench_load_bin((std::string(ref_path) + "/ref_c_init.bin").c_str(),
                   centroids_init.data(), K * DIM * sizeof(T));
  } else {
#pragma omp parallel for
    for (uint64_t i = 0; i < N; i++) {
      for (uint32_t d = 0; d < DIM; d++) points[i].x[d] = (T)((i + d) % 1000);
    }
    for (uint32_t j = 0; j < K; j++) {
      for (uint32_t d = 0; d < DIM; d++) centroids_init[j * DIM + d] = points[j].x[d];
    }
  }
  bench_stage_end(&stages);

  const std::string header = "typedef int32_t T;\n" + dappa_define("DIM", DIM) +
                             dappa_define("K", K) + kTypes + "\n";
  std::vector<T> centroids;
  Stats stats;

  auto iteration = [&]() {
    stats = Stats{};
    DaPPA::Pipeline p(N);
    p.addHeader(header);
    p.stage(REDUCE(([](Stats* s, Point* p, T* c) {
                     uint32_t best = 0;
                     T best_dist = 0;
                     for (uint32_t j = 0; j < K; j++) {
                       T dist = 0;
                       for (uint32_t d = 0; d < DIM; d++) {
                         T diff = p->x[d] - c[j * DIM + d];
                         dist += diff * diff;
                       }
                       if (j == 0 || dist < best_dist) {
                         best = j;
                         best_dist = dist;
                       }
                     }
                     s->count[best]++;
                     for (uint32_t d = 0; d < DIM; d++)
                       s->sum[best * DIM + d] += p->x[d];
                   }),
                   REDUCE_OUT(Stats, &stats, ([](Stats* out, const Stats* in) {
                                for (uint32_t i = 0; i < K * DIM; i++)
                                  out->sum[i] += in->sum[i];
                                for (uint32_t j = 0; j < K; j++)
                                  out->count[j] += in->count[j];
                              })),
                   INPUT(Point, points),
                   PARAMETER(T, centroids.data(), K * DIM * sizeof(T))));
    p.fetch(&stats);
    if (!p.execute()) std::exit(EXIT_FAILURE);

    for (uint32_t j = 0; j < K; j++) {
      if (stats.count[j] <= 0) continue;
      for (uint32_t d = 0; d < DIM; d++) {
        centroids[j * DIM + d] = (T)divRoundClosest(
            (int)stats.sum[j * DIM + d], (int)stats.count[j]);
      }
    }
  };
  dappa_run(iteration, [&] { centroids = centroids_init; }, &stages,
            &warm_stages, warmup_iterations, iterations);

  if (check_correctness && load_ref) {
    std::vector<T> expected(K * DIM);
    bench_load_bin((std::string(ref_path) + "/ref_c_final.bin").c_str(),
                   expected.data(), K * DIM * sizeof(T));
    for (uint32_t i = 0; i < K * DIM; i++) {
      if (expected[i] != centroids[i]) {
        std::cerr << "Mismatch at centroid[" << i / DIM << "][" << i % DIM
                  << "]: got " << centroids[i] << ", expected " << expected[i]
                  << std::endl;
        return EXIT_FAILURE;
      }
    }
    std::cout << "the result is correct" << std::endl;
  }
  return 0;
}
