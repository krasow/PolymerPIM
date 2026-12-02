#include <dappa_bench.h>

#include <cstdlib>
#include <iostream>
#include <vector>

#include "Param.h"

// Rows match cpu-verification's records file: DIM values, then the row id.
DAPPA_SHARED(kTypes, typedef struct { T v[DIM + 1]; } Record;)

static vector_search_result_t cpu_best(const std::vector<T>& query) {
  vector_search_result_t result;
  vector_search_result_init(&result);
  for (uint64_t i = 0; i < N; ++i) {
    int32_t score = 0;
    for (uint32_t d = 0; d < DIM; ++d) {
      score += vector_search_dataset_value(seed, i, d, DIM) * query[d];
    }
    vector_search_result_insert(&result, score, (uint32_t)i);
  }
  return result;
}

int main() {
  if (!vector_search_key_range_is_valid(N, DIM)) {
    std::cerr << "Invalid Vector search configuration" << std::endl;
    return 2;
  }
  BenchStages stages, warm_stages;
  bench_stages_init(&stages);
  bench_stages_init(&warm_stages);
  bench_stage_begin(&stages, BENCH_STAGE_INIT);
  dappa_init(dpu_number);
  bench_stage_end(&stages);

  bench_stage_begin(&stages, BENCH_STAGE_ALLOC);
  std::vector<Record> records(N);
  bench_stage_end(&stages);
  bench_stage_begin(&stages, BENCH_STAGE_LOAD);
  if (load_ref) {
    bench_load_bin((std::string(ref_path) + "/AoS/records.bin").c_str(),
                   records.data(), N * sizeof(Record));
  } else {
#pragma omp parallel for
    for (uint64_t i = 0; i < N; i++) {
      for (uint32_t d = 0; d < DIM; d++) {
        records[i].v[d] = vector_search_dataset_value(seed, i, d, DIM);
      }
      records[i].v[DIM] = (T)i;
    }
  }
  bench_stage_end(&stages);

  const std::string header = "typedef int32_t T;\n" +
                             dappa_bench_source("vector_search_common.h") +
                             dappa_define("DIM", DIM) + kTypes + "\n";
  std::vector<T> query(DIM);
  uint64_t query_id = 0;
  vector_search_result_t best;

  auto iteration = [&]() {
    for (uint32_t d = 0; d < DIM; d++) {
      query[d] = vector_search_query_value(seed, query_id, d);
    }
    ++query_id;
    vector_search_result_init(&best);
    DaPPA::Pipeline p(N);
    p.addHeader(header);
    p.stage(REDUCE(([](vector_search_result_t* best, Record* r, T* q) {
                     int32_t score = 0;
                     for (uint32_t d = 0; d < DIM; d++) score += r->v[d] * q[d];
                     vector_search_result_insert(best, score, (uint32_t)r->v[DIM]);
                   }),
                   REDUCE_OUT(vector_search_result_t, &best,
                              ([](vector_search_result_t* out,
                                  const vector_search_result_t* in) {
                                vector_search_result_merge(out, in);
                              })),
                   INPUT(Record, records),
                   PARAMETER(T, query.data(), DIM * sizeof(T))));
    p.fetch(&best);
    if (!p.execute()) std::exit(EXIT_FAILURE);
  };
  dappa_run(iteration, [] {}, &stages, &warm_stages, warmup_iterations,
            iterations);

  if (check_correctness && iterations) {
    vector_search_result_t expected = cpu_best(query);
    if (best.score != expected.score || best.index != expected.index) {
      std::cout << "Mismatch: got (" << best.score << ", " << best.index
                << "), expected (" << expected.score << ", " << expected.index
                << ")" << std::endl;
      return EXIT_FAILURE;
    }
    std::cout << "the result is correct" << std::endl;
  }
  return 0;
}
