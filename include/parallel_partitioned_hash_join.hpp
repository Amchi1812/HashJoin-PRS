#pragma once

// Varijanta B: Partitioned Radix Hash Join sa omp for.
//
// Obje tabele se radix particionisu na 2^radix_bits particija (histogram ->
// prefiksna suma -> raspodjela). Particije se dijele nitima petljom
// omp for schedule(dynamic, 1); svaka particija ima svoju malu hash tabelu.
//
// efficient_write = false: osnovni (naivni) upis rezultata, kao u prvoj verziji:
//   svaka particija radi push_back u svoj vektor bez rezervacije, a na kraju se
//   vektori sekvencijalno spajaju u konacni niz. Ostavljeno radi poredjenja.
// efficient_write = true: isti nacin upisa kao u konacnoj Varijanti C, da bi se
//   poredilo samo trazenje parova:
//   - iz uzorka od najvise 256 probe redova particije procijeni se broj parova po
//     redu; particija sa vise od 3 para po redu je "teska";
//   - prvi prolaz: teske particije samo broje parove, lake upisuju u svoj vektor
//     (sa rezervacijom);
//   - prefiksna suma daje poziciju svake particije, konacni niz se alocira jednom
//     (bez nula), lake particije se paralelno kopiraju na svoje mjesto;
//   - drugi prolaz: teske particije ponovo grade tabelu i upisuju direktno na mjesto.
//   Raspodjela posla ostaje ista (jedna particija = jedna nit), pa vruca particija
//   i dalje zavisi od jedne niti.

#include "types.hpp"
#include "seq_hash_join.hpp"
#include <vector>
#include <cstdint>
#include <chrono>
#include <algorithm>
#include <omp.h>

struct PartitionedJoinMetrics {
    double partition_time_ms = 0.0;
    double build_time_ms = 0.0;
    double probe_time_ms = 0.0;
    double total_time_ms = 0.0;
    size_t result_count = 0;
};

class ParallelPartitionedHashJoin {
private:
    static inline uint64_t hash_val(int64_t key) {
        uint64_t x = static_cast<uint64_t>(key);
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return x;
    }

    static size_t next_power_of_two(size_t n) {
        size_t power = 1;
        while (power < n) {
            power <<= 1;
        }
        return power;
    }

    static void radix_partition(
        const std::vector<Tuple>& input,
        std::vector<Tuple>& output,
        std::vector<size_t>& part_offsets,
        int radix_bits,
        int num_threads
    ) {
        const size_t num_parts = size_t{1} << radix_bits;
        const size_t part_mask = num_parts - 1;
        const size_t n = input.size();

        output.resize(n);
        part_offsets.assign(num_parts + 1, 0);

        std::vector<std::vector<size_t>> local_hist(num_threads, std::vector<size_t>(num_parts, 0));

        #pragma omp parallel num_threads(num_threads)
        {
            int tid = omp_get_thread_num();
            auto& hist = local_hist[tid];

            #pragma omp for schedule(static)
            for (size_t i = 0; i < n; ++i) {
                size_t p = static_cast<size_t>(hash_val(input[i].key)) & part_mask;
                hist[p]++;
            }
        }

        std::vector<std::vector<size_t>> thread_offsets(num_threads, std::vector<size_t>(num_parts, 0));
        size_t running_offset = 0;
        for (size_t p = 0; p < num_parts; ++p) {
            part_offsets[p] = running_offset;
            for (int t = 0; t < num_threads; ++t) {
                thread_offsets[t][p] = running_offset;
                running_offset += local_hist[t][p];
            }
        }
        part_offsets[num_parts] = running_offset;

        #pragma omp parallel num_threads(num_threads)
        {
            int tid = omp_get_thread_num();
            auto& offsets = thread_offsets[tid];

            #pragma omp for schedule(static)
            for (size_t i = 0; i < n; ++i) {
                size_t p = static_cast<size_t>(hash_val(input[i].key)) & part_mask;
                output[offsets[p]++] = input[i];
            }
        }
    }

public:
    static JoinResults join(
        const std::vector<Tuple>& R,
        const std::vector<Tuple>& S,
        int num_threads,
        PartitionedJoinMetrics* metrics = nullptr,
        int radix_bits = 6,
        bool efficient_write = false
    ) {
        auto t_start = std::chrono::high_resolution_clock::now();
        JoinResults results;

        if (R.empty() || S.empty()) {
            if (metrics) *metrics = PartitionedJoinMetrics{};
            return results;
        }

        const bool r_is_smaller = R.size() <= S.size();
        const std::vector<Tuple>& build_rel = r_is_smaller ? R : S;
        const std::vector<Tuple>& probe_rel = r_is_smaller ? S : R;

        auto t_part_start = std::chrono::high_resolution_clock::now();

        std::vector<Tuple> build_parted;
        std::vector<size_t> build_offsets;
        radix_partition(build_rel, build_parted, build_offsets, radix_bits, num_threads);

        std::vector<Tuple> probe_parted;
        std::vector<size_t> probe_offsets;
        radix_partition(probe_rel, probe_parted, probe_offsets, radix_bits, num_threads);

        auto t_part_end = std::chrono::high_resolution_clock::now();

        const size_t num_parts = size_t{1} << radix_bits;
        std::vector<JoinResults> part_results(num_parts);
        std::vector<double> thread_build_ms(num_threads, 0.0);
        std::vector<double> thread_probe_ms(num_threads, 0.0);

        // Prolaz: 0 = osnovni upis, 1 = prvi prolaz efikasnog upisa (teske broje,
        // lake upisuju u vektor), 2 = drugi prolaz (teske upisuju direktno na mjesto).
        std::vector<char> heavy(num_parts, 0);
        std::vector<size_t> heavy_count(num_parts, 0);
        std::vector<size_t> part_off(num_parts, 0);

        auto make_result = [&](const Tuple& br, const Tuple& pr) {
            return r_is_smaller
                ? JoinResult{.r_id = br.id, .r_payload = br.payload, .s_id = pr.id, .s_payload = pr.payload}
                : JoinResult{.r_id = pr.id, .r_payload = pr.payload, .s_id = br.id, .s_payload = br.payload};
        };

        // Build + probe jedne particije u zadanom prolazu.
        auto process = [&](size_t p, int pass, double& build_ms, double& probe_ms) {
            const size_t b_start = build_offsets[p];
            const size_t b_size = build_offsets[p + 1] - b_start;
            const size_t p_start = probe_offsets[p];
            const size_t p_size = probe_offsets[p + 1] - p_start;
            if (b_size == 0 || p_size == 0) return;

            auto tb1 = std::chrono::high_resolution_clock::now();

            const size_t num_buckets = next_power_of_two(b_size);
            const size_t bucket_mask = num_buckets - 1;
            std::vector<int32_t> head(num_buckets, -1);
            std::vector<int32_t> next(b_size, -1);

            for (size_t i = 0; i < b_size; ++i) {
                uint64_t h = hash_val(build_parted[b_start + i].key) >> radix_bits;
                size_t bucket = static_cast<size_t>(h) & bucket_mask;
                next[i] = head[bucket];
                head[bucket] = static_cast<int32_t>(i);
            }

            auto tb2 = std::chrono::high_resolution_clock::now();
            build_ms += std::chrono::duration<double, std::milli>(tb2 - tb1).count();

            const Tuple* B = build_parted.data() + b_start;
            const Tuple* P = probe_parted.data() + p_start;
            auto bucket_of = [&](int64_t key) {
                return static_cast<size_t>(hash_val(key) >> radix_bits) & bucket_mask;
            };
            auto count_row = [&](size_t i) {
                size_t c = 0;
                for (int32_t curr = head[bucket_of(P[i].key)]; curr != -1; curr = next[curr])
                    c += (B[curr].key == P[i].key);
                return c;
            };

            bool count_only = false;
            auto& out_vec = part_results[p];
            JoinResult* dst = nullptr;
            if (pass == 1) {
                const size_t step = std::max<size_t>(1, p_size / 256);
                size_t sampled = 0, matches = 0;
                for (size_t i = 0; i < p_size; i += step) { matches += count_row(i); ++sampled; }
                const double pairs_per_row = static_cast<double>(matches) / static_cast<double>(sampled);
                heavy[p] = pairs_per_row > 3.0 ? 1 : 0;
                if (heavy[p]) count_only = true;
                else out_vec.reserve(p_size + p_size / 8);
            } else if (pass == 2) {
                dst = results.data() + part_off[p];
            }

            if (count_only) {
                size_t c = 0;
                for (size_t i = 0; i < p_size; ++i) c += count_row(i);
                heavy_count[p] = c;
            } else {
                for (size_t i = 0; i < p_size; ++i) {
                    const Tuple& pr = P[i];
                    for (int32_t curr = head[bucket_of(pr.key)]; curr != -1; curr = next[curr]) {
                        const Tuple& br = B[curr];
                        if (br.key == pr.key) {
                            if (dst) *dst++ = make_result(br, pr);
                            else out_vec.push_back(make_result(br, pr));
                        }
                    }
                }
            }

            auto tp2 = std::chrono::high_resolution_clock::now();
            probe_ms += std::chrono::duration<double, std::milli>(tp2 - tb2).count();
        };

        // Prolaz preko svih particija (ili samo teskih u drugom prolazu).
        auto run_pass = [&](int pass) {
            #pragma omp parallel num_threads(num_threads)
            {
                int tid = omp_get_thread_num();
                double local_build_time = 0.0;
                double local_probe_time = 0.0;

                #pragma omp for schedule(dynamic, 1)
                for (size_t p = 0; p < num_parts; ++p) {
                    if (pass == 2 && !heavy[p]) continue;
                    process(p, pass, local_build_time, local_probe_time);
                }

                thread_build_ms[tid] += local_build_time;
                thread_probe_ms[tid] += local_probe_time;
            }
        };

        if (!efficient_write) {
            run_pass(0);

            size_t total_found = 0;
            for (const auto& vec : part_results) {
                total_found += vec.size();
            }
            results.reserve(total_found);

            for (auto& vec : part_results) {
                results.insert(results.end(), vec.begin(), vec.end());
            }
        } else {
            run_pass(1);

            size_t running = 0;
            bool any_heavy = false;
            for (size_t p = 0; p < num_parts; ++p) {
                part_off[p] = running;
                running += heavy[p] ? heavy_count[p] : part_results[p].size();
                any_heavy = any_heavy || heavy[p];
            }
            results.resize(running);  // jedna alokacija tacne velicine, bez nula

            // Lake particije: vektor ide na svoje mjesto u konacnom nizu, paralelno.
            #pragma omp parallel for num_threads(num_threads) schedule(dynamic, 1)
            for (size_t p = 0; p < num_parts; ++p) {
                if (heavy[p] || part_results[p].empty()) continue;
                std::copy(part_results[p].begin(), part_results[p].end(),
                          results.begin() + static_cast<std::ptrdiff_t>(part_off[p]));
            }

            if (any_heavy) run_pass(2);
        }

        auto t_end = std::chrono::high_resolution_clock::now();

        if (metrics) {
            double max_build = 0.0;
            double max_probe = 0.0;
            for (int t = 0; t < num_threads; ++t) {
                if (thread_build_ms[t] > max_build) max_build = thread_build_ms[t];
                if (thread_probe_ms[t] > max_probe) max_probe = thread_probe_ms[t];
            }
            metrics->partition_time_ms = std::chrono::duration<double, std::milli>(t_part_end - t_part_start).count();
            metrics->build_time_ms = max_build;
            metrics->probe_time_ms = max_probe;
            metrics->total_time_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
            metrics->result_count = results.size();
        }

        return results;
    }
};