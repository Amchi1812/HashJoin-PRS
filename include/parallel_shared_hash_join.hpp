#pragma once

// Varijanta A: paralelni hash join sa jednom dijeljenom hash tabelom.
//
// Build: sve niti zajedno grade jednu tabelu (flat chaining), upis u lanac je
// atomarna operacija exchange. Probe: redovi probe tabele se dijele nitima petljom
// omp for schedule(dynamic, 4096).
//
// efficient_write = false: osnovni (naivni) upis rezultata, kao u prvoj verziji:
//   svaka nit radi push_back u svoj lokalni vektor bez rezervacije, a na kraju se
//   vektori sekvencijalno spajaju u konacni niz. Ostavljeno radi poredjenja.
// efficient_write = true: isti nacin upisa kao u konacnoj Varijanti C, da bi se
//   poredilo samo trazenje parova:
//   - iz uzorka probe redova procijeni se prosjecan broj parova po redu;
//   - vise od 3 para po redu: dva prolaza po komadima od 4096 redova. Prvi prolaz
//     broji parove svakog komada, prefiksna suma daje poziciju komada u konacnom
//     nizu, niz se alocira jednom (bez nula), a drugi prolaz upisuje direktno;
//   - inace: jedan prolaz u lokalne vektore sa rezervacijom, pa paralelno
//     kopiranje svakog vektora na njegovo mjesto u konacnom nizu.

#include "types.hpp"
#include "seq_hash_join.hpp"
#include <vector>
#include <atomic>
#include <cstdint>
#include <chrono>
#include <algorithm>
#include <omp.h>

class ParallelSharedHashJoin {
private:
    static inline size_t hash_key(int64_t key, size_t mask) {
        uint64_t x = static_cast<uint64_t>(key);
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return static_cast<size_t>(x) & mask;
    }

    static size_t next_power_of_two(size_t n) {
        size_t power = 1;
        while (power < n) {
            power <<= 1;
        }
        return power;
    }

public:
    static JoinResults join(
        const std::vector<Tuple>& R,
        const std::vector<Tuple>& S,
        int num_threads,
        JoinMetrics* metrics = nullptr,
        bool efficient_write = false
    ) {
        auto t_start = std::chrono::high_resolution_clock::now();
        JoinResults results;

        if (R.empty() || S.empty()) {
            if (metrics) *metrics = JoinMetrics{};
            return results;
        }

        const bool r_is_smaller = R.size() <= S.size();
        const std::vector<Tuple>& build_rel = r_is_smaller ? R : S;
        const std::vector<Tuple>& probe_rel = r_is_smaller ? S : R;

        size_t num_buckets = next_power_of_two(build_rel.size());
        size_t mask = num_buckets - 1;

        std::vector<std::atomic<int32_t>> head(num_buckets);
        #pragma omp parallel for num_threads(num_threads) schedule(static)
        for (size_t b = 0; b < num_buckets; ++b) {
            head[b].store(-1, std::memory_order_relaxed);
        }

        std::vector<int32_t> next(build_rel.size(), -1);

        auto t_build_start = std::chrono::high_resolution_clock::now();

        #pragma omp parallel for num_threads(num_threads) schedule(static)
        for (size_t i = 0; i < build_rel.size(); ++i) {
            size_t bucket = hash_key(build_rel[i].key, mask);
            next[i] = head[bucket].exchange(static_cast<int32_t>(i), std::memory_order_relaxed);
        }

        auto t_build_end = std::chrono::high_resolution_clock::now();

        auto make_result = [&](const Tuple& b, const Tuple& p) {
            return r_is_smaller
                ? JoinResult{.r_id = b.id, .r_payload = b.payload, .s_id = p.id, .s_payload = p.payload}
                : JoinResult{.r_id = p.id, .r_payload = p.payload, .s_id = b.id, .s_payload = b.payload};
        };

        if (!efficient_write) {
            // ---------- Osnovni (naivni) upis ----------
            std::vector<JoinResults> thread_results(num_threads);

            #pragma omp parallel num_threads(num_threads)
            {
                int tid = omp_get_thread_num();
                auto& local_vec = thread_results[tid];

                #pragma omp for schedule(dynamic, 4096)
                for (size_t i = 0; i < probe_rel.size(); ++i) {
                    const Tuple& p = probe_rel[i];
                    size_t bucket = hash_key(p.key, mask);
                    int32_t curr = head[bucket].load(std::memory_order_relaxed);

                    while (curr != -1) {
                        const Tuple& b = build_rel[curr];
                        if (b.key == p.key) {
                            local_vec.push_back(make_result(b, p));
                        }
                        curr = next[curr];
                    }
                }
            }

            size_t total_found = 0;
            for (const auto& vec : thread_results) {
                total_found += vec.size();
            }
            results.reserve(total_found);

            for (auto& vec : thread_results) {
                results.insert(results.end(), vec.begin(), vec.end());
            }
        } else {
            // ---------- Efikasan upis ----------
            const size_t n = probe_rel.size();
            auto count_row = [&](const Tuple& p) {
                size_t c = 0;
                for (int32_t curr = head[hash_key(p.key, mask)].load(std::memory_order_relaxed);
                     curr != -1; curr = next[curr])
                    c += (build_rel[curr].key == p.key);
                return c;
            };
            // Uzorak od najvise ~1024 probe reda: prosjecan broj parova po redu.
            const size_t step = std::max<size_t>(1, n / 1024);
            size_t sampled = 0, matches = 0;
            for (size_t i = 0; i < n; i += step) { matches += count_row(probe_rel[i]); ++sampled; }
            const double pairs_per_row = static_cast<double>(matches) / static_cast<double>(sampled);

            if (pairs_per_row > 3.0) {
                // Dva prolaza po komadima od CH redova.
                constexpr size_t CH = 4096;
                const size_t nc = (n + CH - 1) / CH;
                std::vector<size_t> off(nc + 1, 0);

                #pragma omp parallel for num_threads(num_threads) schedule(dynamic, 1)
                for (size_t c = 0; c < nc; ++c) {
                    const size_t lo = c * CH, hi = std::min(n, lo + CH);
                    size_t cnt = 0;
                    for (size_t i = lo; i < hi; ++i) cnt += count_row(probe_rel[i]);
                    off[c + 1] = cnt;
                }
                for (size_t c = 0; c < nc; ++c) off[c + 1] += off[c];

                results.resize(off[nc]);  // jedna alokacija tacne velicine, bez nula
                JoinResult* out = results.data();

                #pragma omp parallel for num_threads(num_threads) schedule(dynamic, 1)
                for (size_t c = 0; c < nc; ++c) {
                    const size_t lo = c * CH, hi = std::min(n, lo + CH);
                    JoinResult* dst = out + off[c];
                    for (size_t i = lo; i < hi; ++i) {
                        const Tuple& p = probe_rel[i];
                        for (int32_t curr = head[hash_key(p.key, mask)].load(std::memory_order_relaxed);
                             curr != -1; curr = next[curr]) {
                            const Tuple& b = build_rel[curr];
                            if (b.key == p.key) *dst++ = make_result(b, p);
                        }
                    }
                }
            } else {
                // Jedan prolaz: lokalni vektori sa rezervacijom, pa paralelno kopiranje.
                std::vector<JoinResults> thread_results(num_threads);
                const size_t expected = static_cast<size_t>(pairs_per_row * static_cast<double>(n)) + n / 8;

                #pragma omp parallel num_threads(num_threads)
                {
                    auto& local_vec = thread_results[omp_get_thread_num()];
                    local_vec.reserve(expected / static_cast<size_t>(num_threads) + 4096);

                    #pragma omp for schedule(dynamic, 4096)
                    for (size_t i = 0; i < n; ++i) {
                        const Tuple& p = probe_rel[i];
                        for (int32_t curr = head[hash_key(p.key, mask)].load(std::memory_order_relaxed);
                             curr != -1; curr = next[curr]) {
                            const Tuple& b = build_rel[curr];
                            if (b.key == p.key) local_vec.push_back(make_result(b, p));
                        }
                    }
                }

                std::vector<size_t> off(num_threads + 1, 0);
                for (int t = 0; t < num_threads; ++t) off[t + 1] = off[t] + thread_results[t].size();
                results.resize(off[num_threads]);  // bez nula

                #pragma omp parallel for num_threads(num_threads) schedule(static, 1)
                for (int t = 0; t < num_threads; ++t) {
                    std::copy(thread_results[t].begin(), thread_results[t].end(),
                              results.begin() + static_cast<std::ptrdiff_t>(off[t]));
                }
            }
        }

        auto t_end = std::chrono::high_resolution_clock::now();

        if (metrics) {
            metrics->build_time_ms = std::chrono::duration<double, std::milli>(t_build_end - t_build_start).count();
            metrics->probe_time_ms = std::chrono::duration<double, std::milli>(t_end - t_build_end).count();
            metrics->total_time_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
            metrics->result_count = results.size();
        }

        return results;
    }
};