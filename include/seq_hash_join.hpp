#pragma once

#include "types.hpp"
#include <vector>
#include <cstdint>
#include <chrono>
#include <algorithm>

struct JoinMetrics {
    double build_time_ms = 0.0;
    double probe_time_ms = 0.0;
    double total_time_ms = 0.0;
    size_t result_count = 0;
};

class SeqHashJoin {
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
    // efficient_write = false: rezultati se dodaju push_back-om bez rezervacije
    //   (osnovna verzija, koristi se u eksperimentima 1 i 2 i kao referenca u testovima).
    // efficient_write = true: isti nacin upisa kao u konacnoj Varijanti C, da bi
    //   sekvencijalni baseline bio posten:
    //   - iz uzorka od najvise 256 probe redova procijeni se broj parova po redu;
    //   - ako je veci od 3: prvi prolaz broji parove, slijedi jedna alokacija tacne
    //     velicine (bez nula), drugi prolaz upisuje direktno na mjesto;
    //   - inace: jedan prolaz, uz rezervaciju za priblizno jedan par po probe redu.
    static JoinResults join(
        const std::vector<Tuple>& R,
        const std::vector<Tuple>& S,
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

        std::vector<int32_t> head(num_buckets, -1);
        std::vector<int32_t> next(build_rel.size(), -1);

        auto t_build_start = std::chrono::high_resolution_clock::now();

        for (size_t i = 0; i < build_rel.size(); ++i) {
            size_t bucket = hash_key(build_rel[i].key, mask);
            next[i] = head[bucket];
            head[bucket] = static_cast<int32_t>(i);
        }

        auto t_build_end = std::chrono::high_resolution_clock::now();

        auto make_result = [&](const Tuple& b, const Tuple& p) {
            return r_is_smaller
                ? JoinResult{.r_id = b.id, .r_payload = b.payload, .s_id = p.id, .s_payload = p.payload}
                : JoinResult{.r_id = p.id, .r_payload = p.payload, .s_id = b.id, .s_payload = b.payload};
        };

        if (!efficient_write) {
            for (const auto& p : probe_rel) {
                for (int32_t curr = head[hash_key(p.key, mask)]; curr != -1; curr = next[curr]) {
                    const Tuple& b = build_rel[curr];
                    if (b.key == p.key) results.push_back(make_result(b, p));
                }
            }
        } else {
            auto count_row = [&](const Tuple& p) {
                size_t c = 0;
                for (int32_t curr = head[hash_key(p.key, mask)]; curr != -1; curr = next[curr])
                    c += (build_rel[curr].key == p.key);
                return c;
            };
            // Uzorak: prosjecan broj parova po probe redu.
            const size_t step = std::max<size_t>(1, probe_rel.size() / 256);
            size_t sampled = 0, matches = 0;
            for (size_t i = 0; i < probe_rel.size(); i += step) { matches += count_row(probe_rel[i]); ++sampled; }
            const double pairs_per_row = static_cast<double>(matches) / static_cast<double>(sampled);

            if (pairs_per_row > 3.0) {
                // Dva prolaza: prebroji, alociraj jednom, upisi direktno.
                size_t total = 0;
                for (const auto& p : probe_rel) total += count_row(p);
                results.resize(total);  // bez nula (NoInitAllocator)
                JoinResult* dst = results.data();
                for (const auto& p : probe_rel) {
                    for (int32_t curr = head[hash_key(p.key, mask)]; curr != -1; curr = next[curr]) {
                        const Tuple& b = build_rel[curr];
                        if (b.key == p.key) *dst++ = make_result(b, p);
                    }
                }
            } else {
                // Jedan prolaz, sa rezervacijom (nema ponovljenog rasta vektora).
                results.reserve(probe_rel.size() + probe_rel.size() / 8);
                for (const auto& p : probe_rel) {
                    for (int32_t curr = head[hash_key(p.key, mask)]; curr != -1; curr = next[curr]) {
                        const Tuple& b = build_rel[curr];
                        if (b.key == p.key) results.push_back(make_result(b, p));
                    }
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