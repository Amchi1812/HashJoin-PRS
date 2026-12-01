#pragma once

#include "types.hpp"
#include <vector>
#include <cstdint>
#include <chrono>
#include <algorithm>
#include <omp.h>

struct TaskJoinMetrics {
    double partition_time_ms = 0.0;
    double join_time_ms = 0.0;
    double merge_time_ms = 0.0;
    double total_time_ms = 0.0;
    size_t result_count = 0;
    size_t num_tasks = 0;
    size_t split_partitions = 0;
};

struct TaskJoinOptions {
    int radix_bits = 6;
    bool use_simd = false;               // VEKTORIZACIJA: ukljucuje SIMD rezim (u B ne postoji)
    bool count_only = false;
    bool split_hot_partitions = true;    // TASKOVI: ukljucuje dijeljenje vrucih particija (u B ne postoji)
};

class ParallelTaskHashJoin {
private:
    // TASKOVI: u B je part_results obican vektor vektora, pa zaglavlja vektora
    // susjednih particija dijele kes liniju (false sharing pri push_back).
    // Ovdje je bafer svakog taska poravnat na 64 B, tj. na svoju kes liniju.
    struct alignas(64) LocalResults {
        std::vector<JoinResult> v;
        size_t count = 0;
    };

    static size_t next_power_of_two(size_t n) {
        size_t power = 1;
        while (power < n) power <<= 1;
        return power;
    }

    static double ms_between(std::chrono::high_resolution_clock::time_point a,
                             std::chrono::high_resolution_clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }

public:
    static inline uint64_t hash_val(int64_t key) {
        uint64_t x = static_cast<uint64_t>(key);
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return x;
    }

    // VEKTORIZACIJA (novo, u B ne postoji): hash svih redova se racuna jednom,
    // u petlji sa "parallel for simd". Iteracije su nezavisne, pa kompajler
    // racuna vise hash vrijednosti jednom vektorskom instrukcijom.
    // U B se hash za isti red racuna vise puta: u histogramu, pri raspodjeli
    // i ponovo u build/probe fazi.
    static void compute_hashes(const std::vector<Tuple>& in, std::vector<uint64_t>& out, int num_threads) {
        const size_t n = in.size();
        out.resize(n);
        const Tuple* src = in.data();
        uint64_t* dst = out.data();
        #pragma omp parallel for simd num_threads(num_threads) schedule(static)
        for (size_t i = 0; i < n; ++i) {
            dst[i] = hash_val(src[i].key);
        }
    }

    // Radix particionisanje je isto kao u B (histogram, prefiksna suma, raspodjela).
    // VEKTORIZACIJA: dodani su parametri hashes i out_hashes. Ako je hash vec
    // izracunat u compute_hashes, koristi se on umjesto ponovnog racunanja,
    // i prenosi se uz red u particionisani niz, da ga build/probe ne racunaju opet.
    static void radix_partition(
        const std::vector<Tuple>& input,
        const uint64_t* hashes,
        std::vector<Tuple>& output,
        std::vector<uint64_t>* out_hashes,
        std::vector<size_t>& part_offsets,
        int radix_bits,
        int num_threads
    ) {
        const size_t num_parts = size_t{1} << radix_bits;
        const size_t part_mask = num_parts - 1;
        const size_t n = input.size();

        output.resize(n);
        if (out_hashes) out_hashes->resize(n);
        part_offsets.assign(num_parts + 1, 0);

        std::vector<std::vector<size_t>> local_hist(num_threads, std::vector<size_t>(num_parts, 0));

        #pragma omp parallel num_threads(num_threads)
        {
            auto& hist = local_hist[omp_get_thread_num()];
            #pragma omp for schedule(static)
            for (size_t i = 0; i < n; ++i) {
                const uint64_t h = hashes ? hashes[i] : hash_val(input[i].key);
                hist[h & part_mask]++;
            }
        }

        std::vector<std::vector<size_t>> thread_offsets(num_threads, std::vector<size_t>(num_parts, 0));
        size_t running = 0;
        for (size_t p = 0; p < num_parts; ++p) {
            part_offsets[p] = running;
            for (int t = 0; t < num_threads; ++t) {
                thread_offsets[t][p] = running;
                running += local_hist[t][p];
            }
        }
        part_offsets[num_parts] = running;

        #pragma omp parallel num_threads(num_threads)
        {
            auto& offs = thread_offsets[omp_get_thread_num()];
            #pragma omp for schedule(static)
            for (size_t i = 0; i < n; ++i) {
                const uint64_t h = hashes ? hashes[i] : hash_val(input[i].key);
                const size_t pos = offs[h & part_mask]++;
                output[pos] = input[i];
                if (out_hashes) (*out_hashes)[pos] = h;
            }
        }
    }

    static std::vector<JoinResult> join(
        const std::vector<Tuple>& R,
        const std::vector<Tuple>& S,
        int num_threads,
        TaskJoinMetrics* metrics = nullptr,
        TaskJoinOptions opt = {}
    ) {
        using clock = std::chrono::high_resolution_clock;
        const auto t_start = clock::now();
        std::vector<JoinResult> results;
        TaskJoinMetrics m;

        if (R.empty() || S.empty()) {
            if (metrics) *metrics = m;
            return results;
        }

        const bool r_is_smaller = R.size() <= S.size();
        const std::vector<Tuple>& build_rel = r_is_smaller ? R : S;
        const std::vector<Tuple>& probe_rel = r_is_smaller ? S : R;
        const int rb = opt.radix_bits;
        const size_t num_parts = size_t{1} << rb;

        std::vector<Tuple> build_parted, probe_parted;
        std::vector<size_t> b_offs, p_offs;
        std::vector<uint64_t> b_hash, p_hash;
        {
            // VEKTORIZACIJA: u SIMD rezimu hash se prvo izracuna za sve redove
            // (compute_hashes), pa ga particionisanje samo koristi.
            std::vector<uint64_t> b_in, p_in;
            if (opt.use_simd) {
                compute_hashes(build_rel, b_in, num_threads);
                compute_hashes(probe_rel, p_in, num_threads);
            }
            radix_partition(build_rel, opt.use_simd ? b_in.data() : nullptr, build_parted,
                            opt.use_simd ? &b_hash : nullptr, b_offs, rb, num_threads);
            radix_partition(probe_rel, opt.use_simd ? p_in.data() : nullptr, probe_parted,
                            opt.use_simd ? &p_hash : nullptr, p_offs, rb, num_threads);
        }
        const auto t_part_end = clock::now();

        // TASKOVI: plan podjele posla (u B ne postoji, tamo je particija uvijek
        // jedan komad posla za jednu nit).
        // Jedinica posla je jedan probe red + jedan proizveden par. work_chunk je
        // posao jednog taska; particija sa vise od 2 takva komada dijeli se na vise
        // probe taskova, najvise 4 po niti. Rezultati se cuvaju po particiji i po
        // tasku (part_slots), umjesto jednog vektora po particiji kao u B.
        const uint64_t work_chunk = std::max<uint64_t>(4096, 2 * probe_rel.size() / (static_cast<uint64_t>(num_threads) * 8));
        const size_t max_split = static_cast<size_t>(num_threads) * 4;
        std::vector<std::vector<LocalResults>> part_slots(num_parts);
        std::vector<size_t> split_flag(num_parts, 0);

        auto emit = [&](const Tuple& br, const Tuple& pr, LocalResults& out) {
            if (r_is_smaller) {
                out.v.push_back(JoinResult{.r_id = br.id, .r_payload = br.payload, .s_id = pr.id, .s_payload = pr.payload});
            } else {
                out.v.push_back(JoinResult{.r_id = pr.id, .r_payload = pr.payload, .s_id = br.id, .s_payload = br.payload});
            }
        };

        // TASKOVI: probe jedne particije (u B ne postoji; tamo jedna nit radi
        // probe cijele particije, ma koliko velika bila).
        // 1) Na uzorku od najvise 256 probe redova procijeni se posao particije:
        //    redovi + parovi koje ce proizvesti. Na Zipf podacima particija moze
        //    imati malo redova, a proizvesti vecinu svih parova.
        // 2) Ako je posao velik (vruca particija), probe se dijeli na n taskova
        //    (#pragma omp task), pa ga istovremeno obradjuje vise niti.
        // 3) #pragma omp taskwait ceka sve probe taskove, jer lokalna hash tabela
        //    particije mora postojati dok oni rade.
        auto run_probe = [&](size_t p, size_t psz, auto&& count_row, auto&& probe_range) {
            size_t n = 1;
            if (opt.split_hot_partitions && num_threads > 1 && psz > 1) {
                const size_t step = std::max<size_t>(1, psz / 256);
                uint64_t sampled = 0, matches = 0;
                for (size_t i = 0; i < psz; i += step) { matches += count_row(i); ++sampled; }
                const double per_row = 1.0 + static_cast<double>(matches) / static_cast<double>(sampled);
                const double work = per_row * static_cast<double>(psz);
                if (work > 2.0 * static_cast<double>(work_chunk)) {
                    n = std::min<size_t>({max_split, psz, static_cast<size_t>(work / static_cast<double>(work_chunk)) + 1});
                }
            }
            auto& my_slots = part_slots[p];
            my_slots.resize(n);
            if (n == 1) {
                probe_range(0, psz, my_slots[0]);
                return;
            }
            split_flag[p] = 1;
            const size_t rows = (psz + n - 1) / n;
            for (size_t c = 0; c < n; ++c) {
                const size_t lo = c * rows, hi = std::min(psz, lo + rows);
                LocalResults* out = &my_slots[c];
                auto* pr = &probe_range;
                #pragma omp task firstprivate(lo, hi, out, pr)
                (*pr)(lo, hi, *out);
            }
            #pragma omp taskwait
        };

        // TASKOVI: posao jednog taska particije. U B je ovo tijelo petlje
        // "#pragma omp for schedule(dynamic, 1)"; ovdje je izdvojeno u funkciju
        // koju poziva task, a probe ide kroz run_probe umjesto direktno.
        auto do_partition = [&](size_t p) {
            const Tuple* B = build_parted.data() + b_offs[p];
            const Tuple* P = probe_parted.data() + p_offs[p];
            const size_t bsz = b_offs[p + 1] - b_offs[p];
            const size_t psz = p_offs[p + 1] - p_offs[p];
            const size_t nb = next_power_of_two(bsz);
            const size_t bmask = nb - 1;

            if (!opt.use_simd) {
                // Skalarni rezim: build i probe su isti kao u B (flat chaining,
                // head + next, pretinac iz gornjih bitova hasha).
                std::vector<int32_t> head(nb, -1), next(bsz, -1);
                for (size_t i = 0; i < bsz; ++i) {
                    const size_t b = (hash_val(B[i].key) >> rb) & bmask;
                    next[i] = head[b];
                    head[b] = static_cast<int32_t>(i);
                }
                auto probe_range = [&](size_t lo, size_t hi, LocalResults& out) {
                    for (size_t i = lo; i < hi; ++i) {
                        const Tuple& pr = P[i];
                        for (int32_t c = head[(hash_val(pr.key) >> rb) & bmask]; c != -1; c = next[c]) {
                            if (B[c].key == pr.key) {
                                if (opt.count_only) out.count++;
                                else emit(B[c], pr, out);
                            }
                        }
                    }
                };
                // TASKOVI: broj parova za jedan red, za procjenu posla u run_probe.
                auto count_row = [&](size_t i) -> uint64_t {
                    uint64_t c = 0;
                    for (int32_t j = head[(hash_val(P[i].key) >> rb) & bmask]; j != -1; j = next[j])
                        c += (B[j].key == P[i].key);
                    return c;
                };
                run_probe(p, psz, count_row, probe_range);
            } else {
                // VEKTORIZACIJA: drugacija lokalna tabela (u B ne postoji).
                // U B je pretinac lanac (head + next), koji se obilazi element po
                // element (curr = next[curr]); takva petlja se ne moze vektorizovati,
                // jer se sljedeci element zna tek kada se procita prethodni.
                // Ovdje je tabela "bucket-contiguous" (CSR): kljucevi istog pretinca
                // leze jedan do drugog u nizu keys, a start[b]..start[b+1] je raspon
                // pretinca b. idx cuva poziciju reda u particiji. Hash se ne racuna
                // ponovo, nego se cita iz BH i PH (izracunat u compute_hashes).
                const uint64_t* BH = b_hash.data() + b_offs[p];
                const uint64_t* PH = p_hash.data() + p_offs[p];
                std::vector<uint32_t> start(nb + 1, 0), cursor;
                std::vector<int64_t> keys(bsz);
                std::vector<uint32_t> idx(bsz);
                for (size_t i = 0; i < bsz; ++i) start[((BH[i] >> rb) & bmask) + 1]++;
                for (size_t b = 0; b < nb; ++b) start[b + 1] += start[b];
                cursor.assign(start.begin(), start.end() - 1);
                for (size_t i = 0; i < bsz; ++i) {
                    const uint32_t pos = cursor[(BH[i] >> rb) & bmask]++;
                    keys[pos] = B[i].key;
                    idx[pos] = static_cast<uint32_t>(i);
                }
                auto probe_range = [&](size_t lo, size_t hi, LocalResults& out) {
                    const int64_t* kk = keys.data();
                    for (size_t i = lo; i < hi; ++i) {
                        const int64_t k = P[i].key;
                        const size_t b = (PH[i] >> rb) & bmask;
                        const uint32_t j0 = start[b], j1 = start[b + 1];
                        // VEKTORIZACIJA: poredjenje kljuca a (iz S) sa svim kljucevima
                        // b (iz R) u pretincu odjednom. Kljucevi su jedan do drugog,
                        // pa kompajler poredi vise njih jednom vektorskom instrukcijom
                        // i sabira poklapanja (reduction). U B se isto radi jedan po
                        // jedan kroz lanac.
                        size_t hits = 0;
                        #pragma omp simd reduction(+ : hits)
                        for (uint32_t j = j0; j < j1; ++j) {
                            hits += (kk[j] == k);
                        }
                        // Bez poklapanja red se odmah preskace; parovi se prave samo
                        // kada ih ima.
                        if (hits == 0) continue;
                        if (opt.count_only) {
                            out.count += hits;
                        } else {
                            for (uint32_t j = j0; j < j1; ++j) {
                                if (kk[j] == k) emit(B[idx[j]], P[i], out);
                            }
                        }
                    }
                };
                // TASKOVI: broj parova za jedan red, za procjenu posla u run_probe.
                auto count_row = [&](size_t i) -> uint64_t {
                    const size_t b = (PH[i] >> rb) & bmask;
                    uint64_t c = 0;
                    for (uint32_t j = start[b]; j < start[b + 1]; ++j) c += (keys[j] == P[i].key);
                    return c;
                };
                run_probe(p, psz, count_row, probe_range);
            }
        };

        // TASKOVI: ovo zamjenjuje "#pragma omp for schedule(dynamic, 1)" iz B.
        // U B petlja dijeli particije nitima, i svaku particiju radi jedna nit.
        // Ovdje jedna nit (single) pravi po jedan task za svaku particiju, a sve
        // niti tima ih izvrsavaju. Particije su poredane od najvece, da se
        // najduzi posao ne zapocne posljednji. Task particije moze napraviti nove
        // probe taskove (run_probe), sto sa omp for nije moguce.
        std::vector<size_t> order;
        for (size_t p = 0; p < num_parts; ++p)
            if (b_offs[p + 1] > b_offs[p] && p_offs[p + 1] > p_offs[p]) order.push_back(p);
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return (p_offs[a + 1] - p_offs[a]) > (p_offs[b + 1] - p_offs[b]);
        });

        #pragma omp parallel num_threads(num_threads)
        {
            #pragma omp single
            {
                for (size_t p : order) {
                    #pragma omp task firstprivate(p)
                    do_partition(p);
                }
            }
        }
        const auto t_join_end = clock::now();

        // TASKOVI: spajanje rezultata svih taskova. U B se lokalni vektori
        // kopiraju sekvencijalno (reserve + insert); ovdje se prvo izracuna
        // pozicija svakog bafera u konacnom nizu, pa se kopira paralelno.
        std::vector<LocalResults*> slots;
        for (auto& ps : part_slots) for (auto& sl : ps) slots.push_back(&sl);
        for (size_t f : split_flag) m.split_partitions += f;
        m.num_tasks = slots.size();

        size_t total = 0;
        if (opt.count_only) {
            for (const auto* s : slots) total += s->count;
        } else {
            std::vector<size_t> offs(slots.size() + 1, 0);
            for (size_t i = 0; i < slots.size(); ++i) offs[i + 1] = offs[i] + slots[i]->v.size();
            total = offs.back();
            results.resize(total);
            #pragma omp parallel for num_threads(num_threads) schedule(dynamic, 1)
            for (size_t i = 0; i < slots.size(); ++i) {
                std::copy(slots[i]->v.begin(), slots[i]->v.end(), results.begin() + static_cast<std::ptrdiff_t>(offs[i]));
            }
        }
        const auto t_end = clock::now();

        m.partition_time_ms = ms_between(t_start, t_part_end);
        m.join_time_ms = ms_between(t_part_end, t_join_end);
        m.merge_time_ms = ms_between(t_join_end, t_end);
        m.total_time_ms = ms_between(t_start, t_end);
        m.result_count = total;
        if (metrics) *metrics = m;
        return results;
    }
};