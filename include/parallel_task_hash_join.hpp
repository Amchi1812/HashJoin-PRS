#pragma once

// Varijanta C: Partitioned Radix Hash Join sa OpenMP taskovima
//
// Isto radix particionisanje kao u Varijanti B, ali se faza build/probe ne dijeli
// petljom (omp for), nego taskovima (omp task):
//   - svaka particija je jedan task,
//   - "vruca" particija dijeli svoj probe na vise manjih taskova koje slobodne
//     niti preuzimaju. Da li je particija vruca ne odlucuje broj njenih redova,
//     nego procijenjeni posao: redovi + parovi koje ce proizvesti (procjena iz
//     uzorka od najvise 256 probe redova). Kod Zipf podataka particija moze imati
//     malo redova, a ipak proizvesti vecinu svih parova.
//
// Opcija use_simd ukljucuje vektorizovanu varijantu:
//   - lokalna tabela particije je "bucket-contiguous" (CSR): kljucevi istog
//     pretinca leze jedan do drugog u nizu int64_t, pa se kljuc iz S poredi sa
//     svim kljucevima pretinca u petlji sa #pragma omp simd,
//   - hash vrijednosti se racunaju jednom, u petlji sa #pragma omp parallel for simd,
//     i nose se kroz particionisanje kao poseban niz (simd_precompute_hash = true,
//     podrazumijevano). Sa simd_precompute_hash = false hash se ne cuva, nego se
//     racuna ponovo tamo gdje zatreba, kao u skalarnoj verziji. Mjerenja na Macu
//     (eksperiment 5): sa 1 niti cuvanje hasha je brze (137 naspram 156 ms), a sa
//     8 niti su obje verzije jednake (43 naspram 42 ms), pa ostaje ukljuceno.
//
// Opcija count_only ne materijalizuje parove, nego samo broji (COUNT(*)).
//
// Opcija two_pass upisuje rezultate u dva prolaza: prvi prolaz samo broji parove
// po tasku, zatim se konacni niz alocira jednom (tacne velicine, bez nula), a drugi
// prolaz upisuje svaki par direktno na svoje mjesto. Nema lokalnih vektora, njihovog
// rasta ni merge faze.
//
// Opcija auto_two_pass bira nacin upisa za svaku particiju posebno, na osnovu
// uzorka: particija koja daje vise od two_pass_min_pairs parova po probe redu
// ("teska") upisuje se u dva prolaza, a ostale u jednom prolazu, u lokalni vektor
// koji se na kraju kopira u konacni niz. Kod uniformnih podataka (oko jedan par po
// redu) tako nema drugog prolaza, a kod skewed podataka teske particije nemaju
// rast vektora ni kopiranje.

#include "types.hpp"
#include <vector>
#include <cstdint>
#include <chrono>
#include <algorithm>
#include <omp.h>

struct TaskJoinMetrics {
    double partition_time_ms = 0.0;  // particionisanje (ukljucujuci SIMD hash)
    double join_time_ms = 0.0;       // build + probe svih particija (zidni sat)
    double merge_time_ms = 0.0;      // alokacija konacnog niza + kopiranje lokalnih rezultata
    double total_time_ms = 0.0;
    size_t result_count = 0;
    size_t num_tasks = 0;            // ukupan broj probe taskova
    size_t split_partitions = 0;     // koliko particija je podijeljeno na vise taskova
    size_t two_pass_partitions = 0;  // koliko particija je upisano u dva prolaza
};

struct TaskJoinOptions {
    int radix_bits = 6;
    bool use_simd = false;
    bool simd_precompute_hash = true;   // SIMD: hash unaprijed u posebnom nizu (false = racuna se ponovo)
    bool count_only = false;
    bool split_hot_partitions = true;
    bool two_pass = false;            // sve particije upisuju u dva prolaza
    bool auto_two_pass = false;       // nacin upisa se bira po particiji, iz uzorka
    double two_pass_min_pairs = 3.0;  // auto: dva prolaza ako je prosjek parova po redu veci od ovoga
};

class ParallelTaskHashJoin {
private:
    // Lokalni bafer jednog taska. alignas(64): svaki bafer pocinje na svojoj
    // kes liniji, pa niti koje istovremeno rade push_back ne dijele kes liniju
    // (nema false sharinga na zaglavljima vektora).
    struct alignas(64) LocalResults {
        JoinResults v;
        size_t count = 0;
        size_t off = 0;               // two_pass: pozicija ovog taska u konacnom nizu
        JoinResult* dst = nullptr;    // two_pass: kursor za direktan upis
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

    // SIMD: hash za sve torke odjednom. Iteracije su nezavisne, pa ih kompajler
    // moze izvrsiti po nekoliko u jednoj vektorskoj instrukciji.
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

    // Radix particionisanje (histogram -> prefiksna suma -> raspodjela), kao u
    // Varijanti B. Ako su hash vrijednosti vec izracunate (hashes != nullptr),
    // koriste se one i prenose se u out_hashes, pa se hash ne racuna ponovo.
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

    static JoinResults join(
        const std::vector<Tuple>& R,
        const std::vector<Tuple>& S,
        int num_threads,
        TaskJoinMetrics* metrics = nullptr,
        TaskJoinOptions opt = {}
    ) {
        using clock = std::chrono::high_resolution_clock;
        const auto t_start = clock::now();
        JoinResults results;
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

        // ---------------- Faza 1: particionisanje ----------------
        std::vector<Tuple> build_parted, probe_parted;
        std::vector<size_t> b_offs, p_offs;
        std::vector<uint64_t> b_hash, p_hash;  // hash po particionisanim redovima (samo uz precompute)
        const bool pre_hash = opt.use_simd && opt.simd_precompute_hash;
        {
            std::vector<uint64_t> b_in, p_in;
            if (pre_hash) {
                compute_hashes(build_rel, b_in, num_threads);
                compute_hashes(probe_rel, p_in, num_threads);
            }
            radix_partition(build_rel, pre_hash ? b_in.data() : nullptr, build_parted,
                            pre_hash ? &b_hash : nullptr, b_offs, rb, num_threads);
            radix_partition(probe_rel, pre_hash ? p_in.data() : nullptr, probe_parted,
                            pre_hash ? &p_hash : nullptr, p_offs, rb, num_threads);
        }
        const auto t_part_end = clock::now();

        // ---------------- Plan taskova ----------------
        // Jedinica posla: jedan probe red + jedan proizveden par. Kod ravnomjernih
        // podataka red u prosjeku daje jedan par, pa je prosjecan posao 2 po redu.
        // work_chunk je posao jednog taska; particija sa vise od 2 takva komada
        // posla dijeli se na vise probe taskova (najvise 4 po niti).
        const uint64_t work_chunk = std::max<uint64_t>(4096, 2 * probe_rel.size() / (static_cast<uint64_t>(num_threads) * 8));
        const size_t max_split = static_cast<size_t>(num_threads) * 4;
        std::vector<std::vector<LocalResults>> part_slots(num_parts);
        std::vector<size_t> split_flag(num_parts, 0);

        // Prolaz: 0 = jedan prolaz (lokalni vektori), 1 = prvi prolaz, 2 = drugi prolaz.
        // U prvom prolazu "teske" particije (heavy[p] = 1) samo broje parove, a lake
        // odmah upisuju u lokalni vektor. U drugom prolazu rade samo teske particije
        // i upisuju direktno na svoje mjesto u konacnom nizu.
        const bool counting = opt.count_only;
        const bool staged = !counting && (opt.two_pass || opt.auto_two_pass);
        int pass = staged ? 1 : 0;
        std::vector<size_t> split_n(num_parts, 1);
        std::vector<char> heavy(num_parts, opt.two_pass ? 1 : 0);

        auto make_result = [&](const Tuple& br, const Tuple& pr) {
            return r_is_smaller
                ? JoinResult{.r_id = br.id, .r_payload = br.payload, .s_id = pr.id, .s_payload = pr.payload}
                : JoinResult{.r_id = pr.id, .r_payload = pr.payload, .s_id = br.id, .s_payload = br.payload};
        };
        // Napomena o probe petljama ispod: nacin rada (brojanje ili upis), brojac i
        // kursor za upis drze se u lokalnim varijablama, a u LocalResults se upisuju
        // tek na kraju komada. Kad bi se out.count i out.dst mijenjali u memoriji za
        // svaki par, svaki par bi cekao da se prethodni upis u memoriju zavrsi
        // (lanac zavisnosti kroz memoriju), a uslov bi se ponovo citao iz memorije.

        // Probe jedne particije: procijeni posao iz uzorka, pa ga izvrsi u jednom
        // ili u vise taskova. count_row(i) vraca broj parova za probe red i,
        // probe_range(lo, hi, out) pravi parove za redove [lo, hi).
        auto run_probe = [&](size_t p, size_t psz, auto&& count_row, auto&& probe_range) {
            size_t n = 1;
            if (pass == 2) {
                // Drugi prolaz: ista podjela kao u prvom, pa svaki task zna svoj pomak.
                n = split_n[p];
                auto& sl = part_slots[p];
                for (auto& s : sl) s.dst = results.data() + s.off;
            } else {
                const bool split = opt.split_hot_partitions && num_threads > 1 && psz > 1;
                if ((split || opt.auto_two_pass) && psz > 0) {
                    // Uzorak od najvise 256 probe redova: prosjecan broj parova po redu.
                    const size_t step = std::max<size_t>(1, psz / 256);
                    uint64_t sampled = 0, matches = 0;
                    for (size_t i = 0; i < psz; i += step) { matches += count_row(i); ++sampled; }
                    const double pairs_per_row = static_cast<double>(matches) / static_cast<double>(sampled);
                    if (opt.auto_two_pass) heavy[p] = pairs_per_row > opt.two_pass_min_pairs ? 1 : 0;
                    const double work = (1.0 + pairs_per_row) * static_cast<double>(psz);
                    if (split && work > 2.0 * static_cast<double>(work_chunk)) {
                        n = std::min<size_t>({max_split, psz, static_cast<size_t>(work / static_cast<double>(work_chunk)) + 1});
                    }
                }
            }
            auto& my_slots = part_slots[p];
            if (pass != 2) { my_slots.resize(n); split_n[p] = n; }
            if (n == 1) {
                probe_range(0, psz, my_slots[0]);
                return;
            }
            split_flag[p] = 1;
            // Redovi vruce particije su izmijesani, pa jednaki komadi redova nose
            // priblizno jednak posao.
            const size_t rows = (psz + n - 1) / n;
            for (size_t c = 0; c < n; ++c) {
                const size_t lo = c * rows, hi = std::min(psz, lo + rows);
                // Pokazivac, ne my_slots[...]: varijabla uhvacena u lambdi bi u tasku
                // postala firstprivate kopija cijelog vektora.
                LocalResults* out = &my_slots[c];
                auto* pr = &probe_range;
                #pragma omp task firstprivate(lo, hi, out, pr)
                (*pr)(lo, hi, *out);
            }
            #pragma omp taskwait  // lokalna tabela mora zivjeti dok svi probe taskovi ne zavrse
        };

        // Obrada jedne particije: build lokalne tabele, pa probe (jedan ili vise taskova).
        auto do_partition = [&](size_t p) {
            const Tuple* B = build_parted.data() + b_offs[p];
            const Tuple* P = probe_parted.data() + p_offs[p];
            const size_t bsz = b_offs[p + 1] - b_offs[p];
            const size_t psz = p_offs[p + 1] - p_offs[p];
            const size_t nb = next_power_of_two(bsz);
            const size_t bmask = nb - 1;

            if (!opt.use_simd) {
                // Skalarno: flat chaining (head + next), kao u Varijanti B.
                std::vector<int32_t> head(nb, -1), next(bsz, -1);
                for (size_t i = 0; i < bsz; ++i) {
                    const size_t b = (hash_val(B[i].key) >> rb) & bmask;
                    next[i] = head[b];
                    head[b] = static_cast<int32_t>(i);
                }
                auto probe_range = [&](size_t lo, size_t hi, LocalResults& out) {
                    const bool count_mode = counting || (pass == 1 && heavy[p]);
                    size_t found = 0;
                    JoinResult* d = out.dst;   // drugi prolaz: kursor u konacnom nizu
                    for (size_t i = lo; i < hi; ++i) {
                        const Tuple& pr = P[i];
                        for (int32_t c = head[(hash_val(pr.key) >> rb) & bmask]; c != -1; c = next[c]) {
                            if (B[c].key == pr.key) {
                                if (count_mode) ++found;
                                else if (d) *d++ = make_result(B[c], pr);
                                else out.v.push_back(make_result(B[c], pr));
                            }
                        }
                    }
                    out.count += found;
                    out.dst = d;
                };
                auto count_row = [&](size_t i) -> uint64_t {
                    uint64_t c = 0;
                    for (int32_t j = head[(hash_val(P[i].key) >> rb) & bmask]; j != -1; j = next[j])
                        c += (B[j].key == P[i].key);
                    return c;
                };
                run_probe(p, psz, count_row, probe_range);
            } else {
                // SIMD: bucket-contiguous (CSR) tabela.
                // start[b]..start[b+1] je raspon pretinca b u nizovima keys i idx.
                // Hash: iz unaprijed izracunatog niza (precompute) ili izracunat ovdje.
                const uint64_t* BH = pre_hash ? b_hash.data() + b_offs[p] : nullptr;
                const uint64_t* PH = pre_hash ? p_hash.data() + p_offs[p] : nullptr;
                auto bh = [&](size_t i) { return BH ? BH[i] : hash_val(B[i].key); };
                auto ph = [&](size_t i) { return PH ? PH[i] : hash_val(P[i].key); };
                std::vector<uint32_t> start(nb + 1, 0), cursor;
                std::vector<int64_t> keys(bsz);
                std::vector<uint32_t> idx(bsz);
                for (size_t i = 0; i < bsz; ++i) start[((bh(i) >> rb) & bmask) + 1]++;
                for (size_t b = 0; b < nb; ++b) start[b + 1] += start[b];
                cursor.assign(start.begin(), start.end() - 1);
                for (size_t i = 0; i < bsz; ++i) {
                    const uint32_t pos = cursor[(bh(i) >> rb) & bmask]++;
                    keys[pos] = B[i].key;
                    idx[pos] = static_cast<uint32_t>(i);
                }
                auto probe_range = [&](size_t lo, size_t hi, LocalResults& out) {
                    const int64_t* kk = keys.data();
                    const bool count_mode = counting || (pass == 1 && heavy[p]);
                    size_t found = 0;
                    JoinResult* d = out.dst;   // drugi prolaz: kursor u konacnom nizu
                    for (size_t i = lo; i < hi; ++i) {
                        const int64_t k = P[i].key;
                        const size_t b = (ph(i) >> rb) & bmask;
                        const uint32_t j0 = start[b], j1 = start[b + 1];
                        // Vektorizovano poredjenje: kljuc iz S protiv svih kljuceva pretinca.
                        size_t hits = 0;
                        #pragma omp simd reduction(+ : hits)
                        for (uint32_t j = j0; j < j1; ++j) {
                            hits += (kk[j] == k);
                        }
                        if (hits == 0) continue;
                        if (count_mode) {
                            found += hits;
                        } else {
                            for (uint32_t j = j0; j < j1; ++j) {
                                if (kk[j] == k) {
                                    if (d) *d++ = make_result(B[idx[j]], P[i]);
                                    else out.v.push_back(make_result(B[idx[j]], P[i]));
                                }
                            }
                        }
                    }
                    out.count += found;
                    out.dst = d;
                };
                auto count_row = [&](size_t i) -> uint64_t {
                    const size_t b = (ph(i) >> rb) & bmask;
                    uint64_t c = 0;
                    for (uint32_t j = start[b]; j < start[b + 1]; ++j) c += (keys[j] == P[i].key);
                    return c;
                };
                run_probe(p, psz, count_row, probe_range);
            }
        };

        // ---------------- Faza 2: taskovi po particijama ----------------
        // Jedna nit (single) pravi taskove, sve niti tima ih izvrsavaju.
        // Najvece particije idu prve, da se najduzi posao ne zapocne posljednji.
        std::vector<size_t> order;
        for (size_t p = 0; p < num_parts; ++p)
            if (b_offs[p + 1] > b_offs[p] && p_offs[p + 1] > p_offs[p]) order.push_back(p);
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return (p_offs[a + 1] - p_offs[a]) > (p_offs[b + 1] - p_offs[b]);
        });

        auto run_all = [&](const std::vector<size_t>& parts) {
            #pragma omp parallel num_threads(num_threads)
            {
                #pragma omp single
                {
                    for (size_t p : parts) {
                        #pragma omp task firstprivate(p)
                        do_partition(p);
                    }
                }
            }
        };

        // 1. prolaz (ili jedini prolaz): sve particije.
        run_all(order);

        double staged_ms = 0.0;   // alokacija + kopiranje lakih particija (racuna se u merge)
        if (staged) {
            // Pomaci u konacnom nizu: teski task pise count parova, laki kopira v.size().
            std::vector<size_t> heavy_order;
            for (size_t p : order) if (heavy[p]) heavy_order.push_back(p);
            size_t running = 0;
            for (size_t p = 0; p < num_parts; ++p)
                for (auto& s : part_slots[p]) { s.off = running; running += heavy[p] ? s.count : s.v.size(); }
            m.two_pass_partitions = heavy_order.size();

            const auto ta = clock::now();
            results.resize(running);  // jedna alokacija tacne velicine, bez nula (NoInitAllocator)
            // Lake particije: lokalni vektor ide na svoje mjesto u konacnom nizu, paralelno.
            std::vector<LocalResults*> light;
            for (size_t p = 0; p < num_parts; ++p)
                if (!heavy[p]) for (auto& s : part_slots[p]) if (!s.v.empty()) light.push_back(&s);
            #pragma omp parallel for num_threads(num_threads) schedule(dynamic, 1)
            for (size_t i = 0; i < light.size(); ++i) {
                std::copy(light[i]->v.begin(), light[i]->v.end(),
                          results.begin() + static_cast<std::ptrdiff_t>(light[i]->off));
            }
            staged_ms = ms_between(ta, clock::now());

            // 2. prolaz: samo teske particije, isti taskovi, upis direktno na mjesto.
            if (!heavy_order.empty()) {
                pass = 2;
                run_all(heavy_order);
            }
        }
        const auto t_join_end = clock::now();

        // ---------------- Merge ----------------
        std::vector<LocalResults*> slots;
        for (auto& ps : part_slots) for (auto& sl : ps) slots.push_back(&sl);
        for (size_t f : split_flag) m.split_partitions += f;
        m.num_tasks = slots.size();

        size_t total = 0;
        if (staged) {
            total = results.size();
        } else if (opt.count_only) {
            for (const auto* s : slots) total += s->count;
        } else {
            std::vector<size_t> offs(slots.size() + 1, 0);
            for (size_t i = 0; i < slots.size(); ++i) offs[i + 1] = offs[i] + slots[i]->v.size();
            total = offs.back();
            results.resize(total);
            // Paralelno kopiranje: svaki slot ide na svoje unaprijed izracunato mjesto.
            #pragma omp parallel for num_threads(num_threads) schedule(dynamic, 1)
            for (size_t i = 0; i < slots.size(); ++i) {
                std::copy(slots[i]->v.begin(), slots[i]->v.end(), results.begin() + static_cast<std::ptrdiff_t>(offs[i]));
            }
        }
        const auto t_end = clock::now();

        m.partition_time_ms = ms_between(t_start, t_part_end);
        m.join_time_ms = ms_between(t_part_end, t_join_end) - staged_ms;
        m.merge_time_ms = ms_between(t_join_end, t_end) + staged_ms;
        m.total_time_ms = ms_between(t_start, t_end);
        m.result_count = total;
        if (metrics) *metrics = m;
        return results;
    }
};