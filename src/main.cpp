#include <iostream>
#include <iomanip>
#include <chrono>
#include <string>
#include <vector>
#include <algorithm>
#include <cstdlib>
#include "data_generator.hpp"
#include "nested_loop_join.hpp"
#include "seq_hash_join.hpp"
#include "seq_hash_join_open_addr.hpp"
#include "parallel_shared_hash_join.hpp"
#include "parallel_partitioned_hash_join.hpp"
#include "parallel_task_hash_join.hpp"
#include "verification.hpp"

void run_verification() {
    std::cout << "=== VERIFIKACIJA TACNOSTI SVIH VARIJANTI ===\n";
    if (!Verification::run_all_seq_tests()) {
        std::cerr << "GRESKA u sekvencijalnim testovima!\n";
        return;
    }

    auto R = DataGenerator::generate_uniform(10000, 1, 5000, 42);
    auto S = DataGenerator::generate_uniform(40000, 1, 5000, 99);

    auto seq_res = SeqHashJoin::join(R, S);
    std::sort(seq_res.begin(), seq_res.end());

    auto open_res = SeqHashJoinOpenAddr::join(R, S);
    std::sort(open_res.begin(), open_res.end());
    std::cout << "[TEST] Open Addressing (10k x 40k): "
              << (seq_res == open_res ? "PROSAO" : "GRESKA") << "\n";

    for (int threads : {1, 2, 4, 8}) {
        auto shared_res = ParallelSharedHashJoin::join(R, S, threads);
        std::sort(shared_res.begin(), shared_res.end());

        auto part_res = ParallelPartitionedHashJoin::join(R, S, threads, nullptr, 6);
        std::sort(part_res.begin(), part_res.end());

        // A i B sa efikasnim upisom (isti nacin upisa kao konacna Varijanta C).
        auto shared_eff = ParallelSharedHashJoin::join(R, S, threads, nullptr, true);
        std::sort(shared_eff.begin(), shared_eff.end());
        auto part_eff = ParallelPartitionedHashJoin::join(R, S, threads, nullptr, 6, true);
        std::sort(part_eff.begin(), part_eff.end());

        TaskJoinOptions o_task;
        auto task_res = ParallelTaskHashJoin::join(R, S, threads, nullptr, o_task);
        std::sort(task_res.begin(), task_res.end());

        TaskJoinOptions o_simd;
        o_simd.use_simd = true;
        auto simd_res = ParallelTaskHashJoin::join(R, S, threads, nullptr, o_simd);
        std::sort(simd_res.begin(), simd_res.end());

        TaskJoinOptions o_2p;
        o_2p.two_pass = true;
        auto tp_res = ParallelTaskHashJoin::join(R, S, threads, nullptr, o_2p);
        std::sort(tp_res.begin(), tp_res.end());

        TaskJoinOptions o_auto;
        o_auto.auto_two_pass = true;
        o_auto.use_simd = true;
        auto auto_res = ParallelTaskHashJoin::join(R, S, threads, nullptr, o_auto);
        std::sort(auto_res.begin(), auto_res.end());

        TaskJoinOptions o_rec = o_simd;
        o_rec.simd_precompute_hash = false;   // SIMD bez cuvanja hasha (racuna se ponovo)
        auto pre_res = ParallelTaskHashJoin::join(R, S, threads, nullptr, o_rec);
        std::sort(pre_res.begin(), pre_res.end());

        std::cout << "[TEST] Paralelne verzije (" << threads << " niti): "
                  << "Shared=" << (seq_res == shared_res && seq_res == shared_eff ? "PROSAO" : "GRESKA")
                  << " | Partitioned=" << (seq_res == part_res && seq_res == part_eff ? "PROSAO" : "GRESKA")
                  << " | Taskovi=" << (seq_res == task_res ? "PROSAO" : "GRESKA")
                  << " | Taskovi+SIMD=" << (seq_res == simd_res && seq_res == pre_res ? "PROSAO" : "GRESKA")
                  << " | Dva prolaza=" << (seq_res == tp_res ? "PROSAO" : "GRESKA")
                  << " | Automatski=" << (seq_res == auto_res ? "PROSAO" : "GRESKA") << "\n";
    }

    // Varijanta C na skewed skupu: ovdje se vruce particije zaista dijele na vise taskova.
    auto Rz = DataGenerator::generate_zipfian(5000, 1000, 1.2, 10);
    auto Sz = DataGenerator::generate_zipfian(20000, 1000, 1.2, 11);
    auto zipf_ref = SeqHashJoin::join(Rz, Sz);
    std::sort(zipf_ref.begin(), zipf_ref.end());

    // Sekvencijalni join sa efikasnim upisom (baseline) mora dati iste parove.
    auto seq_eff_u = SeqHashJoin::join(R, S, nullptr, true);
    std::sort(seq_eff_u.begin(), seq_eff_u.end());
    auto seq_eff_z = SeqHashJoin::join(Rz, Sz, nullptr, true);
    std::sort(seq_eff_z.begin(), seq_eff_z.end());
    std::cout << "[TEST] Sekvencijalni join, efikasan upis (uniform i Zipf): "
              << (seq_eff_u == seq_res && seq_eff_z == zipf_ref ? "PROSAO" : "GRESKA") << "\n";

    // A i B sa efikasnim upisom na Zipf skupu (ovdje se koriste dva prolaza).
    bool ab_ok = true;
    for (int threads : {1, 2, 8}) {
        auto a_eff = ParallelSharedHashJoin::join(Rz, Sz, threads, nullptr, true);
        std::sort(a_eff.begin(), a_eff.end());
        auto b_eff = ParallelPartitionedHashJoin::join(Rz, Sz, threads, nullptr, 6, true);
        std::sort(b_eff.begin(), b_eff.end());
        ab_ok = ab_ok && a_eff == zipf_ref && b_eff == zipf_ref;
    }
    std::cout << "[TEST] A i B sa efikasnim upisom na Zipf skupu (1, 2, 8 niti): "
              << (ab_ok ? "PROSAO" : "GRESKA") << "\n";
    for (int threads : {2, 8}) {
        for (bool simd : {false, true}) {
            TaskJoinOptions o;
            o.use_simd = simd;
            TaskJoinOptions o2 = o;
            o2.two_pass = true;
            auto res2 = ParallelTaskHashJoin::join(Rz, Sz, threads, nullptr, o2);
            std::sort(res2.begin(), res2.end());
            TaskJoinOptions o3 = o;
            o3.auto_two_pass = true;
            auto res3 = ParallelTaskHashJoin::join(Rz, Sz, threads, nullptr, o3);
            std::sort(res3.begin(), res3.end());
            TaskJoinMetrics m;
            auto res = ParallelTaskHashJoin::join(Rz, Sz, threads, &m, o);
            std::sort(res.begin(), res.end());
            o.count_only = true;
            TaskJoinMetrics mc;
            ParallelTaskHashJoin::join(Rz, Sz, threads, &mc, o);
            std::cout << "[TEST] Taskovi" << (simd ? "+SIMD" : "") << " na Zipf skupu (" << threads << " niti, "
                      << m.split_partitions << " podijeljenih particija): "
                      << (res == zipf_ref && res2 == zipf_ref && res3 == zipf_ref && mc.result_count == zipf_ref.size() ? "PROSAO" : "GRESKA") << "\n";
        }
    }
    std::cout << "============================================\n\n";
}

// ---------------------------------------------------------------------------
// Mjerenje: svaka vrijednost u eksperimentima je MEDIJANA od REPS mjerenja.
// median_run(f) pozove f() REPS puta (f vraca metriku sa poljem total_time_ms)
// i vrati metriku mjerenja sa srednjim ukupnim vremenom, pa i razlozeni brojevi
// (Part, Join, Merge...) pripadaju istom, medijalnom mjerenju.
// ---------------------------------------------------------------------------
constexpr int REPS = 5;

template <class F>
auto median_run(F&& f) {
    using M = decltype(f());
    std::vector<M> runs;
    runs.reserve(REPS);
    for (int i = 0; i < REPS; ++i) runs.push_back(f());
    std::sort(runs.begin(), runs.end(),
              [](const M& a, const M& b) { return a.total_time_ms < b.total_time_ms; });
    return runs[REPS / 2];
}

void load_data(std::vector<Tuple>& R, std::vector<Tuple>& S, size_t r_size, size_t s_size,
               int64_t max_key, bool is_skewed, double skew_theta) {
    if (is_skewed) {
        R = DataGenerator::generate_zipfian(r_size, max_key, skew_theta, 42);
        S = DataGenerator::generate_zipfian(s_size, max_key, skew_theta, 99);
    } else {
        R = DataGenerator::generate_uniform(r_size, 1, max_key, 42);
        S = DataGenerator::generate_uniform(s_size, 1, max_key, 99);
    }
}

// Eksperiment 1: nested loop join naspram sekvencijalnog hash joina (osnovni upis).
void run_exp1_nested_vs_hash(size_t r_size, size_t s_size) {
    auto R = DataGenerator::generate_uniform(r_size, 1, static_cast<int64_t>(r_size), 42);
    auto S = DataGenerator::generate_uniform(s_size, 1, static_cast<int64_t>(r_size), 99);

    const JoinMetrics nl = median_run([&] {
        JoinMetrics m;
        const auto t1 = std::chrono::high_resolution_clock::now();
        m.result_count = NestedLoopJoin::join(R, S).size();
        m.total_time_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t1).count();
        return m;
    });
    const JoinMetrics hj = median_run([&] { JoinMetrics m; SeqHashJoin::join(R, S, &m); return m; });

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Skup (" << r_size << " x " << s_size << ") | Parova: " << hj.result_count << "\n";
    std::cout << "  Nested Loop Join : " << nl.total_time_ms << " ms\n";
    std::cout << "  Seq Hash Join    : " << hj.total_time_ms << " ms "
              << "(Build: " << hj.build_time_ms << " ms, Probe: " << hj.probe_time_ms << " ms)\n";
    std::cout << "  Ubrzanje         : " << nl.total_time_ms / hj.total_time_ms << "x\n\n";
}

// Eksperiment 2: flat chaining naspram open addressing (obje sa osnovnim upisom).
void run_exp2_chaining_vs_open(
    const std::string& label, size_t r_size, size_t s_size, int64_t max_key,
    bool is_skewed = false, double skew_theta = 0.0
) {
    std::vector<Tuple> R, S;
    load_data(R, S, r_size, s_size, max_key, is_skewed, skew_theta);

    const JoinMetrics ch = median_run([&] { JoinMetrics m; SeqHashJoin::join(R, S, &m); return m; });
    const JoinMetrics oa = median_run([&] { JoinMetrics m; SeqHashJoinOpenAddr::join(R, S, &m); return m; });

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Scenario: " << label << " | Parova: " << ch.result_count << "\n";
    std::cout << "  Flat Chaining   -> Ukupno: " << ch.total_time_ms << " ms "
              << "(Build: " << ch.build_time_ms << " ms, Probe: " << ch.probe_time_ms << " ms)\n";
    std::cout << "  Open Addressing -> Ukupno: " << oa.total_time_ms << " ms "
              << "(Build: " << oa.build_time_ms << " ms, Probe: " << oa.probe_time_ms << " ms)\n\n";
}

// Sekvencijalni baseline za ubrzanja u eksperimentima 3 i 4: hash join sa istim
// (efikasnim) nacinom upisa kao konacna Varijanta C, da ubrzanje bude posteno.
JoinMetrics seq_baseline(const std::vector<Tuple>& R, const std::vector<Tuple>& S) {
    return median_run([&] { JoinMetrics m; SeqHashJoin::join(R, S, &m, true); return m; });
}

// Eksperiment 3: skaliranje Varijante A (dijeljena tabela) i Varijante B (radix particije).
// Obje varijante koriste efikasan upis rezultata (isti kao sekvencijalni baseline i
// konacna Varijanta C), pa razlika potice samo od trazenja parova i raspodjele posla.
void run_exp3_parallel_scaling(
    const std::string& label, size_t r_size, size_t s_size, int64_t max_key,
    bool is_skewed = false, double skew_theta = 0.0, int radix_bits = 6
) {
    std::vector<Tuple> R, S;
    load_data(R, S, r_size, s_size, max_key, is_skewed, skew_theta);
    const JoinMetrics seq = seq_baseline(R, S);

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Scenario: " << label << " | Parova: " << seq.result_count << "\n";
    std::cout << "  Seq Baseline (efikasan upis) -> Ukupno: " << seq.total_time_ms << " ms\n\n";

    for (int threads : {1, 2, 4, 8}) {
        const JoinMetrics a = median_run([&] { JoinMetrics m; ParallelSharedHashJoin::join(R, S, threads, &m, true); return m; });
        const PartitionedJoinMetrics b = median_run([&] {
            PartitionedJoinMetrics m; ParallelPartitionedHashJoin::join(R, S, threads, &m, radix_bits, true); return m;
        });
        const double sp_a = seq.total_time_ms / a.total_time_ms;
        const double sp_b = seq.total_time_ms / b.total_time_ms;

        std::cout << "  Niti: " << threads << "\n";
        std::cout << "    [A] Shared Table      -> Ukupno: " << a.total_time_ms << " ms"
                  << " | Speedup: " << sp_a << "x | Efikasnost: " << sp_a / threads * 100.0 << "%\n";
        std::cout << "    [B] Partitioned Radix -> Ukupno: " << b.total_time_ms << " ms"
                  << " (Part: " << b.partition_time_ms << " ms, Build: " << b.build_time_ms
                  << " ms, Probe: " << b.probe_time_ms << " ms)"
                  << " | Speedup: " << sp_b << "x | Efikasnost: " << sp_b / threads * 100.0 << "%\n";
    }
    std::cout << "\n";
}

// Eksperiment 4: omp for (Varijanta B) naspram omp task (Varijanta C), obje skalarne i
// sa istim (efikasnim) upisom rezultata, pa se razlikuju samo po raspodjeli posla.
// Na skewed podacima Varijanta C dijeli vrucu particiju na vise probe taskova.
void run_exp4_for_vs_tasks(
    const std::string& label, size_t r_size, size_t s_size, int64_t max_key,
    bool is_skewed, double skew_theta
) {
    std::vector<Tuple> R, S;
    load_data(R, S, r_size, s_size, max_key, is_skewed, skew_theta);
    const JoinMetrics seq = seq_baseline(R, S);

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Scenario: " << label << " | Parova: " << seq.result_count << "\n";
    std::cout << "  Seq Baseline (efikasan upis) -> Ukupno: " << seq.total_time_ms << " ms\n";

    for (int threads : {1, 2, 4, 8}) {
        const PartitionedJoinMetrics b = median_run([&] {
            PartitionedJoinMetrics m; ParallelPartitionedHashJoin::join(R, S, threads, &m, 6, true); return m;
        });
        TaskJoinOptions o_c;
        o_c.auto_two_pass = true;
        const TaskJoinMetrics c = median_run([&] {
            TaskJoinMetrics m; ParallelTaskHashJoin::join(R, S, threads, &m, o_c); return m;
        });
        TaskJoinOptions o_cnt;
        o_cnt.count_only = true;
        const TaskJoinMetrics cnt = median_run([&] {
            TaskJoinMetrics m; ParallelTaskHashJoin::join(R, S, threads, &m, o_cnt); return m;
        });

        std::cout << "  Niti: " << threads << "\n";
        std::cout << "    [B] omp for         -> Ukupno: " << b.total_time_ms << " ms"
                  << " | Speedup: " << seq.total_time_ms / b.total_time_ms << "x\n";
        std::cout << "    [C] omp task        -> Ukupno: " << c.total_time_ms << " ms"
                  << " (Part: " << c.partition_time_ms << " ms, Join: " << c.join_time_ms
                  << " ms, Upis: " << c.merge_time_ms << " ms; taskova: " << c.num_tasks
                  << ", podijeljenih particija: " << c.split_partitions << ")"
                  << " | Speedup: " << seq.total_time_ms / c.total_time_ms << "x\n";
        std::cout << "    [C] samo COUNT(*)   -> Ukupno: " << cnt.total_time_ms << " ms"
                  << " | Speedup: " << seq.total_time_ms / cnt.total_time_ms << "x\n";
    }
    std::cout << "\n";
}

// Eksperiment 5: skalarna Varijanta C naspram Varijante C sa #pragma omp simd.
// Sve tri verzije koriste automatski (efikasan) upis, pa se razlikuju samo po
// trazenju parova.
// SIMD (hash ponovo)              = hash se ne cuva, racuna se ponovo gdje zatreba.
// SIMD (hash unaprijed, konacna)  = hash jednom u posebnom nizu koji se particionise,
//                                   CSR + vektorsko poredjenje (koristi ga Ca).
void run_exp5_simd(
    const std::string& label, size_t r_size, size_t s_size, int64_t max_key,
    bool is_skewed, double skew_theta
) {
    std::vector<Tuple> R, S;
    load_data(R, S, r_size, s_size, max_key, is_skewed, skew_theta);

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Scenario: " << label << "\n";
    for (int threads : {1, 8}) {
        for (bool count_only : {false, true}) {
            TaskJoinOptions o_scalar, o_pre, o_simd;
            o_scalar.count_only = o_pre.count_only = o_simd.count_only = count_only;
            o_scalar.auto_two_pass = o_pre.auto_two_pass = o_simd.auto_two_pass = true;
            o_pre.use_simd = true;
            o_pre.simd_precompute_hash = false;
            o_simd.use_simd = true;
            o_simd.simd_precompute_hash = true;
            auto run = [&](const TaskJoinOptions& o) {
                return median_run([&] { TaskJoinMetrics m; ParallelTaskHashJoin::join(R, S, threads, &m, o); return m; });
            };
            const TaskJoinMetrics a = run(o_scalar), p = run(o_pre), b = run(o_simd);
            std::cout << "  Niti: " << threads << (count_only ? ", samo COUNT(*)" : ", materijalizacija") << "\n";
            std::cout << "    skalarno                        -> Ukupno: " << a.total_time_ms << " ms (Part: "
                      << a.partition_time_ms << " ms, Join: " << a.join_time_ms << " ms)\n";
            std::cout << "    SIMD (hash ponovo)              -> Ukupno: " << p.total_time_ms << " ms (Part: "
                      << p.partition_time_ms << " ms, Join: " << p.join_time_ms << " ms) | Ubrzanje: "
                      << a.total_time_ms / p.total_time_ms << "x\n";
            std::cout << "    SIMD (hash unaprijed, konacna)  -> Ukupno: " << b.total_time_ms << " ms (Part: "
                      << b.partition_time_ms << " ms, Join: " << b.join_time_ms << " ms) | Ubrzanje: "
                      << a.total_time_ms / b.total_time_ms << "x\n";
        }
    }
    std::cout << "\n";
}

// Eksperiment 6: nacin upisa rezultata u Varijanti C.
// [B]   omp for, efikasan upis (poredjenje)
// [C]   taskovi, jedan prolaz: lokalni vektori, pa kopiranje u jedan niz
// [C2]  taskovi, dva prolaza: 1. prolaz broji, jedna alokacija tacne velicine
//       (bez nula), 2. prolaz upisuje svaki par direktno na mjesto
// [C2]+SIMD  isto, sa vektorizovanim poredjenjem kljuceva
// [Ca]+SIMD  konacna varijanta: nacin upisa se bira po particiji iz uzorka
// Ubrzanje je u odnosu na istu varijantu sa 1 niti, a "vs seq" u odnosu na
// sekvencijalni join sa efikasnim upisom.
// Redoslijed mjerenja: prvo sve varijante sa efikasnim upisom (za sve brojeve niti),
// pa tek onda C sa jednim prolazom. Velike alokacije lokalnih vektora na Macu sa
// 8 GB RAM-a mogu na kratko usporiti mjerenja koja slijede neposredno iza njih.
void run_exp6_two_pass(
    const std::string& label, size_t r_size, size_t s_size, int64_t max_key,
    bool is_skewed, double skew_theta
) {
    std::vector<Tuple> R, S;
    load_data(R, S, r_size, s_size, max_key, is_skewed, skew_theta);
    const JoinMetrics seq = seq_baseline(R, S);

    TaskJoinOptions o_c, o_c2, o_c2s, o_ca;
    o_c2.two_pass = true;
    o_c2s.two_pass = true;
    o_c2s.use_simd = true;
    o_ca.auto_two_pass = true;
    o_ca.use_simd = true;

    const int TH[4] = {1, 2, 4, 8};
    double t[4][5] = {};          // [niti][B, C, C2, C2+SIMD, Ca]
    size_t two_pass_parts = 0;
    auto run_c = [&](int threads, const TaskJoinOptions& o) {
        return median_run([&] { TaskJoinMetrics m; ParallelTaskHashJoin::join(R, S, threads, &m, o); return m; });
    };

    // Faza 1: varijante sa efikasnim upisom.
    for (int k = 0; k < 4; ++k) {
        const int threads = TH[k];
        const PartitionedJoinMetrics be = median_run([&] {
            PartitionedJoinMetrics m; ParallelPartitionedHashJoin::join(R, S, threads, &m, 6, true); return m;
        });
        const TaskJoinMetrics c2 = run_c(threads, o_c2), c2s = run_c(threads, o_c2s), ca = run_c(threads, o_ca);
        t[k][0] = be.total_time_ms;
        t[k][2] = c2.total_time_ms;
        t[k][3] = c2s.total_time_ms;
        t[k][4] = ca.total_time_ms;
        two_pass_parts = ca.two_pass_partitions;
    }
    // Faza 2: C sa jednim prolazom (lokalni vektori).
    for (int k = 0; k < 4; ++k) t[k][1] = run_c(TH[k], o_c).total_time_ms;

    const char* names[5] = {
        "    [B]  omp for, efikasan upis      -> ",
        "    [C]  taskovi, jedan prolaz       -> ",
        "    [C2] taskovi, dva prolaza        -> ",
        "    [C2] + SIMD                      -> ",
        "    [Ca] automatski + SIMD (konacna) -> "};

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Scenario: " << label << " | Seq Baseline (efikasan upis): " << seq.total_time_ms << " ms\n";
    for (int k = 0; k < 4; ++k) {
        std::cout << "  Niti: " << TH[k] << "\n";
        for (int i = 0; i < 5; ++i) {
            std::cout << names[i] << t[k][i] << " ms | Ubrzanje: " << t[0][i] / t[k][i]
                      << "x | vs seq: " << seq.total_time_ms / t[k][i] << "x";
            if (i == 4) std::cout << " (dva prolaza: " << two_pass_parts << " od 64 particije)";
            std::cout << "\n";
        }
    }
    std::cout << "\n";
}

// Eksperiment 7: osnovni (naivni) naspram efikasnog upisa u varijantama A i B.
// Isti algoritam trazenja parova, razlikuje se samo upis rezultata, pa razlika
// pokazuje koliko je kostalo kopiranje memorije (memmove, bzero).
// Prvo se mjeri efikasan upis za sve brojeve niti, pa osnovni upis, iz istog
// razloga kao u eksperimentu 6.
void run_exp7_write_ab(
    const std::string& label, size_t r_size, size_t s_size, int64_t max_key,
    bool is_skewed, double skew_theta
) {
    std::vector<Tuple> R, S;
    load_data(R, S, r_size, s_size, max_key, is_skewed, skew_theta);
    const JoinMetrics seq = seq_baseline(R, S);

    const int TH[4] = {1, 2, 4, 8};
    double eff[4][2] = {}, naive[4][2] = {};   // [niti][A, B]
    for (int pass = 0; pass < 2; ++pass) {
        const bool efficient = (pass == 0);
        for (int k = 0; k < 4; ++k) {
            const int threads = TH[k];
            const JoinMetrics a = median_run([&] {
                JoinMetrics m; ParallelSharedHashJoin::join(R, S, threads, &m, efficient); return m;
            });
            const PartitionedJoinMetrics b = median_run([&] {
                PartitionedJoinMetrics m; ParallelPartitionedHashJoin::join(R, S, threads, &m, 6, efficient); return m;
            });
            double* row = efficient ? eff[k] : naive[k];
            row[0] = a.total_time_ms;
            row[1] = b.total_time_ms;
        }
    }

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Scenario: " << label << " | Seq Baseline (efikasan upis): " << seq.total_time_ms << " ms\n";
    for (int k = 0; k < 4; ++k) {
        std::cout << "  Niti: " << TH[k] << "\n";
        std::cout << "    [A] osnovni upis: " << naive[k][0] << " ms | efikasan upis: " << eff[k][0]
                  << " ms | razlika: " << naive[k][0] / eff[k][0] << "x\n";
        std::cout << "    [B] osnovni upis: " << naive[k][1] << " ms | efikasan upis: " << eff[k][1]
                  << " ms | razlika: " << naive[k][1] / eff[k][1] << "x\n";
    }
    std::cout << "\n";
}

// Mod za profilisanje (npr. Intel VTune): pokrece samo jedan scenarij, bez verifikacije i
// ostalih eksperimenata, da se u profilu vidi samo jedna varijanta.
//   hash_join profil <varijanta> <skup> <niti> [ponavljanja]
//   varijanta: seq | A | B | Aeff | Beff | C | Csimd | Ccount | Csimdcount | C2 | C2simd | Cauto
//   (A i B = osnovni upis, Aeff i Beff = efikasan upis)
//   skup:      uniform (1M x 5M) | zipf (Zipf 1.1, 15k x 60k)
void print_profile_usage() {
    std::cout << "Upotreba: hash_join profil <seq|A|B|Aeff|Beff|C|Csimd|Ccount|Csimdcount|C2|C2simd|Cauto> <uniform|zipf> <niti> [ponavljanja]\n"
              << "Primjer:  hash_join profil B zipf 8 5\n";
}

int run_profile(int argc, char** argv) {
    if (argc < 5) {
        print_profile_usage();
        return 1;
    }
    const std::string variant = argv[2];
    const std::string dataset = argv[3];
    const int threads = std::atoi(argv[4]);
    const int reps = (argc >= 6) ? std::atoi(argv[5]) : 5;
    if (threads < 1 || reps < 1) {
        print_profile_usage();
        return 1;
    }

    std::vector<Tuple> R, S;
    if (dataset == "uniform") {
        R = DataGenerator::generate_uniform(1000000, 1, 1000000, 42);
        S = DataGenerator::generate_uniform(5000000, 1, 1000000, 99);
    } else if (dataset == "zipf") {
        R = DataGenerator::generate_zipfian(15000, 5000, 1.1, 42);
        S = DataGenerator::generate_zipfian(60000, 5000, 1.1, 99);
    } else {
        print_profile_usage();
        return 1;
    }

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "PROFIL: varijanta " << variant << ", skup " << dataset << ", niti " << threads
              << ", ponavljanja " << reps << "\n";

    for (int rep = 0; rep < reps; ++rep) {
        double total = 0.0;
        size_t count = 0;
        if (variant == "seq") {
            JoinMetrics m;
            count = SeqHashJoin::join(R, S, &m).size();
            total = m.total_time_ms;
        } else if (variant == "A" || variant == "Aeff") {
            JoinMetrics m;
            count = ParallelSharedHashJoin::join(R, S, threads, &m, variant == "Aeff").size();
            total = m.total_time_ms;
        } else if (variant == "B" || variant == "Beff") {
            PartitionedJoinMetrics m;
            count = ParallelPartitionedHashJoin::join(R, S, threads, &m, 6, variant == "Beff").size();
            total = m.total_time_ms;
        } else if (variant == "C" || variant == "Csimd" || variant == "Ccount" || variant == "Csimdcount" ||
                   variant == "C2" || variant == "C2simd" || variant == "Cauto") {
            TaskJoinOptions o;
            o.use_simd = (variant == "Csimd" || variant == "Csimdcount" || variant == "C2simd" || variant == "Cauto");
            o.two_pass = (variant == "C2" || variant == "C2simd");
            o.auto_two_pass = (variant == "Cauto");
            o.count_only = (variant == "Ccount" || variant == "Csimdcount");
            TaskJoinMetrics m;
            ParallelTaskHashJoin::join(R, S, threads, &m, o);
            count = m.result_count;
            total = m.total_time_ms;
            std::cout << "  [" << rep + 1 << "] Part: " << m.partition_time_ms << " ms, Join: "
                      << m.join_time_ms << " ms, Merge: " << m.merge_time_ms << " ms\n";
        } else {
            print_profile_usage();
            return 1;
        }
        std::cout << "  [" << rep + 1 << "] Ukupno: " << total << " ms | Parova: " << count << "\n";
    }
    return 0;
}

// Jedan eksperiment (1-7). Svaki se moze pokrenuti i kao poseban proces
// (hash_join exp <broj>), da memorija koju je zauzeo prethodni eksperiment ne
// utice na sljedeci.
void run_experiment(int e) {
    switch (e) {
    case 1:
        std::cout << "=== EKSPERIMENT 1: NESTED LOOP vs. SEQ HASH JOIN ===\n";
        run_exp1_nested_vs_hash(5000, 20000);
        run_exp1_nested_vs_hash(15000, 50000);
        run_exp1_nested_vs_hash(30000, 100000);
        break;
    case 2:
        std::cout << "=== EKSPERIMENT 2: FLAT CHAINING vs. OPEN ADDRESSING ===\n";
        run_exp2_chaining_vs_open("Uniformni (1M x 5M)", 1000000, 5000000, 1000000, false);
        run_exp2_chaining_vs_open("Skewed / Zipfian 0.9 (50k x 200k)", 50000, 200000, 10000, true, 0.9);
        break;
    case 3:
        std::cout << "=== EKSPERIMENT 3: PARALELNO SKALIRANJE (VARIJANTA A vs. VARIJANTA B) ===\n";
        run_exp3_parallel_scaling("Uniformni (1M x 5M)", 1000000, 5000000, 1000000, false);
        // 15k x 60k (33,6 miliona parova, ~1 GB) umjesto 25k x 100k (94,2 miliona, ~3 GB):
        // veci skup na 8 GB RAM-a tjera macOS u swap, pa vremena postaju nestabilna.
        run_exp3_parallel_scaling("Skewed / Zipfian 1.1 (15k x 60k)", 15000, 60000, 5000, true, 1.1);
        break;
    case 4:
        std::cout << "=== EKSPERIMENT 4: OMP FOR (VARIJANTA B) vs. OMP TASK (VARIJANTA C) ===\n";
        run_exp4_for_vs_tasks("Uniformni (1M x 5M)", 1000000, 5000000, 1000000, false, 0.0);
        // Isti Zipf skup kao u eksperimentu 3, da se B i C mogu direktno porediti.
        run_exp4_for_vs_tasks("Skewed / Zipfian 1.1 (15k x 60k)", 15000, 60000, 5000, true, 1.1);
        break;
    case 5:
        std::cout << "=== EKSPERIMENT 5: SKALARNO vs. #pragma omp simd (VARIJANTA C) ===\n";
        run_exp5_simd("Uniformni (1M x 5M)", 1000000, 5000000, 1000000, false, 0.0);
        run_exp5_simd("Skewed / Zipfian 0.9 (30k x 120k)", 30000, 120000, 10000, true, 0.9);
        break;
    case 6:
        std::cout << "=== EKSPERIMENT 6: NACIN UPISA REZULTATA (VARIJANTA C) ===\n";
        run_exp6_two_pass("Skewed / Zipfian 1.1 (15k x 60k)", 15000, 60000, 5000, true, 1.1);
        run_exp6_two_pass("Uniformni (1M x 5M)", 1000000, 5000000, 1000000, false, 0.0);
        break;
    case 7:
        std::cout << "=== EKSPERIMENT 7: OSNOVNI vs. EFIKASAN UPIS (VARIJANTE A i B) ===\n";
        run_exp7_write_ab("Skewed / Zipfian 1.1 (15k x 60k)", 15000, 60000, 5000, true, 1.1);
        run_exp7_write_ab("Uniformni (1M x 5M)", 1000000, 5000000, 1000000, false, 0.0);
        break;
    default:
        std::cout << "Nepoznat eksperiment: " << e << " (dozvoljeno 1-7)\n";
    }
}

int main(int argc, char** argv) {
    // hash_join               -> verifikacija + svi eksperimenti u jednom procesu
    // hash_join test          -> samo verifikacija
    // hash_join exp <1-7>     -> samo jedan eksperiment
    // hash_join profil ...    -> mod za profilisanje
    if (argc >= 2 && std::string(argv[1]) == "profil") {
        return run_profile(argc, argv);
    }
    if (argc >= 2 && std::string(argv[1]) == "test") {
        run_verification();
        return 0;
    }
    if (argc >= 3 && std::string(argv[1]) == "exp") {
        run_experiment(std::atoi(argv[2]));
        return 0;
    }

    run_verification();
    std::cout << "Svaka vrijednost u eksperimentima je medijana od " << REPS << " mjerenja.\n\n";
    for (int e = 1; e <= 7; ++e) run_experiment(e);
    return 0;
}