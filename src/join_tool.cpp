// hashjoin: korisnicki alat za spajanje dvije CSV tabele po kljucu.
//
// Primjer:
//   ./hashjoin narudzbe.csv kupci.csv --kljuc kupac_id --izlaz rezultat.csv
//
// Alat prije spajanja analizira kljuceve (broj parova, nepoklopljeni redovi,
// najcesci kljucevi), upozori ako bi rezultat bio ogroman, sam izabere
// algoritam iz projekta i objasni zasto, pa zapise spojenu tabelu.
//
// Koriste se konacne verzije algoritama iz projekta (efikasan upis rezultata):
//   sekvencijalni: SeqHashJoin sa efficient_write
//   radix:         Varijanta B (omp for) sa efficient_write
//   taskovi:       konacna Varijanta C (taskovi + SIMD + automatski izbor upisa)
//
// --json      ispisuje rezultat kao JSON (za graficki interfejs u folderu ui/)
// --uporedi   pokrece sva tri algoritma (medijana od 3 mjerenja) i poredi vremena

#include "types.hpp"
#include "seq_hash_join.hpp"
#include "parallel_partitioned_hash_join.hpp"
#include "parallel_task_hash_join.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <omp.h>

namespace {

// ------------------------------------------------------------------ CSV

struct Span { size_t begin, end; };  // [begin, end) sirovog polja u liniji

// Dijeli liniju na polja; podrzava navodnike ("a,b" i "" unutar navodnika).
// Polja ne smiju sadrzavati novi red.
std::vector<Span> split_spans(std::string_view line, char delim) {
    std::vector<Span> out;
    size_t i = 0, start = 0;
    bool quoted = false;
    for (; i < line.size(); ++i) {
        const char c = line[i];
        if (c == '"') quoted = !quoted;
        else if (c == delim && !quoted) { out.push_back({start, i}); start = i + 1; }
    }
    out.push_back({start, line.size()});
    return out;
}

std::string unquote(std::string_view f) {
    if (f.size() >= 2 && f.front() == '"' && f.back() == '"') {
        std::string s;
        for (size_t i = 1; i + 1 < f.size(); ++i) {
            if (f[i] == '"' && i + 2 < f.size() && f[i + 1] == '"') ++i;
            s += f[i];
        }
        return s;
    }
    return std::string(f);
}

std::string trim(std::string s) {
    const auto a = s.find_first_not_of(" \t");
    if (a == std::string::npos) return "";
    const auto b = s.find_last_not_of(" \t");
    return s.substr(a, b - a + 1);
}

struct Table {
    std::string path, name;              // name: ime fajla bez ekstenzije
    std::vector<std::string> header;     // imena kolona (bez navodnika)
    std::vector<std::string> lines;      // sirove linije podataka
    std::vector<std::string> key_text;   // vrijednost kljuca po redu ("" = NULL)
    size_t key_col = 0;
};

std::string stem(const std::string& path) {
    const auto slash = path.find_last_of("/\\");
    std::string f = slash == std::string::npos ? path : path.substr(slash + 1);
    const auto dot = f.find_last_of('.');
    return dot == std::string::npos ? f : f.substr(0, dot);
}

bool load_csv(const std::string& path, const std::string& key, char delim, Table& t, std::string& err) {
    std::ifstream in(path);
    if (!in) { err = "Ne mogu otvoriti fajl: " + path; return false; }
    t.path = path;
    t.name = stem(path);
    std::string line;
    if (!std::getline(in, line)) { err = "Fajl je prazan: " + path; return false; }
    if (!line.empty() && line.back() == '\r') line.pop_back();
    for (const auto& sp : split_spans(line, delim)) t.header.push_back(trim(unquote(std::string_view(line).substr(sp.begin, sp.end - sp.begin))));
    const auto it = std::find(t.header.begin(), t.header.end(), key);
    if (it == t.header.end()) {
        err = "Kolona '" + key + "' ne postoji u " + path + ". Kolone su:";
        for (const auto& h : t.header) err += " " + h;
        return false;
    }
    t.key_col = static_cast<size_t>(it - t.header.begin());
    size_t line_no = 1;
    while (std::getline(in, line)) {
        ++line_no;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const auto sp = split_spans(line, delim);
        if (sp.size() != t.header.size()) {
            err = path + ", red " + std::to_string(line_no) + ": ocekivano " + std::to_string(t.header.size()) +
                  " kolona, pronadjeno " + std::to_string(sp.size());
            return false;
        }
        const auto& k = sp[t.key_col];
        t.key_text.push_back(trim(unquote(std::string_view(line).substr(k.begin, k.end - k.begin))));
        t.lines.push_back(std::move(line));
    }
    return true;
}

// Linija bez kolone kljuca (da se kljuc u izlazu ne ponavlja dvaput).
std::string without_column(const std::string& line, size_t col, char delim) {
    const auto sp = split_spans(line, delim);
    std::string out;
    bool first = true;
    for (size_t i = 0; i < sp.size(); ++i) {
        if (i == col) continue;
        if (!first) out += delim;
        out.append(line, sp[i].begin, sp[i].end - sp[i].begin);
        first = false;
    }
    return out;
}

// ------------------------------------------------------------------ kljucevi

bool parse_int(const std::string& s, int64_t& v) {
    if (s.empty()) return false;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    return r.ec == std::errc() && r.ptr == s.data() + s.size();
}

// Pretvara kljuceve obje tabele u int64. Ako su svi cijeli brojevi, koriste se
// direktno; inace se tekstualni kljucevi kodiraju rjecnikom (isti tekst = isti broj).
// Prazan kljuc je NULL i ne spaja se ni sa cim (kao u SQL-u).
bool encode_keys(const Table& a, const Table& b, std::vector<Tuple>& ta, std::vector<Tuple>& tb) {
    bool numeric = true;
    int64_t tmp;
    for (const auto* t : {&a, &b})
        for (const auto& k : t->key_text)
            if (!k.empty() && !parse_int(k, tmp)) { numeric = false; break; }

    std::unordered_map<std::string, int64_t> dict;
    auto encode = [&](const Table& t, std::vector<Tuple>& out) {
        out.reserve(t.key_text.size());
        for (size_t i = 0; i < t.key_text.size(); ++i) {
            const auto& k = t.key_text[i];
            if (k.empty()) continue;
            int64_t v;
            if (numeric) parse_int(k, v);
            else v = dict.emplace(k, static_cast<int64_t>(dict.size())).first->second;
            out.push_back(Tuple{.id = static_cast<int64_t>(i), .key = v, .payload = static_cast<int64_t>(i)});
        }
    };
    encode(a, ta);
    encode(b, tb);
    return numeric;
}

// ------------------------------------------------------------------ analiza

struct HotKey { std::string text; uint64_t left, right, pairs; };

struct Analysis {
    uint64_t pairs = 0;
    size_t null_left = 0, null_right = 0;
    size_t unmatched_left = 0, unmatched_right = 0;
    size_t distinct_left = 0, distinct_right = 0;
    std::vector<HotKey> hot;  // najvise 5, po broju parova
    double top_share = 0.0;   // udio najjaceg kljuca u svim parovima
};

Analysis analyze(const Table& a, const Table& b, const std::vector<Tuple>& ta, const std::vector<Tuple>& tb) {
    Analysis an;
    an.null_left = a.lines.size() - ta.size();
    an.null_right = b.lines.size() - tb.size();
    std::unordered_map<int64_t, uint64_t> ca, cb;
    std::unordered_map<int64_t, size_t> example;  // kljuc -> red u a (ili b) za tekst kljuca
    for (const auto& t : ta) { if (ca[t.key]++ == 0) example[t.key] = static_cast<size_t>(t.id); }
    for (const auto& t : tb) cb[t.key]++;
    an.distinct_left = ca.size();
    an.distinct_right = cb.size();
    std::vector<HotKey> all;
    for (const auto& [k, n] : ca) {
        const auto it = cb.find(k);
        if (it == cb.end()) { an.unmatched_left += n; continue; }
        const uint64_t p = n * it->second;
        an.pairs += p;
        all.push_back({a.key_text[example[k]], n, it->second, p});
    }
    for (const auto& [k, n] : cb) if (!ca.count(k)) an.unmatched_right += n;
    const size_t top = std::min<size_t>(5, all.size());
    std::partial_sort(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(top), all.end(),
                      [](const HotKey& x, const HotKey& y) { return x.pairs > y.pairs; });
    all.resize(top);
    an.hot = std::move(all);
    if (an.pairs > 0 && !an.hot.empty()) an.top_share = static_cast<double>(an.hot[0].pairs) / static_cast<double>(an.pairs);
    return an;
}

// ------------------------------------------------------------------ ispis

std::string group(uint64_t v) {  // 1234567 -> 1.234.567
    std::string s = std::to_string(v), out;
    int n = 0;
    for (auto it = s.rbegin(); it != s.rend(); ++it) {
        if (n && n % 3 == 0) out += '.';
        out += *it;
        ++n;
    }
    return std::string(out.rbegin(), out.rend());
}

std::string human_bytes(double b) {
    const char* u[] = {"B", "KB", "MB", "GB", "TB"};
    int i = 0;
    while (b >= 1024.0 && i < 4) { b /= 1024.0; ++i; }
    std::ostringstream o;
    o << std::fixed << std::setprecision(b < 10 ? 1 : 0) << b << " " << u[i];
    std::string s = o.str();
    std::replace(s.begin(), s.end(), '.', ',');
    return s;
}

std::string pct(double x) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(x < 0.1 ? 2 : 1) << x * 100.0 << "%";
    std::string s = o.str();
    std::replace(s.begin(), s.end(), '.', ',');
    return s;
}

std::string fixed2(double x) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(2) << x;
    std::string s = o.str();
    std::replace(s.begin(), s.end(), '.', ',');
    return s;
}

void usage() {
    std::cout <<
        "Upotreba:\n"
        "  hashjoin <lijeva.csv> <desna.csv> --kljuc <kolona> [opcije]\n\n"
        "Opcije:\n"
        "  --kljuc <kolona>         kolona po kojoj se spaja (u obje tabele)\n"
        "  --kljuc-desno <kolona>   ako se kolona u desnoj tabeli zove drugacije\n"
        "  --izlaz <fajl.csv>       gdje zapisati rezultat (bez ovoga: samo izvjestaj)\n"
        "  --samo-broj              samo izracunaj broj parova (bez spajanja)\n"
        "  --uporedi                pokreni sva tri algoritma i uporedi vremena (bez zapisa)\n"
        "  --niti <N>               broj niti (podrazumijevano: sve jezgre)\n"
        "  --algoritam <ime>        auto | sekvencijalni | radix | taskovi (podrazumijevano: auto)\n"
        "  --max-parova <N>         granica za upozorenje (podrazumijevano: 50000000)\n"
        "  --nastavi                nastavi i kada je rezultat iznad granice\n"
        "  --razdvajac <znak>       razdvajac kolona (podrazumijevano: ,)\n"
        "  --json                   ispis u JSON formatu (za graficki interfejs)\n";
}

// ------------------------------------------------------------------ JSON

std::string jstr(const std::string& s) {
    std::string o = "\"";
    for (const unsigned char c : s) {
        switch (c) {
        case '"': o += "\\\""; break;
        case '\\': o += "\\\\"; break;
        case '\n': o += "\\n"; break;
        case '\r': o += "\\r"; break;
        case '\t': o += "\\t"; break;
        default:
            if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
            else o += static_cast<char>(c);
        }
    }
    return o + "\"";
}

std::string jnum(double x) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(3) << x;
    return o.str();
}

std::string jarr(const std::vector<std::string>& v) {
    std::string o = "[";
    for (size_t i = 0; i < v.size(); ++i) { if (i) o += ","; o += jstr(v[i]); }
    return o + "]";
}

// ------------------------------------------------------------------ algoritmi

const char* algo_label(const std::string& a) {
    return a == "sekvencijalni" ? "sekvencijalni hash join (flat chaining)"
         : a == "radix"         ? "particionisani radix hash join (varijanta B), 64 particije"
                                : "radix hash join sa OpenMP taskovima i SIMD-om (varijanta C), 64 particije";
}

JoinResults run_join(const std::string& a, const std::vector<Tuple>& TL, const std::vector<Tuple>& TR, int threads) {
    if (a == "sekvencijalni") return SeqHashJoin::join(TL, TR, nullptr, true);
    if (a == "radix") return ParallelPartitionedHashJoin::join(TL, TR, threads, nullptr, 6, true);
    TaskJoinOptions o;
    o.use_simd = true;
    o.auto_two_pass = true;
    return ParallelTaskHashJoin::join(TL, TR, threads, nullptr, o);
}

struct CompareRow { std::string algo; double ms; uint64_t pairs; };

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> pos;
    std::string key, key_right, out_path, algo = "auto";
    bool count_only = false, force = false, json = false, compare = false;
    int threads = omp_get_max_threads();
    uint64_t max_pairs = 50'000'000;
    char delim = ',';

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* what) -> std::string {
            if (i + 1 >= argc) { std::cerr << "Nedostaje vrijednost za " << what << "\n"; std::exit(1); }
            return argv[++i];
        };
        if (a == "--kljuc") key = need("--kljuc");
        else if (a == "--kljuc-desno") key_right = need("--kljuc-desno");
        else if (a == "--izlaz") out_path = need("--izlaz");
        else if (a == "--samo-broj") count_only = true;
        else if (a == "--uporedi") compare = true;
        else if (a == "--json") json = true;
        else if (a == "--niti") threads = std::max(1, std::atoi(need("--niti").c_str()));
        else if (a == "--algoritam") algo = need("--algoritam");
        else if (a == "--max-parova") max_pairs = std::strtoull(need("--max-parova").c_str(), nullptr, 10);
        else if (a == "--nastavi") force = true;
        else if (a == "--razdvajac") { const auto d = need("--razdvajac"); delim = d == "\\t" ? '\t' : d[0]; }
        else if (a == "-h" || a == "--help" || a == "--pomoc") { usage(); return 0; }
        else if (!a.empty() && a[0] == '-') { std::cerr << "Nepoznata opcija: " << a << "\n\n"; usage(); return 1; }
        else pos.push_back(a);
    }
    if (pos.size() != 2 || key.empty()) { usage(); return 1; }
    if (key_right.empty()) key_right = key;

    auto fail = [&](const std::string& msg) {
        if (json) std::cout << "{\"status\":\"greska\",\"poruka\":" << jstr(msg) << "}\n";
        else std::cerr << "Greska: " << msg << "\n";
        return 1;
    };
    if (algo != "auto" && algo != "sekvencijalni" && algo != "radix" && algo != "taskovi")
        return fail("Nepoznat algoritam: " + algo);

    using clock = std::chrono::high_resolution_clock;
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    const auto t0 = clock::now();

    Table L, Rt;
    std::string err;
    if (!load_csv(pos[0], key, delim, L, err) || !load_csv(pos[1], key_right, delim, Rt, err)) return fail(err);
    std::vector<Tuple> TL, TR;
    const bool numeric = encode_keys(L, Rt, TL, TR);
    const auto t_load = clock::now();

    const Analysis an = analyze(L, Rt, TL, TR);
    const auto t_an = clock::now();

    // Prosjecna duzina izlaznog reda, za procjenu velicine rezultata.
    double avg_l = 0, avg_r = 0;
    for (const auto& l : L.lines) avg_l += static_cast<double>(l.size());
    for (const auto& l : Rt.lines) avg_r += static_cast<double>(l.size());
    avg_l /= std::max<size_t>(1, L.lines.size());
    avg_r /= std::max<size_t>(1, Rt.lines.size());
    const double est_bytes = static_cast<double>(an.pairs) * (avg_l + avg_r + 1.0);
    const bool skewed = an.top_share > 1.0 / static_cast<double>(threads) && an.top_share > 0.05;

    // ---------------- izbor algoritma ----------------
    const size_t build_rows = std::min(TL.size(), TR.size());
    std::string chosen = algo, reason;
    if (algo == "auto") {
        // Mala tabela sama po sebi nije dovoljna: ako se kljucevi ponavljaju u obje
        // tabele, i mala tabela moze dati milione parova, pa se paralelizam isplati.
        if ((build_rows < 20000 && an.pairs < 1'000'000) || threads == 1) {
            chosen = "sekvencijalni";
            reason = threads == 1 ? "jedna nit" : "mala tabela i malo parova, paralelizam se ne isplati";
        } else if (skewed) {
            chosen = "taskovi";
            reason = "jedan kljuc nosi " + pct(an.top_share) + " posla, vruce particije se dijele na vise niti";
        } else {
            chosen = "radix";
            reason = "velika tabela, ravnomjerni kljucevi: particije staju u kes, a taskovi ovdje nemaju sta popraviti";
        }
    } else {
        reason = "izabrano rucno";
    }

    // Status: ok | prazno | upozorenje | samo_broj | poredjenje
    std::string status = "ok";
    if (an.pairs == 0) status = "prazno";
    else if (count_only) status = "samo_broj";
    else if (an.pairs > max_pairs && !force) status = "upozorenje";
    else if (compare) status = "poredjenje";

    // ---------------- spajanje / poredjenje ----------------
    JoinResults res;
    uint64_t found = 0;
    double join_ms = 0, write_ms = 0;
    std::vector<CompareRow> cmp;
    if (status == "ok") {
        const auto tj0 = clock::now();
        res = run_join(chosen, TL, TR, threads);
        found = res.size();
        join_ms = ms(tj0, clock::now());
    } else if (status == "poredjenje") {
        for (const std::string a : {"sekvencijalni", "radix", "taskovi"}) {
            std::vector<double> t;
            uint64_t n = 0;
            for (int r = 0; r < 3; ++r) {
                const auto a0 = clock::now();
                n = run_join(a, TL, TR, threads).size();
                t.push_back(ms(a0, clock::now()));
            }
            std::sort(t.begin(), t.end());
            cmp.push_back({a, t[1], n});
        }
    }

    // ---------------- zapis rezultata ----------------
    if (status == "ok" && !out_path.empty()) {
        const auto tw0 = clock::now();
        std::FILE* f = std::fopen(out_path.c_str(), "wb");
        if (!f) return fail("Ne mogu pisati u " + out_path);
        std::vector<char> buf(1 << 22);
        std::setvbuf(f, buf.data(), _IOFBF, buf.size());

        // Zaglavlje: kolone lijeve tabele, pa desne bez kolone kljuca.
        // Ime koje postoji u obje tabele dobija prefiks "tabela.".
        std::string hdr;
        auto name_of = [&](const Table& t, const Table& other, size_t i) {
            const auto& h = t.header[i];
            const bool clash = std::find(other.header.begin(), other.header.end(), h) != other.header.end();
            return (clash && !(i == t.key_col && &t == &L)) ? t.name + "." + h : h;
        };
        for (size_t i = 0; i < L.header.size(); ++i) { if (i) hdr += delim; hdr += name_of(L, Rt, i); }
        for (size_t i = 0; i < Rt.header.size(); ++i) { if (i == Rt.key_col) continue; hdr += delim; hdr += name_of(Rt, L, i); }
        hdr += '\n';
        std::fwrite(hdr.data(), 1, hdr.size(), f);

        std::vector<std::string> right_rest(Rt.lines.size());
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (size_t i = 0; i < Rt.lines.size(); ++i) right_rest[i] = without_column(Rt.lines[i], Rt.key_col, delim);

        for (const auto& r : res) {
            const auto& ll = L.lines[static_cast<size_t>(r.r_payload)];
            const auto& rr = right_rest[static_cast<size_t>(r.s_payload)];
            std::fwrite(ll.data(), 1, ll.size(), f);
            if (!rr.empty()) { std::fputc(delim, f); std::fwrite(rr.data(), 1, rr.size(), f); }
            std::fputc('\n', f);
        }
        std::fclose(f);
        write_ms = ms(tw0, clock::now());
    }

    // ---------------- JSON ispis ----------------
    if (json) {
        std::ostringstream o;
        auto table_json = [&](const Table& t) {
            return std::string("{\"putanja\":") + jstr(t.path) + ",\"ime\":" + jstr(t.name) +
                   ",\"redova\":" + std::to_string(t.lines.size()) + ",\"kolone\":" + jarr(t.header) + "}";
        };
        o << "{\"status\":" << jstr(status)
          << ",\"lijeva\":" << table_json(L) << ",\"desna\":" << table_json(Rt)
          << ",\"kljuc\":" << jstr(key) << ",\"kljuc_desno\":" << jstr(key_right)
          << ",\"numericki\":" << (numeric ? "true" : "false")
          << ",\"niti\":" << threads << ",\"max_parova\":" << max_pairs
          << ",\"analiza\":{\"parova\":" << an.pairs
          << ",\"razlicitih_lijevo\":" << an.distinct_left << ",\"razlicitih_desno\":" << an.distinct_right
          << ",\"bez_para_lijevo\":" << an.unmatched_left << ",\"bez_para_desno\":" << an.unmatched_right
          << ",\"null_lijevo\":" << an.null_left << ",\"null_desno\":" << an.null_right
          << ",\"procjena_bajta\":" << jnum(est_bytes) << ",\"udio_najjaceg\":" << jnum(an.top_share)
          << ",\"neravnomjerno\":" << (skewed ? "true" : "false") << ",\"najcesci\":[";
        for (size_t i = 0; i < an.hot.size(); ++i) {
            const auto& h = an.hot[i];
            o << (i ? "," : "") << "{\"kljuc\":" << jstr(h.text) << ",\"lijevo\":" << h.left
              << ",\"desno\":" << h.right << ",\"parova\":" << h.pairs << "}";
        }
        o << "]},\"algoritam\":{\"ime\":" << jstr(chosen) << ",\"opis\":" << jstr(algo_label(chosen))
          << ",\"razlog\":" << jstr(reason) << "}"
          << ",\"vremena_ms\":{\"ucitavanje\":" << jnum(ms(t0, t_load)) << ",\"analiza\":" << jnum(ms(t_load, t_an))
          << ",\"spajanje\":" << jnum(join_ms) << ",\"zapis\":" << jnum(write_ms) << "}"
          << ",\"pronadjeno\":" << found << ",\"izlaz\":" << jstr(status == "ok" ? out_path : "")
          << ",\"poredjenje\":[";
        for (size_t i = 0; i < cmp.size(); ++i)
            o << (i ? "," : "") << "{\"algoritam\":" << jstr(cmp[i].algo) << ",\"opis\":" << jstr(algo_label(cmp[i].algo))
              << ",\"ms\":" << jnum(cmp[i].ms) << ",\"parova\":" << cmp[i].pairs << "}";
        o << "]}\n";
        std::cout << o.str();
        return status == "upozorenje" ? 2 : 0;
    }

    // ---------------- tekstualni ispis ----------------
    std::cout << "\n";
    std::cout << "Lijeva tabela: " << L.path << "   " << group(L.lines.size()) << " redova\n";
    std::cout << "Desna tabela:  " << Rt.path << "   " << group(Rt.lines.size()) << " redova\n";
    std::cout << "Kljuc: " << key << (key_right != key ? " = " + key_right : "")
              << (numeric ? "  (cijeli brojevi)" : "  (tekst, kodiran rjecnikom)") << "\n\n";

    std::cout << "Analiza kljuceva\n";
    std::cout << "  Razlicitih kljuceva: " << group(an.distinct_left) << " lijevo, " << group(an.distinct_right) << " desno\n";
    std::cout << "  Ocekivani rezultat:  " << group(an.pairs) << " redova (~" << human_bytes(est_bytes) << ")\n";
    if (an.unmatched_left)
        std::cout << "  ! " << group(an.unmatched_left) << " redova iz " << L.name << " nema par u " << Rt.name << "\n";
    if (an.unmatched_right)
        std::cout << "  ! " << group(an.unmatched_right) << " redova iz " << Rt.name << " nema par u " << L.name << "\n";
    if (an.null_left || an.null_right)
        std::cout << "  ! Prazan kljuc (NULL): " << group(an.null_left) << " lijevo, " << group(an.null_right)
                  << " desno; takvi redovi se ne spajaju\n";
    if (!an.hot.empty() && static_cast<double>(an.hot[0].pairs) >= 0.01 * static_cast<double>(an.pairs)) {
        std::cout << (skewed ? "  ! Neravnomjerni kljucevi:" : "  Najcesci kljucevi:") << "\n";
        for (const auto& h : an.hot) {
            if (static_cast<double>(h.pairs) < 0.01 * static_cast<double>(an.pairs)) break;
            std::cout << "      " << std::left << std::setw(14) << ("'" + h.text + "'") << std::right
                      << group(h.left) << " x " << group(h.right) << " = " << group(h.pairs)
                      << " parova (" << pct(static_cast<double>(h.pairs) / static_cast<double>(std::max<uint64_t>(1, an.pairs))) << ")\n";
        }
    }
    if (!skewed && an.pairs > 0) std::cout << "  Kljucevi su ravnomjerno rasporedjeni\n";
    std::cout << "\n";

    if (status == "prazno") {
        std::cout << "Nijedan kljuc se ne poklapa, rezultat bi bio prazan.\n";
        return 0;
    }
    if (status == "samo_broj") {
        // Analiza vec zna tacan broj parova (zbir lijevo x desno po kljucu),
        // pa za brojanje nije potrebno pravo spajanje.
        std::cout << "Samo brojanje: rezultat bi imao " << group(an.pairs) << " redova (~" << human_bytes(est_bytes) << ").\n"
                  << "  Broj je izracunat iz analize kljuceva, bez pravljenja parova ("
                  << fixed2(ms(t0, t_an)) << " ms ukupno).\n";
        return 0;
    }
    if (status == "upozorenje") {
        std::cout << "UPOZORENJE: rezultat bi imao " << group(an.pairs) << " redova (~" << human_bytes(est_bytes) << ").\n"
                  << "  Vjerovatno uzrok: kljuc koji se ponavlja u obje tabele (vidi najcesce kljuceve iznad).\n"
                  << "  Spajanje NIJE pokrenuto. Mozete:\n"
                  << "    --samo-broj   prebrojati parove bez pravljenja rezultata\n"
                  << "    --nastavi     ipak napraviti cijeli rezultat\n";
        return 2;
    }
    if (status == "poredjenje") {
        std::cout << "Poredjenje algoritama (" << threads << " niti, medijana od 3 mjerenja):\n";
        for (const auto& c : cmp)
            std::cout << "  " << std::left << std::setw(15) << c.algo << std::right << fixed2(c.ms) << " ms  ("
                      << group(c.pairs) << " parova)  " << fixed2(cmp[0].ms / c.ms) << "x u odnosu na sekvencijalni\n";
        std::cout << "  Automatski izbor bi bio: " << chosen << " (" << reason << ")\n";
        return 0;
    }

    std::cout << "Izabrana metoda: " << algo_label(chosen) << (chosen == "sekvencijalni" ? "" : ", " + std::to_string(threads) + " niti") << "\n"
              << "  (razlog: " << reason << ")\n";
    std::cout << "\nGotovo. Pronadjeno " << group(found) << " parova.\n";
    std::cout << "  Ucitavanje:  " << fixed2(ms(t0, t_load)) << " ms\n";
    std::cout << "  Analiza:     " << fixed2(ms(t_load, t_an)) << " ms\n";
    std::cout << "  Spajanje:    " << fixed2(join_ms) << " ms\n";
    if (write_ms > 0) std::cout << "  Zapis:       " << fixed2(write_ms) << " ms  -> " << out_path << "\n";
    else std::cout << "  (rezultat nije zapisan; dodajte --izlaz rezultat.csv)\n";
    return 0;
}