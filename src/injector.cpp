// NSGA-II swirl-coaxial injector optimizer, C++17. Same algorithm and random stream as the
// Rust, Julia and Numba versions.
//   g++ -std=c++17 -O3 -march=native -ffp-contract=off -pthread injector.cpp -o injector_cpp
//   ./injector_cpp run POP GEN RESTARTS THREADS SEED REPEATS front.csv
//   ./injector_cpp eval genes.csv out.csv
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

constexpr double PI = 3.141592653589793, SQRT2 = 1.4142135623730951;
constexpr int NV = 9, NG = 16;
using Genes = std::array<double, NV>;
using Obj = std::array<double, 3>;
using Con = std::array<double, NG>;

// ---------------------------------------------------------------- inputs
struct Liquid { double rho, mu, sigma; };
const Liquid OX{1134.0, 1.87e-4, 0.0127}, FU{806.0, 1.60e-3, 0.0235};  // LOX, RP-1
const double PC = 5.0 * 1e5 + 1.01325e5, MDOT = 0.150, OF = 2.3;
const double MDOT_OX = MDOT * OF / (1.0 + OF), MDOT_FU = MDOT / (1.0 + OF);
const double RHO_G = PC * 22.5 / (8314.46 * 3300.0);
const double DC = std::sqrt(4.0 * MDOT * 1680.0 / PC / PI) * std::sqrt(7.0);
constexpr double DP_MIN = 0.20, DP_MAX = 0.60, HALF_MIN = 30.0, HALF_MAX = 50.0, POST_WALL = 0.6e-3,
                 CORE_GAP = 0.3e-3, BODY_WALL = 1.5e-3, MARGIN = 0.5e-3, ARM_MAX = 3.0, XI = 0.5, TOL = 0.03e-3;
constexpr Genes LO{1, 1, .5, 3, .5, 3, .5, 3, 1}, HI{12, 8, 3, 6, 8, 16, 3, 6, 10},
                STEP{1, .05, .05, 1, .05, .05, .05, 1, .05};
constexpr int LENGTHS[6] = {1, 2, 4, 5, 6, 8};
constexpr double PACK[12] = {1, 2, 2.1547, 2.4142, 2.7013, 3, 3, 3.3048, 3.6131, 3.8130, 3.9238, 4.0296};

// ---------------------------------------------------------------- physics
struct Geo { double dn, din, n, arm; };
struct Swirl { double dp, k, r_core, film, half, tan, u; };

inline double fill_from_a(double a) {
    double y = 1.0;
    for (int i = 0; i < 60; ++i) {
        const double step = (y * y * (a * y + SQRT2) - SQRT2) / (y * (3.0 * a * y + 2.0 * SQRT2));
        y -= step;
        if (std::abs(step) < 1e-14) break;
    }
    return y * y;
}

inline Swirl swirler(double mdot, const Liquid& q, const Geo& g) {
    const double rn = g.dn / 2.0, rin = g.din / 2.0;
    const double re = 4.0 * mdot / (PI * q.mu * std::sqrt(g.n) * g.din);
    const double lam = 0.3164 / std::sqrt(std::sqrt(re));
    const double aeq = g.arm * rn / (g.n * rin * rin + 0.5 * lam * g.arm * std::max(g.arm - rn, 0.0));
    const double phi = fill_from_a(aeq);
    const double cd = phi * std::sqrt(phi / (2.0 - phi));
    const double an = PI * rn * rn, ai = g.n * PI * rin * rin, ca = cd * an;
    const double k = (1.0 / (ca * ca) + XI / (ai * ai)) / (2.0 * q.rho);
    const double s = std::sqrt(1.0 - phi), t = 2.0 * cd * aeq, s1 = 1.0 + s;
    const double tan = t / std::sqrt(std::max(s1 * s1 - t * t, 1e-9));
    return {k * mdot * mdot, k, s * rn, rn * (1.0 - s), std::atan(tan) * (180.0 / PI), tan,
            mdot / (q.rho * phi * an)};
}

inline double smd(const Liquid& l, const Swirl& s) {
    const double tc = s.film * std::cos(s.half * (PI / 180.0));
    return 4.52 * std::pow(l.sigma * l.mu * l.mu / (RHO_G * s.dp * s.dp), 0.25) * std::pow(tc, 0.25)
         + 0.39 * std::pow(l.sigma * l.rho / (RHO_G * s.dp), 0.25) * std::pow(tc, 0.75);
}

inline double tolerance_error(double mdot, const Liquid& l, const Geo& g) {
    double total = 0.0;
    for (int i = 0; i < 3; ++i) {
        const double a = i == 0 ? TOL : 0.0, b = i == 1 ? TOL : 0.0, c = i == 2 ? TOL : 0.0;
        const double hi = swirler(mdot, l, {g.dn + a, g.din + b, g.n, g.arm + c}).k;
        const double lo = swirler(mdot, l, {g.dn - a, g.din - b, g.n, g.arm - c}).k;
        const double e = 0.25 * std::log(hi / lo);
        total += e * e;
    }
    return std::sqrt(total);
}

// Fills objectives f and constraints g (feasible when <= 0); returns the total violation.
double evaluate(const Genes& x, Obj& f, Con& g) {
    const Geo a{x[1] * 1e-3, x[2] * 1e-3, x[3], x[4] * 1e-3}, b{x[5] * 1e-3, x[6] * 1e-3, x[7], x[8] * 1e-3};
    const double mo = MDOT_OX / x[0], mf = MDOT_FU / x[0];
    const Swirl o = swirler(mo, OX, a), q = swirler(mf, FU, b);
    const double post = a.dn / 2.0 + POST_WALL, rso = a.arm + a.din / 2.0, rsf = b.arm + b.din / 2.0;
    const double hit = std::max(q.r_core - a.dn / 2.0, 0.0) / o.tan;
    const double recess = std::ceil((hit + MARGIN) * 1e4 - 1e-9) / 1e4;
    const double half = std::atan((mo * o.u * o.tan + mf * q.u * q.tan) / (mo * o.u + mf * q.u)) * (180.0 / PI);
    const double face = PACK[int(std::round(x[0])) - 1] * (2.0 * std::max(rso, rsf) + 2.0 * BODY_WALL);
    const double vo = mo / OX.rho, vf = mf / FU.rho;
    const double d32 = (vo + vf) / (vo / smd(OX, o) + vf / smd(FU, q));
    const double err = std::hypot(tolerance_error(mo, OX, a), tolerance_error(mf, FU, b));
    g = {DP_MIN - o.dp / PC, DP_MIN - q.dp / PC, o.dp / PC - DP_MAX, q.dp / PC - DP_MAX,
         (HALF_MIN - half) / 45.0, (half - HALF_MAX) / 45.0, (post + CORE_GAP - q.r_core) / post,
         (a.dn / 2.0 - rso) / rso, (b.dn / 2.0 - rsf) / rsf, (post + CORE_GAP - (rsf - b.din)) / post,
         a.n * a.din / (2.0 * PI * rso) - 0.6, b.n * b.din / (2.0 * PI * rsf) - 0.6,
         face / (DC - 2e-3) - 1.0, recess / b.dn - 1.0,
         a.arm / (a.dn / 2.0) / ARM_MAX - 1.0, b.arm / (b.dn / 2.0) / ARM_MAX - 1.0};
    f = {d32 * 1e6, std::max(o.dp, q.dp) / 1e5, err * 100.0};
    double cv = 0.0;
    for (double& v : g) {
        if (!std::isfinite(v)) v = 1e3; else if (std::abs(v) < 1e-9) v = 0.0;
        cv += std::max(v, 0.0);
    }
    for (double& v : f) if (!std::isfinite(v)) v = 1e6;
    return cv;
}

// ---------------------------------------------------------------- NSGA-II
struct Rng {  // xoshiro256++ seeded by splitmix64
    uint64_t s[4];
    explicit Rng(uint64_t seed) {
        for (auto& v : s) {
            uint64_t z = (seed += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            v = z ^ (z >> 31);
        }
    }
    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    uint64_t next() {
        const uint64_t r = rotl(s[0] + s[3], 23) + s[0], t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
        return r;
    }
    double f() { return double(next() >> 11) / 9007199254740992.0; }
    int below(int n) { return int(f() * n); }
};

inline double clampd(double v, double lo, double hi) { return v < lo ? lo : v > hi ? hi : v; }
inline void snap(Genes& x) {
    for (int k = 0; k < NV; ++k)
        x[k] = clampd(LO[k] + std::nearbyint((x[k] - LO[k]) / STEP[k]) * STEP[k], LO[k], HI[k]);
}
inline int64_t key_of(const Genes& x) {  // grid index as one integer, in lexicographic order
    int64_t key = 0;
    for (int k = 0; k < NV; ++k)
        key = key * (int64_t(std::nearbyint((HI[k] - LO[k]) / STEP[k])) + 1) + int64_t(std::nearbyint((x[k] - LO[k]) / STEP[k]));
    return key;
}

struct Pop {
    std::vector<Genes> x; std::vector<Obj> f; std::vector<double> cv, crowd; std::vector<int32_t> rank;
    explicit Pop(int n = 0) { resize(n); }
    void resize(int n) { x.resize(n); f.resize(n); cv.resize(n); crowd.resize(n); rank.resize(n); }
    int size() const { return int(x.size()); }
};

struct Work { std::vector<int32_t> beats, nb, count, front, next, idx; };

inline bool dominates(const Pop& p, int i, int j) {
    if (p.cv[i] <= 0.0 && p.cv[j] <= 0.0) {
        const Obj &a = p.f[i], &b = p.f[j];
        return a[0] <= b[0] && a[1] <= b[1] && a[2] <= b[2] && (a[0] < b[0] || a[1] < b[1] || a[2] < b[2]);
    }
    return p.cv[i] < p.cv[j];
}

void rank_and_crowd(Pop& p, Work& w) {
    const int n = p.size();
    w.beats.resize(size_t(n) * n); w.nb.assign(n, 0); w.count.assign(n, 0);
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j) {
            if (dominates(p, i, j)) { w.beats[size_t(i) * n + w.nb[i]++] = j; ++w.count[j]; }
            else if (dominates(p, j, i)) { w.beats[size_t(j) * n + w.nb[j]++] = i; ++w.count[i]; }
        }
    w.front.clear();
    for (int i = 0; i < n; ++i) if (w.count[i] == 0) w.front.push_back(i);
    for (int level = 0; !w.front.empty(); ++level) {
        for (int i : w.front) { p.rank[i] = level; p.crowd[i] = 0.0; }
        w.idx = w.front;
        for (int m = 0; m < 3; ++m) {
            std::stable_sort(w.idx.begin(), w.idx.end(), [&](int a, int b) { return p.f[a][m] < p.f[b][m]; });
            const int a = w.idx.front(), b = w.idx.back();
            const double span = p.f[b][m] - p.f[a][m];
            p.crowd[a] = p.crowd[b] = std::numeric_limits<double>::infinity();
            if (span > 0.0)
                for (size_t k = 1; k + 1 < w.idx.size(); ++k)
                    p.crowd[w.idx[k]] += (p.f[w.idx[k + 1]][m] - p.f[w.idx[k - 1]][m]) / span;
        }
        w.next.clear();
        for (int i : w.front)
            for (int k = 0; k < w.nb[i]; ++k) {
                const int j = w.beats[size_t(i) * n + k];
                if (--w.count[j] == 0) w.next.push_back(j);
            }
        w.front.swap(w.next);
    }
}

void children(const Genes& a, const Genes& b, Genes& c0, Genes& c1, Rng& r) {
    c0 = a; c1 = b;
    if (r.f() <= 0.9)
        for (int k = 0; k < NV; ++k) {
            if (r.f() > 0.5) continue;
            const double u = r.f();
            const double beta = std::pow(u <= 0.5 ? 2.0 * u : 1.0 / (2.0 * (1.0 - u)), 1.0 / 16.0);
            c0[k] = 0.5 * ((1.0 + beta) * a[k] + (1.0 - beta) * b[k]);
            c1[k] = 0.5 * ((1.0 - beta) * a[k] + (1.0 + beta) * b[k]);
        }
    for (Genes* p : {&c0, &c1}) {
        Genes& c = *p;
        for (int k = 0; k < NV; ++k)
            if (r.f() < 1.0 / NV) {
                const double u = r.f();
                const double d = (u < 0.5 ? std::pow(2.0 * u, 1.0 / 21.0) - 1.0
                                          : 1.0 - std::pow(2.0 * (1.0 - u), 1.0 / 21.0)) * (HI[k] - LO[k]);
                c[k] += std::copysign(std::max(std::abs(d), STEP[k]), d);
            }
        snap(c);
        if (r.f() < 0.15) {
            constexpr double J[4] = {-2.0, -1.0, 1.0, 2.0};
            const double nn = clampd(c[0] + J[r.below(4)], LO[0], HI[0]), scale = std::sqrt(c[0] / nn);
            c[0] = nn;
            for (int i : LENGTHS) c[i] *= scale;
            snap(c);
        }
    }
}

// Sort by key and drop duplicates.
void unique_by_key(const Pop& in, Pop& out, std::vector<int64_t>& key, std::vector<int32_t>& idx) {
    const int n = in.size();
    key.resize(n); idx.resize(n);
    for (int i = 0; i < n; ++i) key[i] = key_of(in.x[i]);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return key[a] < key[b]; });
    out.resize(n);
    int m = 0;
    for (int k = 0; k < n; ++k) {
        const int i = idx[k];
        if (k > 0 && key[i] == key[idx[k - 1]]) continue;
        out.x[m] = in.x[i]; out.f[m] = in.f[i]; out.cv[m] = in.cv[i]; ++m;
    }
    out.resize(m);
}

using Clock = std::chrono::steady_clock;
inline double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

Pop search(int n, int gen, uint64_t seed, double* phase) {
    Rng r(seed); Work w; Con g;
    Pop p(n), all, uniq;
    std::vector<int64_t> key; std::vector<int32_t> idx;
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < NV; ++k) p.x[i][k] = LO[k] + r.f() * (HI[k] - LO[k]);
        snap(p.x[i]);
        p.cv[i] = evaluate(p.x[i], p.f[i], g);
    }
    rank_and_crowd(p, w);
    for (int it = 0; it < gen; ++it) {
        const auto t0 = Clock::now();
        auto pick = [&] {
            const int i = r.below(n), j = r.below(n);
            return (p.rank[i] < p.rank[j] || (p.rank[i] == p.rank[j] && p.crowd[i] > p.crowd[j])) ? i : j;
        };
        all = p; all.resize(2 * n);
        for (int k = 0; k < n; k += 2) {
            const int a = pick(), b = pick();
            children(p.x[a], p.x[b], all.x[n + k], all.x[n + k + 1], r);
        }
        const auto t1 = Clock::now();
        for (int i = n; i < 2 * n; ++i) all.cv[i] = evaluate(all.x[i], all.f[i], g);
        const auto t2 = Clock::now();
        unique_by_key(all, uniq, key, idx);
        rank_and_crowd(uniq, w);
        idx.resize(uniq.size());
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
            return uniq.rank[a] != uniq.rank[b] ? uniq.rank[a] < uniq.rank[b] : uniq.crowd[a] > uniq.crowd[b]; });
        for (int i = 0; i < n; ++i) {
            const int j = idx[i];
            p.x[i] = uniq.x[j]; p.f[i] = uniq.f[j]; p.cv[i] = uniq.cv[j]; p.rank[i] = uniq.rank[j]; p.crowd[i] = uniq.crowd[j];
        }
        const auto t3 = Clock::now();
        phase[0] += secs(t0, t1); phase[1] += secs(t1, t2); phase[2] += secs(t2, t3);
    }
    return p;
}

Pop keep_best(const Pop& p) {
    Pop q;
    for (int i = 0; i < p.size(); ++i) if (p.rank[i] == 0 && p.cv[i] <= 0.0) {
        q.x.push_back(p.x[i]); q.f.push_back(p.f[i]); q.cv.push_back(p.cv[i]);
    }
    q.rank.resize(q.x.size()); q.crowd.resize(q.x.size());
    return q;
}

// Independent restarts, merged into one front.
Pop nsga2(int n, int gen, int restarts, int threads, uint64_t seed, double* phase) {
    std::vector<Pop> runs(restarts);
    std::vector<std::array<double, 3>> ph(restarts, {0, 0, 0});
    for (int b = 0; b < restarts; b += threads) {
        std::vector<std::thread> pool;
        for (int k = b; k < std::min(b + threads, restarts); ++k)
            pool.emplace_back([&, k] { runs[k] = keep_best(search(n, gen, seed + 1000 * k, ph[k].data())); });
        for (auto& t : pool) t.join();
    }
    Pop all, u; Work w; std::vector<int64_t> key; std::vector<int32_t> idx;
    for (int k = 0; k < restarts; ++k) {
        all.x.insert(all.x.end(), runs[k].x.begin(), runs[k].x.end());
        all.f.insert(all.f.end(), runs[k].f.begin(), runs[k].f.end());
        for (int j = 0; j < 3; ++j) phase[j] += ph[k][j];
    }
    all.resize(int(all.x.size()));
    unique_by_key(all, u, key, idx);
    rank_and_crowd(u, w);
    Pop q = keep_best(u);
    idx.resize(q.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return q.f[a][0] < q.f[b][0]; });
    Pop out(q.size());
    for (int i = 0; i < q.size(); ++i) { out.x[i] = q.x[idx[i]]; out.f[i] = q.f[idx[i]]; }
    return out;
}

int main(int argc, char** argv) {
    const std::vector<std::string> a(argv + 1, argv + argc);
    if (a.size() == 8 && a[0] == "run") {
        Pop front;
        for (int rep = 0; rep < std::stoi(a[6]); ++rep) {
            double ph[3] = {0, 0, 0};
            const auto t0 = Clock::now();
            front = nsga2(std::stoi(a[1]), std::stoi(a[2]), std::stoi(a[3]), std::stoi(a[4]), std::stoull(a[5]), ph);
            std::printf("time %.6f %.6f %.6f %.6f\n", secs(t0, Clock::now()), ph[0], ph[1], ph[2]);
            std::fflush(stdout);
        }
        std::FILE* h = std::fopen(a[7].c_str(), "w");
        if (!h) return 1;
        for (int i = 0; i < front.size(); ++i) {
            for (double v : front.x[i]) std::fprintf(h, "%.17g,", v);
            std::fprintf(h, "%.17g,%.17g,%.17g\n", front.f[i][0], front.f[i][1], front.f[i][2]);
        }
        std::fclose(h);
    } else if (a.size() == 3 && a[0] == "eval") {
        std::ifstream in(a[1]); std::FILE* h = std::fopen(a[2].c_str(), "w");
        if (!in || !h) return 1;
        std::string line, cell;
        while (std::getline(in, line)) {
            std::stringstream ss(line); Genes x; Obj f; Con g;
            for (double& v : x) { std::getline(ss, cell, ','); v = std::stod(cell); }
            evaluate(x, f, g);
            for (double v : f) std::fprintf(h, "%.17g,", v);
            for (int i = 0; i < NG; ++i) std::fprintf(h, "%.17g%c", g[i], i + 1 < NG ? ',' : '\n');
        }
        std::fclose(h);
    } else { std::fprintf(stderr, "usage: run POP GEN RESTARTS THREADS SEED REPEATS out.csv | eval in.csv out.csv\n"); return 2; }
}
