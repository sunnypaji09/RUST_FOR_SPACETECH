# NSGA-II swirl-coaxial injector optimizer, Julia, standard library only.
# Same algorithm and random stream as the C++, Rust and Numba versions.
#   julia -O3 -t 2 injector.jl run POP GEN RESTARTS THREADS SEED REPEATS front.csv
#   julia injector.jl eval genes.csv out.csv
module Injector
using Printf

const NV, NG = 9, 16
# ---------------------------------------------------------------- inputs
struct Liquid; rho::Float64; mu::Float64; sigma::Float64; end
const OX = Liquid(1134.0, 1.87e-4, 0.0127)   # LOX
const FU = Liquid(806.0, 1.60e-3, 0.0235)    # RP-1
const PI = Float64(pi)
const SQRT2 = sqrt(2.0)
const PC = 5.0 * 1e5 + 1.01325e5
const MDOT, OF = 0.150, 2.3
const MDOT_OX, MDOT_FU = MDOT * OF / (1.0 + OF), MDOT / (1.0 + OF)
const RHO_G = PC * 22.5 / (8314.46 * 3300.0)
const DC = sqrt(4.0 * MDOT * 1680.0 / PC / PI) * sqrt(7.0)
const DP_MIN, DP_MAX, HALF_MIN, HALF_MAX = 0.20, 0.60, 30.0, 50.0
const POST_WALL, CORE_GAP, BODY_WALL, MARGIN = 0.6e-3, 0.3e-3, 1.5e-3, 0.5e-3
const ARM_MAX, XI, TOL = 3.0, 0.5, 0.03e-3
const LO = (1.0, 1.0, 0.5, 3.0, 0.5, 3.0, 0.5, 3.0, 1.0)
const HI = (12.0, 8.0, 3.0, 6.0, 8.0, 16.0, 3.0, 6.0, 10.0)
const STEP = (1.0, 0.05, 0.05, 1.0, 0.05, 0.05, 0.05, 1.0, 0.05)
const LENGTHS = (2, 3, 5, 6, 7, 9)
const PACK = (1.0, 2.0, 2.1547, 2.4142, 2.7013, 3.0, 3.0, 3.3048, 3.6131, 3.8130, 3.9238, 4.0296)

# ---------------------------------------------------------------- physics
struct Geo; dn::Float64; din::Float64; n::Float64; arm::Float64; end
struct Swirl; dp::Float64; k::Float64; r_core::Float64; film::Float64; half::Float64; tan::Float64; u::Float64; end

function fill_from_a(a)
    y = 1.0
    for _ in 1:60
        step = (y * y * (a * y + SQRT2) - SQRT2) / (y * (3.0 * a * y + 2.0 * SQRT2))
        y -= step
        abs(step) < 1e-14 && break
    end
    y * y
end

function swirler(mdot, q::Liquid, g::Geo)
    rn, rin = g.dn / 2.0, g.din / 2.0
    re = 4.0 * mdot / (PI * q.mu * sqrt(g.n) * g.din)
    lam = 0.3164 / sqrt(sqrt(re))
    aeq = g.arm * rn / (g.n * rin * rin + 0.5 * lam * g.arm * max(g.arm - rn, 0.0))
    phi = fill_from_a(aeq)
    cd = phi * sqrt(phi / (2.0 - phi))
    an, ai = PI * rn * rn, g.n * PI * rin * rin
    ca = cd * an
    k = (1.0 / (ca * ca) + XI / (ai * ai)) / (2.0 * q.rho)
    s = sqrt(1.0 - phi)
    t, s1 = 2.0 * cd * aeq, 1.0 + s
    tn = t / sqrt(max(s1 * s1 - t * t, 1e-9))
    Swirl(k * mdot * mdot, k, s * rn, rn * (1.0 - s), atan(tn) * (180.0 / PI), tn, mdot / (q.rho * phi * an))
end

function smd(l::Liquid, s::Swirl)
    tc = s.film * cos(s.half * (PI / 180.0))
    4.52 * (l.sigma * l.mu * l.mu / (RHO_G * s.dp * s.dp))^0.25 * tc^0.25 +
        0.39 * (l.sigma * l.rho / (RHO_G * s.dp))^0.25 * tc^0.75
end

function tolerance_error(mdot, l::Liquid, g::Geo)
    total = 0.0
    for (a, b, c) in ((TOL, 0.0, 0.0), (0.0, TOL, 0.0), (0.0, 0.0, TOL))
        hi = swirler(mdot, l, Geo(g.dn + a, g.din + b, g.n, g.arm + c)).k
        lo = swirler(mdot, l, Geo(g.dn - a, g.din - b, g.n, g.arm - c)).k
        e = 0.25 * log(hi / lo)
        total += e * e
    end
    sqrt(total)
end

"Returns objectives, constraints (feasible when <= 0) and the total violation of column i."
function evaluate(X, i)
    n = X[1, i]
    a = Geo(X[2, i] * 1e-3, X[3, i] * 1e-3, X[4, i], X[5, i] * 1e-3)
    b = Geo(X[6, i] * 1e-3, X[7, i] * 1e-3, X[8, i], X[9, i] * 1e-3)
    mo, mf = MDOT_OX / n, MDOT_FU / n
    o, q = swirler(mo, OX, a), swirler(mf, FU, b)
    post = a.dn / 2.0 + POST_WALL
    rso, rsf = a.arm + a.din / 2.0, b.arm + b.din / 2.0
    hit = max(q.r_core - a.dn / 2.0, 0.0) / o.tan
    recess = ceil((hit + MARGIN) * 1e4 - 1e-9) / 1e4
    half = atan((mo * o.u * o.tan + mf * q.u * q.tan) / (mo * o.u + mf * q.u)) * (180.0 / PI)
    face = PACK[round(Int, n)] * (2.0 * max(rso, rsf) + 2.0 * BODY_WALL)
    vo, vf = mo / OX.rho, mf / FU.rho
    d32 = (vo + vf) / (vo / smd(OX, o) + vf / smd(FU, q))
    err = hypot(tolerance_error(mo, OX, a), tolerance_error(mf, FU, b))
    g = (DP_MIN - o.dp / PC, DP_MIN - q.dp / PC, o.dp / PC - DP_MAX, q.dp / PC - DP_MAX,
         (HALF_MIN - half) / 45.0, (half - HALF_MAX) / 45.0, (post + CORE_GAP - q.r_core) / post,
         (a.dn / 2.0 - rso) / rso, (b.dn / 2.0 - rsf) / rsf, (post + CORE_GAP - (rsf - b.din)) / post,
         a.n * a.din / (2.0 * PI * rso) - 0.6, b.n * b.din / (2.0 * PI * rsf) - 0.6,
         face / (DC - 2e-3) - 1.0, recess / b.dn - 1.0,
         a.arm / (a.dn / 2.0) / ARM_MAX - 1.0, b.arm / (b.dn / 2.0) / ARM_MAX - 1.0)
    g = map(v -> !isfinite(v) ? 1e3 : abs(v) < 1e-9 ? 0.0 : v, g)
    f = map(v -> isfinite(v) ? v : 1e6, (d32 * 1e6, max(o.dp, q.dp) / 1e5, err * 100.0))
    cv = 0.0
    for v in g; cv += max(v, 0.0); end
    f, g, cv
end

# ---------------------------------------------------------------- NSGA-II
mutable struct Rng; a::UInt64; b::UInt64; c::UInt64; d::UInt64; end   # xoshiro256++
function Rng(seed::Integer)
    s = UInt64(seed)
    function mix()                                                    # splitmix64
        s += 0x9E3779B97F4A7C15
        z = s
        z = (z ⊻ (z >> 30)) * 0xBF58476D1CE4E5B9
        z = (z ⊻ (z >> 27)) * 0x94D049BB133111EB
        z ⊻ (z >> 31)
    end
    Rng(mix(), mix(), mix(), mix())
end
function next!(r::Rng)
    out = bitrotate(r.a + r.d, 23) + r.a
    t = r.b << 17
    r.c ⊻= r.a; r.d ⊻= r.b; r.b ⊻= r.c; r.a ⊻= r.d; r.c ⊻= t
    r.d = bitrotate(r.d, 45)
    out
end
rnd!(r::Rng) = Float64(next!(r) >> 11) / 9007199254740992.0
below!(r::Rng, n) = unsafe_trunc(Int, rnd!(r) * n) + 1

function snap!(X, i)
    for k in 1:NV
        X[k, i] = clamp(LO[k] + round((X[k, i] - LO[k]) / STEP[k]) * STEP[k], LO[k], HI[k])
    end
end
"Grid index as one integer, in lexicographic order."
function key_of(X, i)
    key = 0
    for k in 1:NV
        key = key * (unsafe_trunc(Int, round((HI[k] - LO[k]) / STEP[k])) + 1) + unsafe_trunc(Int, round((X[k, i] - LO[k]) / STEP[k]))
    end
    key
end

struct Pop
    x::Matrix{Float64}; f::Vector{NTuple{3,Float64}}; cv::Vector{Float64}; rank::Vector{Int32}; crowd::Vector{Float64}
end
Pop(n) = Pop(zeros(NV, n), fill((0.0, 0.0, 0.0), n), zeros(n), zeros(Int32, n), zeros(n))

struct Work
    beats::Matrix{Int32}; nb::Vector{Int32}; count::Vector{Int32}
    front::Vector{Int32}; next::Vector{Int32}; idx::Vector{Int32}; key::Vector{Int}; tmp::Vector{Int32}
end
Work(n) = Work(zeros(Int32, n, n), zeros(Int32, n), zeros(Int32, n), Int32[], Int32[], Int32[], zeros(Int, n), Int32[])

function dominates(p::Pop, i, j)
    if p.cv[i] <= 0.0 && p.cv[j] <= 0.0
        a, b = p.f[i], p.f[j]
        a[1] <= b[1] && a[2] <= b[2] && a[3] <= b[3] && (a[1] < b[1] || a[2] < b[2] || a[3] < b[3])
    else
        p.cv[i] < p.cv[j]
    end
end

"Sets rank and crowding distance of the first n members."
function rank_and_crowd!(p::Pop, n, w::Work)
    (; beats, nb, count, front, next, idx) = w
    fill!(nb, 0); fill!(count, 0)
    for i in 1:n, j in i+1:n
        if dominates(p, i, j)
            nb[i] += 1; beats[nb[i], i] = j; count[j] += 1
        elseif dominates(p, j, i)
            nb[j] += 1; beats[nb[j], j] = i; count[i] += 1
        end
    end
    empty!(front)
    for i in 1:n; count[i] == 0 && push!(front, i); end
    level = 0
    while !isempty(front)
        for i in front; p.rank[i] = level; p.crowd[i] = 0.0; end
        resize!(idx, length(front)); copyto!(idx, front)
        for m in 1:3
            let f = p.f
                sort!(idx; alg = MergeSort, by = i -> f[i][m], scratch = w.tmp)
            end
            a, b = idx[1], idx[end]
            span = p.f[b][m] - p.f[a][m]
            p.crowd[a] = p.crowd[b] = Inf
            if span > 0.0
                for k in 2:length(idx)-1
                    p.crowd[idx[k]] += (p.f[idx[k+1]][m] - p.f[idx[k-1]][m]) / span
                end
            end
        end
        empty!(next)
        for i in front, k in 1:nb[i]
            j = beats[k, i]
            count[j] -= 1
            count[j] == 0 && push!(next, j)
        end
        resize!(front, length(next)); copyto!(front, next)
        level += 1
    end
end

function children!(X, a, b, c0, r::Rng)
    for k in 1:NV; X[k, c0] = X[k, a]; X[k, c0+1] = X[k, b]; end
    if rnd!(r) <= 0.9
        for k in 1:NV
            rnd!(r) > 0.5 && continue
            u = rnd!(r)
            beta = (u <= 0.5 ? 2.0 * u : 1.0 / (2.0 * (1.0 - u)))^(1.0 / 16.0)
            pa, pb = X[k, a], X[k, b]
            X[k, c0] = 0.5 * ((1.0 + beta) * pa + (1.0 - beta) * pb)
            X[k, c0+1] = 0.5 * ((1.0 - beta) * pa + (1.0 + beta) * pb)
        end
    end
    for c in (c0, c0 + 1)
        for k in 1:NV
            if rnd!(r) < 1.0 / NV
                u = rnd!(r)
                d = (u < 0.5 ? (2.0 * u)^(1.0 / 21.0) - 1.0 : 1.0 - (2.0 * (1.0 - u))^(1.0 / 21.0)) * (HI[k] - LO[k])
                X[k, c] += copysign(max(abs(d), STEP[k]), d)
            end
        end
        snap!(X, c)
        if rnd!(r) < 0.15
            new = clamp(X[1, c] + (-2.0, -1.0, 1.0, 2.0)[below!(r, 4)], LO[1], HI[1])
            scale = sqrt(X[1, c] / new)
            X[1, c] = new
            for i in LENGTHS; X[i, c] *= scale; end
            snap!(X, c)
        end
    end
end

"Sort by key, drop duplicates, return the number kept."
function unique_by_key!(out::Pop, p::Pop, n, w::Work)
    (; key, idx) = w
    for i in 1:n; key[i] = key_of(p.x, i); end
    resize!(idx, n); idx .= 1:n
    sort!(idx; alg = MergeSort, by = i -> key[i], scratch = w.tmp)
    m = 0
    for k in 1:n
        i = idx[k]
        k > 1 && key[i] == key[idx[k-1]] && continue
        m += 1
        for j in 1:NV; out.x[j, m] = p.x[j, i]; end
        out.f[m] = p.f[i]
        out.cv[m] = p.cv[i]
    end
    m
end

function store!(p::Pop, i)
    p.f[i], _, p.cv[i] = evaluate(p.x, i)
end

function search(n, gen, seed)
    r, w = Rng(seed), Work(2n)
    p, all, uniq = Pop(n), Pop(2n), Pop(2n)
    ph1 = ph2 = ph3 = 0.0
    for i in 1:n
        for k in 1:NV; p.x[k, i] = LO[k] + rnd!(r) * (HI[k] - LO[k]); end
        snap!(p.x, i)
        store!(p, i)
    end
    rank_and_crowd!(p, n, w)
    function pick()
        i = below!(r, n); j = below!(r, n)
        (p.rank[i] < p.rank[j] || (p.rank[i] == p.rank[j] && p.crowd[i] > p.crowd[j])) ? i : j
    end
    for _ in 1:gen
        t0 = time_ns()
        copyto!(all.x, p.x); copyto!(all.f, p.f); copyto!(all.cv, p.cv)
        for k in 1:2:n
            a = pick(); b = pick()
            children!(all.x, a, b, n + k, r)
        end
        t1 = time_ns()
        for i in n+1:2n; store!(all, i); end
        t2 = time_ns()
        m = unique_by_key!(uniq, all, 2n, w)
        rank_and_crowd!(uniq, m, w)
        idx = w.idx
        resize!(idx, m); idx .= 1:m
        let rank = uniq.rank, crowd = uniq.crowd
            sort!(idx; alg = MergeSort, scratch = w.tmp,
                  lt = (a, b) -> rank[a] != rank[b] ? rank[a] < rank[b] : crowd[a] > crowd[b])
        end
        for i in 1:n
            j = idx[i]
            for k in 1:NV; p.x[k, i] = uniq.x[k, j]; end
            p.f[i] = uniq.f[j]; p.cv[i] = uniq.cv[j]; p.rank[i] = uniq.rank[j]; p.crowd[i] = uniq.crowd[j]
        end
        t3 = time_ns()
        ph1 += (t1 - t0) / 1e9; ph2 += (t2 - t1) / 1e9; ph3 += (t3 - t2) / 1e9
    end
    keep = [i for i in 1:n if p.rank[i] == 0 && p.cv[i] <= 0.0]
    p.x[:, keep], p.f[keep], (ph1, ph2, ph3)
end

"Independent restarts, merged into one front."
function nsga2(n, gen, restarts, threads, seed)
    runs = Vector{Tuple{Matrix{Float64},Vector{NTuple{3,Float64}},NTuple{3,Float64}}}(undef, restarts)
    for batch in Iterators.partition(1:restarts, threads)
        @sync for k in batch
            Threads.@spawn runs[k] = search(n, gen, seed + 1000 * (k - 1))
        end
    end
    X, F = reduce(hcat, first.(runs)), reduce(vcat, getindex.(runs, 2))
    n = size(X, 2)
    all, u, w = Pop(X, F, zeros(n), zeros(Int32, n), zeros(n)), Pop(n), Work(n)
    m = unique_by_key!(u, all, n, w)
    rank_and_crowd!(u, m, w)
    best = [i for i in 1:m if u.rank[i] == 0]
    sort!(best; alg = MergeSort, by = i -> u.f[i][1])
    u.x[:, best], u.f[best], reduce((a, b) -> a .+ b, last.(runs))
end

row(h, v) = join(h, (@sprintf("%.17g", x) for x in v), ",")

function main(a)
    if length(a) == 8 && a[1] == "run"
        n, gen, restarts, threads, seed, reps = parse.(Int, a[2:7])
        local X, F
        for _ in 1:reps
            t0 = time_ns()
            X, F, ph = nsga2(n, gen, restarts, threads, seed)
            @printf("time %.6f %.6f %.6f %.6f\n", (time_ns() - t0) / 1e9, ph...)
            flush(stdout)
        end
        open(a[8], "w") do h
            for i in axes(X, 2); row(h, (X[:, i]..., F[i]...)); println(h); end
        end
    elseif length(a) == 3 && a[1] == "eval"
        rows = [parse.(Float64, split(l, ',')) for l in eachline(a[2])]
        X = reduce(hcat, rows)
        open(a[3], "w") do h
            for i in axes(X, 2)
                f, g, _ = evaluate(X, i)
                row(h, (f..., g...)); println(h)
            end
        end
    else
        error("usage: run POP GEN RESTARTS THREADS SEED REPEATS out.csv | eval in.csv out.csv")
    end
end
end
Injector.main(ARGS)
