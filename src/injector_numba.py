#!/usr/bin/env python3
"""NSGA-II swirl-coaxial injector optimizer, Python compiled with Numba.

Same algorithm and random stream as the C++, Rust and Julia versions.
  python injector_numba.py run POP GEN RESTARTS THREADS SEED REPEATS front.csv
  python injector_numba.py eval genes.csv out.csv
The first repeat includes just-in-time compilation.
"""
import ctypes
import math
import sys
import time
from collections import namedtuple

import numpy as np
from numba import njit, prange, set_num_threads

NV, NG = 9, 16
# ---------------------------------------------------------------- inputs
Liquid = namedtuple("Liquid", "rho mu sigma")
OX = Liquid(1134.0, 1.87e-4, 0.0127)   # LOX
FU = Liquid(806.0, 1.60e-3, 0.0235)    # RP-1
PI, SQRT2 = math.pi, math.sqrt(2.0)
PC = 5.0 * 1e5 + 1.01325e5
MDOT, OF = 0.150, 2.3
MDOT_OX, MDOT_FU = MDOT * OF / (1.0 + OF), MDOT / (1.0 + OF)
RHO_G = PC * 22.5 / (8314.46 * 3300.0)
DC = math.sqrt(4.0 * MDOT * 1680.0 / PC / PI) * math.sqrt(7.0)
DP_MIN, DP_MAX, HALF_MIN, HALF_MAX = 0.20, 0.60, 30.0, 50.0
POST_WALL, CORE_GAP, BODY_WALL, MARGIN = 0.6e-3, 0.3e-3, 1.5e-3, 0.5e-3
ARM_MAX, XI, TOL = 3.0, 0.5, 0.03e-3
LO = np.array([1.0, 1.0, 0.5, 3.0, 0.5, 3.0, 0.5, 3.0, 1.0])
HI = np.array([12.0, 8.0, 3.0, 6.0, 8.0, 16.0, 3.0, 6.0, 10.0])
STEP = np.array([1.0, 0.05, 0.05, 1.0, 0.05, 0.05, 0.05, 1.0, 0.05])
LENGTHS = (1, 2, 4, 5, 6, 8)
PACK = (1.0, 2.0, 2.1547, 2.4142, 2.7013, 3.0, 3.0, 3.3048, 3.6131, 3.8130, 3.9238, 4.0296)

# CPU clock callable from compiled code; used for the phase times of one-thread runs
clock = (ctypes.cdll.msvcrt if sys.platform == "win32" else ctypes.CDLL(None)).clock
clock.restype, clock.argtypes, TICKS = ctypes.c_long, [], 1e3 if sys.platform == "win32" else 1e6


# ---------------------------------------------------------------- physics
@njit
def fill_from_a(a):
    y = 1.0
    for _ in range(60):
        step = (y * y * (a * y + SQRT2) - SQRT2) / (y * (3.0 * a * y + 2.0 * SQRT2))
        y -= step
        if abs(step) < 1e-14:
            break
    return y * y


@njit
def swirler(mdot, q, dn, din, n, arm):
    """Returns dp, k, core radius, film, half-angle, its tangent, axial velocity."""
    rn, rin = dn / 2.0, din / 2.0
    re = 4.0 * mdot / (PI * q.mu * math.sqrt(n) * din)
    lam = 0.3164 / math.sqrt(math.sqrt(re))
    aeq = arm * rn / (n * rin * rin + 0.5 * lam * arm * max(arm - rn, 0.0))
    phi = fill_from_a(aeq)
    cd = phi * math.sqrt(phi / (2.0 - phi))
    an, ai = PI * rn * rn, n * PI * rin * rin
    ca = cd * an
    k = (1.0 / (ca * ca) + XI / (ai * ai)) / (2.0 * q.rho)
    s = math.sqrt(1.0 - phi)
    t, s1 = 2.0 * cd * aeq, 1.0 + s
    tan = t / math.sqrt(max(s1 * s1 - t * t, 1e-9))
    return (k * mdot * mdot, k, s * rn, rn * (1.0 - s), math.atan(tan) * (180.0 / PI), tan,
            mdot / (q.rho * phi * an))


@njit
def smd(q, dp, film, half):
    tc = film * math.cos(half * (PI / 180.0))
    return (4.52 * (q.sigma * q.mu * q.mu / (RHO_G * dp * dp)) ** 0.25 * tc ** 0.25
            + 0.39 * (q.sigma * q.rho / (RHO_G * dp)) ** 0.25 * tc ** 0.75)


@njit
def tolerance_error(mdot, q, dn, din, n, arm):
    total = 0.0
    for a, b, c in ((TOL, 0.0, 0.0), (0.0, TOL, 0.0), (0.0, 0.0, TOL)):
        hi = swirler(mdot, q, dn + a, din + b, n, arm + c)[1]
        lo = swirler(mdot, q, dn - a, din - b, n, arm - c)[1]
        e = 0.25 * math.log(hi / lo)
        total += e * e
    return math.sqrt(total)


@njit
def evaluate(x, f, g):
    """Fills objectives f and constraints g (feasible when <= 0); returns total violation."""
    adn, adin, an, aarm = x[1] * 1e-3, x[2] * 1e-3, x[3], x[4] * 1e-3
    bdn, bdin, bn, barm = x[5] * 1e-3, x[6] * 1e-3, x[7], x[8] * 1e-3
    mo, mf = MDOT_OX / x[0], MDOT_FU / x[0]
    odp, _, _, ofilm, ohalf, otan, ou = swirler(mo, OX, adn, adin, an, aarm)
    qdp, _, qcore, qfilm, qhalf, qtan, qu = swirler(mf, FU, bdn, bdin, bn, barm)
    post = adn / 2.0 + POST_WALL
    rso, rsf = aarm + adin / 2.0, barm + bdin / 2.0
    hit = max(qcore - adn / 2.0, 0.0) / otan
    recess = math.ceil((hit + MARGIN) * 1e4 - 1e-9) / 1e4
    half = math.atan((mo * ou * otan + mf * qu * qtan) / (mo * ou + mf * qu)) * (180.0 / PI)
    face = PACK[int(np.rint(x[0])) - 1] * (2.0 * max(rso, rsf) + 2.0 * BODY_WALL)
    vo, vf = mo / OX.rho, mf / FU.rho
    d32 = (vo + vf) / (vo / smd(OX, odp, ofilm, ohalf) + vf / smd(FU, qdp, qfilm, qhalf))
    err = math.hypot(tolerance_error(mo, OX, adn, adin, an, aarm), tolerance_error(mf, FU, bdn, bdin, bn, barm))
    g[0], g[1] = DP_MIN - odp / PC, DP_MIN - qdp / PC
    g[2], g[3] = odp / PC - DP_MAX, qdp / PC - DP_MAX
    g[4], g[5] = (HALF_MIN - half) / 45.0, (half - HALF_MAX) / 45.0
    g[6] = (post + CORE_GAP - qcore) / post
    g[7], g[8] = (adn / 2.0 - rso) / rso, (bdn / 2.0 - rsf) / rsf
    g[9] = (post + CORE_GAP - (rsf - bdin)) / post
    g[10], g[11] = an * adin / (2.0 * PI * rso) - 0.6, bn * bdin / (2.0 * PI * rsf) - 0.6
    g[12], g[13] = face / (DC - 2e-3) - 1.0, recess / bdn - 1.0
    g[14], g[15] = aarm / (adn / 2.0) / ARM_MAX - 1.0, barm / (bdn / 2.0) / ARM_MAX - 1.0
    f[0], f[1], f[2] = d32 * 1e6, max(odp, qdp) / 1e5, err * 100.0
    cv = 0.0
    for i in range(NG):
        if not math.isfinite(g[i]):
            g[i] = 1e3
        elif abs(g[i]) < 1e-9:
            g[i] = 0.0
        cv += max(g[i], 0.0)
    for i in range(3):
        if not math.isfinite(f[i]):
            f[i] = 1e6
    return cv


# ---------------------------------------------------------------- NSGA-II
@njit
def seed_rng(seed):
    """splitmix64 state for xoshiro256++"""
    s, v = np.empty(4, np.uint64), np.uint64(seed)
    for i in range(4):
        v += np.uint64(0x9E3779B97F4A7C15)
        z = v
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        s[i] = z ^ (z >> np.uint64(31))
    return s


@njit
def rotl(x, k):
    return (x << np.uint64(k)) | (x >> np.uint64(64 - k))


@njit
def rnd(s):
    out = rotl(s[0] + s[3], 23) + s[0]
    t = s[1] << np.uint64(17)
    s[2] ^= s[0]
    s[3] ^= s[1]
    s[1] ^= s[2]
    s[0] ^= s[3]
    s[2] ^= t
    s[3] = rotl(s[3], 45)
    return float(out >> np.uint64(11)) / 9007199254740992.0


@njit
def below(s, n):
    return int(rnd(s) * n)


@njit
def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


@njit
def snap(x):
    for k in range(NV):
        x[k] = clamp(LO[k] + np.rint((x[k] - LO[k]) / STEP[k]) * STEP[k], LO[k], HI[k])


@njit
def key_of(x):
    """Grid index as one integer, in lexicographic order."""
    key = 0
    for k in range(NV):
        key = key * (int(np.rint((HI[k] - LO[k]) / STEP[k])) + 1) + int(np.rint((x[k] - LO[k]) / STEP[k]))
    return key


@njit
def dominates(F, cv, i, j):
    if cv[i] <= 0.0 and cv[j] <= 0.0:
        a0, a1, a2, b0, b1, b2 = F[i, 0], F[i, 1], F[i, 2], F[j, 0], F[j, 1], F[j, 2]
        return a0 <= b0 and a1 <= b1 and a2 <= b2 and (a0 < b0 or a1 < b1 or a2 < b2)
    return cv[i] < cv[j]


@njit
def rank_and_crowd(F, cv, n, rank, crowd, beats):
    nb, count = np.zeros(n, np.int32), np.zeros(n, np.int32)
    for i in range(n):
        for j in range(i + 1, n):
            if dominates(F, cv, i, j):
                beats[i, nb[i]] = j
                nb[i] += 1
                count[j] += 1
            elif dominates(F, cv, j, i):
                beats[j, nb[j]] = i
                nb[j] += 1
                count[i] += 1
    front, follow = np.empty(n, np.int32), np.empty(n, np.int32)
    size = 0
    for i in range(n):
        if count[i] == 0:
            front[size] = i
            size += 1
    level = 0
    while size > 0:
        idx = front[:size].copy()
        for i in idx:
            rank[i] = level
            crowd[i] = 0.0
        for m in range(3):
            v = np.empty(size)
            for k in range(size):
                v[k] = F[idx[k], m]
            idx = idx[np.argsort(v, kind="mergesort")]
            a, b = idx[0], idx[-1]
            span = F[b, m] - F[a, m]
            crowd[a] = crowd[b] = np.inf
            if span > 0.0:
                for k in range(1, size - 1):
                    crowd[idx[k]] += (F[idx[k + 1], m] - F[idx[k - 1], m]) / span
        new = 0
        for q in range(size):
            i = front[q]
            for k in range(nb[i]):
                j = beats[i, k]
                count[j] -= 1
                if count[j] == 0:
                    follow[new] = j
                    new += 1
        front, follow, size = follow, front, new
        level += 1


@njit
def children(a, b, c0, c1, s):
    for k in range(NV):
        c0[k], c1[k] = a[k], b[k]
    if rnd(s) <= 0.9:
        for k in range(NV):
            if rnd(s) > 0.5:
                continue
            u = rnd(s)
            beta = (2.0 * u if u <= 0.5 else 1.0 / (2.0 * (1.0 - u))) ** (1.0 / 16.0)
            c0[k] = 0.5 * ((1.0 + beta) * a[k] + (1.0 - beta) * b[k])
            c1[k] = 0.5 * ((1.0 - beta) * a[k] + (1.0 + beta) * b[k])
    for c in (c0, c1):
        for k in range(NV):
            if rnd(s) < 1.0 / NV:
                u = rnd(s)
                d = ((2.0 * u) ** (1.0 / 21.0) - 1.0 if u < 0.5
                     else 1.0 - (2.0 * (1.0 - u)) ** (1.0 / 21.0)) * (HI[k] - LO[k])
                c[k] += math.copysign(max(abs(d), STEP[k]), d)
        snap(c)
        if rnd(s) < 0.15:
            new = clamp(c[0] + (-2.0, -1.0, 1.0, 2.0)[below(s, 4)], LO[0], HI[0])
            scale = math.sqrt(c[0] / new)
            c[0] = new
            for i in LENGTHS:
                c[i] *= scale
            snap(c)


@njit
def unique_by_key(X, F, cv, n, Xo, Fo, cvo):
    """Sort by key, drop duplicates, return the number kept."""
    key = np.empty(n, np.int64)
    for i in range(n):
        key[i] = key_of(X[i])
    idx = np.argsort(key, kind="mergesort")
    m = 0
    for k in range(n):
        i = idx[k]
        if k > 0 and key[i] == key[idx[k - 1]]:
            continue
        for j in range(NV):
            Xo[m, j] = X[i, j]
        for j in range(3):
            Fo[m, j] = F[i, j]
        cvo[m] = cv[i]
        m += 1
    return m


@njit
def pick(rank, crowd, n, s):
    i = below(s, n)
    j = below(s, n)
    return i if rank[i] < rank[j] or (rank[i] == rank[j] and crowd[i] > crowd[j]) else j


@njit
def search(n, gen, seed, Xout, Fout, phase):
    """One restart. Writes feasible rank-0 designs to Xout, Fout and returns their number."""
    s, g, beats = seed_rng(seed), np.empty(NG), np.empty((2 * n, 2 * n), np.int32)
    X, F, cv = np.empty((2 * n, NV)), np.empty((2 * n, 3)), np.empty(2 * n)
    U, V, uv = np.empty((2 * n, NV)), np.empty((2 * n, 3)), np.empty(2 * n)
    rank, crowd = np.empty(n, np.int32), np.empty(n)
    rk, cr = np.empty(2 * n, np.int32), np.empty(2 * n)
    for i in range(n):
        for k in range(NV):
            X[i, k] = LO[k] + rnd(s) * (HI[k] - LO[k])
        snap(X[i])
        cv[i] = evaluate(X[i], F[i], g)
    rank_and_crowd(F, cv, n, rank, crowd, beats)
    for _ in range(gen):
        t0 = clock()
        for k in range(0, n, 2):
            a = pick(rank, crowd, n, s)
            b = pick(rank, crowd, n, s)
            children(X[a], X[b], X[n + k], X[n + k + 1], s)
        t1 = clock()
        for i in range(n, 2 * n):
            cv[i] = evaluate(X[i], F[i], g)
        t2 = clock()
        m = unique_by_key(X, F, cv, 2 * n, U, V, uv)
        rank_and_crowd(V, uv, m, rk, cr, beats)
        idx = np.argsort(-cr[:m], kind="mergesort")
        idx = idx[np.argsort(rk[idx], kind="mergesort")]
        for i in range(n):
            j = idx[i]
            for k in range(NV):
                X[i, k] = U[j, k]
            for k in range(3):
                F[i, k] = V[j, k]
            cv[i], rank[i], crowd[i] = uv[j], rk[j], cr[j]
        t3 = clock()
        phase[0] += (t1 - t0) / TICKS
        phase[1] += (t2 - t1) / TICKS
        phase[2] += (t3 - t2) / TICKS
    m = 0
    for i in range(n):
        if rank[i] == 0 and cv[i] <= 0.0:
            Xout[m], Fout[m] = X[i], F[i]
            m += 1
    return m


@njit(parallel=True)
def batch(n, gen, first, count, seed, Xs, Fs, ms, phase):
    for k in prange(first, first + count):
        ms[k] = search(n, gen, seed + 1000 * k, Xs[k], Fs[k], phase[k])


@njit
def merge(X, F):
    n = len(X)
    U, V, uv = np.empty((n, NV)), np.empty((n, 3)), np.empty(n)
    m = unique_by_key(X, F, np.zeros(n), n, U, V, uv)
    rank, crowd = np.empty(m, np.int32), np.empty(m)
    rank_and_crowd(V, uv, m, rank, crowd, np.empty((m, m), np.int32))
    keep = np.flatnonzero(rank == 0)
    keep = keep[np.argsort(V[keep, 0], kind="mergesort")]
    return U[keep], V[keep]


def nsga2(n, gen, restarts, threads, seed):
    """Independent restarts, merged into one front."""
    Xs, Fs = np.empty((restarts, n, NV)), np.empty((restarts, n, 3))
    ms, phase = np.zeros(restarts, np.int64), np.zeros((restarts, 3))
    if threads == 1:
        for k in range(restarts):
            ms[k] = search(n, gen, seed + 1000 * k, Xs[k], Fs[k], phase[k])
    else:
        set_num_threads(threads)
        for b in range(0, restarts, threads):
            batch(n, gen, b, min(threads, restarts - b), seed, Xs, Fs, ms, phase)
    X = np.vstack([Xs[k, :ms[k]] for k in range(restarts)])
    F = np.vstack([Fs[k, :ms[k]] for k in range(restarts)])
    return (*merge(X, F), phase.sum(0))


def main(a):
    if len(a) == 8 and a[0] == "run":
        n, gen, restarts, threads, seed, reps = map(int, a[1:7])
        for _ in range(reps):
            t0 = time.perf_counter()
            X, F, ph = nsga2(n, gen, restarts, threads, seed)
            print("time %.6f %.6f %.6f %.6f" % (time.perf_counter() - t0, *ph), flush=True)
        np.savetxt(a[7], np.hstack([X, F]), delimiter=",", fmt="%.17g")
    elif len(a) == 3 and a[0] == "eval":
        X = np.loadtxt(a[1], delimiter=",", ndmin=2)
        F, G = np.empty((len(X), 3)), np.empty((len(X), NG))
        for i in range(len(X)):
            evaluate(X[i], F[i], G[i])
        np.savetxt(a[2], np.hstack([F, G]), delimiter=",", fmt="%.17g")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
