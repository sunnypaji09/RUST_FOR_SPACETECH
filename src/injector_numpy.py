#!/usr/bin/env python3
"""NSGA-II swirl-coaxial injector optimizer, Python with NumPy arrays.

Same physics and algorithm as the compiled versions, written as whole-population array
operations. It draws its random numbers in blocks, so its searches differ in detail.
  python injector_numpy.py run POP GEN RESTARTS PROCESSES SEED REPEATS front.csv
  python injector_numpy.py eval genes.csv out.csv
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

P_ATM = 1.01325e5  # Pa


@dataclass
class Liquid:
    name: str
    rho: float    # kg/m3
    mu: float     # Pa.s
    sigma: float  # N/m
    pv: float     # Pa, vapour pressure at the feed temperature


LIQUIDS = {
    "LOX":     Liquid("LOX, 92 K",       1134.0, 1.87e-4, 0.0127, 1.22e5),
    "RP-1":    Liquid("RP-1, 298 K",      806.0, 1.60e-3, 0.0235, 5.0e2),
    "Ethanol": Liquid("Ethanol, 298 K",   786.0, 1.09e-3, 0.0219, 7.8e3),
    "Water":   Liquid("Water, 298 K",     997.0, 8.93e-4, 0.0721, 3.2e3),
}

# Gas values are rounded estimates near 6 bar(a). Replace them with your CEA output.
# They only set the gas density (SMD) and the default chamber diameter.
PROPELLANTS = {
    #               ox     fuel       O/F  Tgas[K] M[g/mol] c*[m/s] (delivered)
    "LOX/RP-1":    ("LOX", "RP-1",    2.3, 3300.0, 22.5, 1680.0),
    "LOX/Ethanol": ("LOX", "Ethanol", 1.4, 3100.0, 22.5, 1620.0),
}


@dataclass
class Config:
    propellants: str = "LOX/RP-1"
    mdot: float = 0.150              # kg/s, total ox + fuel
    pc_barg: float = 5.0
    of: float = None                 # None = preset value
    # design rules
    dp_min_frac: float = 0.20        # dP / Pc(abs), chug margin
    dp_max_frac: float = 0.60        # dP / Pc(abs), feed-pressure budget
    half_angle_min: float = 30.0     # deg, merged spray
    half_angle_max: float = 50.0     # deg
    post_wall: float = 0.6e-3        # m, ox post wall thickness
    core_gap: float = 0.3e-3         # m, gap between ox post and fuel film
    body_wall: float = 1.5e-3        # m, metal around each element
    impinge_margin: float = 0.5e-3   # m, recess beyond the sheet contact point
    arm_ratio_max: float = 3.0       # swirl arm / nozzle radius; keeps chambers compact
    xi_inlet: float = 0.5            # inlet-hole loss coefficient
    tol: float = 0.03e-3             # m, +/- tolerance on diameters and swirl arm
    # chamber
    contraction: float = 7.0
    dc: float = None                 # m, None = from c* and contraction ratio
    # optimiser
    pop: int = 200
    gen: int = 300
    seed: int = 1
    restarts: int = 3
    # weights for picking one design from the front: SMD, dP, tolerance
    weights: tuple = (0.4, 0.3, 0.3)

    def setup(self):
        ox, fu, of0, tg, mw, cstar = PROPELLANTS[self.propellants]
        self.ox, self.fu = LIQUIDS[ox], LIQUIDS[fu]
        self.of = of0 if self.of is None else self.of
        self.pc = self.pc_barg * 1e5 + P_ATM
        self.mdot_ox = self.mdot * self.of / (1 + self.of)
        self.mdot_fu = self.mdot / (1 + self.of)
        self.rho_gas = self.pc * mw / (8314.46 * tg)
        self.d_throat = np.sqrt(4 * self.mdot * cstar / self.pc / np.pi)
        if self.dc is None:
            self.dc = self.d_throat * np.sqrt(self.contraction)
        for liq in (self.ox, self.fu):
            if liq.pv > self.pc:
                raise ValueError(f"{liq.name} would flash: vapour pressure is above Pc")
        return self


# ----------------------------------------------------------------------------
# 2. SWIRL ELEMENT PHYSICS (vectorised, SI units)
# ----------------------------------------------------------------------------
def fill_from_A(A):
    """Filling coefficient phi from A = sqrt(2)(1-phi)/phi^1.5: Newton on y = sqrt(phi)."""
    A, r2 = np.asarray(A, float), np.sqrt(2)
    y = np.ones(A.shape)
    for _ in range(60):
        step = (y * y * (A * y + r2) - r2) / (y * (3 * A * y + 2 * r2))
        y = y - step
        if np.max(np.abs(step)) < 1e-14:
            break
    return y * y


def swirler(mdot, liq, dn, din, n_in, arm, xi):
    """One swirler passing `mdot`.

    dn nozzle dia, din tangential-hole dia, n_in hole count,
    arm = distance from the axis to the hole centreline.
    """
    rn, rin = dn / 2, din / 2
    re = 4 * mdot / (np.pi * liq.mu * np.sqrt(n_in) * din)
    lam = 0.3164 / re**0.25
    A = arm * rn / (n_in * rin**2)
    # Kliachko: wall friction lowers the effective swirl number
    Aeq = arm * rn / (n_in * rin**2 + 0.5 * lam * arm * np.maximum(arm - rn, 0.0))
    phi = fill_from_A(Aeq)
    cd = phi * np.sqrt(phi / (2 - phi))
    area_n, area_in = np.pi * rn**2, n_in * np.pi * rin**2
    # dP = k * mdot^2
    k = (1 / (cd * area_n) ** 2 + xi / area_in**2) / (2 * liq.rho)
    s = np.sqrt(1 - phi)                       # gas-core radius / nozzle radius
    t = 2 * cd * Aeq
    tan_a = t / np.sqrt(np.maximum((1 + s) ** 2 - t**2, 1e-9))
    u = mdot / (liq.rho * phi * area_n)        # axial film velocity
    return dict(dp=k * mdot**2, k=k, cd=cd, A=A, Aeq=Aeq, phi=phi, re=re,
                r_core=s * rn, film=rn * (1 - s), half=np.degrees(np.arctan(tan_a)),
                tan=tan_a, u=u, v_in=mdot / (liq.rho * area_in))


def smd_wang_lefebvre(liq, dp, film, half_deg, rho_gas):
    tc = film * np.cos(np.radians(half_deg))
    return (4.52 * (liq.sigma * liq.mu**2 / (rho_gas * dp**2)) ** 0.25 * tc**0.25
            + 0.39 * (liq.sigma * liq.rho / (rho_gas * dp)) ** 0.25 * tc**0.75)


def tolerance_error(mdot, liq, dn, din, n_in, arm, xi, tol):
    """Relative flow error at fixed dP, RSS over dn, din and arm, each +/- tol."""
    total = 0.0
    for d in ((tol, 0, 0), (0, tol, 0), (0, 0, tol)):
        hi = swirler(mdot, liq, dn + d[0], din + d[1], n_in, arm + d[2], xi)["k"]
        lo = swirler(mdot, liq, dn - d[0], din - d[1], n_in, arm - d[2], xi)["k"]
        total = total + (0.25 * np.log(hi / lo)) ** 2   # mdot ~ k^-0.5, half-range
    return np.sqrt(total)


# ----------------------------------------------------------------------------
# 3. DESIGN VARIABLES, OBJECTIVES, CONSTRAINTS
# ----------------------------------------------------------------------------
# name, low, high, grid step (lengths in mm)
GENES = [
    ("n_elements", 1, 12, 1),
    ("ox_d_nozzle", 1.0, 8.0, 0.05), ("ox_d_hole", 0.5, 3.0, 0.05),
    ("ox_n_holes", 3, 6, 1),         ("ox_arm", 0.5, 8.0, 0.05),
    ("fu_d_nozzle", 3.0, 16.0, 0.05), ("fu_d_hole", 0.5, 3.0, 0.05),
    ("fu_n_holes", 3, 6, 1),         ("fu_arm", 1.0, 10.0, 0.05),
]
NAMES = [g[0] for g in GENES]
LENGTHS = [1, 2, 4, 5, 6, 8]      # columns that are lengths
LO, HI, STEP = (np.array([g[i] for g in GENES], float) for i in (1, 2, 3))

# enclosing-circle diameter / element diameter for 1..12 equal circles
PACK = np.array([1, 2, 2.1547, 2.4142, 2.7013, 3, 3, 3.3048, 3.6131, 3.8130, 3.9238, 4.0296])

CONSTRAINTS = ["ox dP min", "fuel dP min", "ox dP max", "fuel dP max",
               "spray angle min", "spray angle max", "fuel core clears ox post",
               "ox chamber >= nozzle", "fuel chamber >= nozzle", "fuel holes clear ox post",
               "ox hole spacing", "fuel hole spacing", "fits chamber", "recess length",
               "ox swirl arm ratio", "fuel swirl arm ratio"]


def snap(X):
    return np.clip(LO + np.round((X - LO) / STEP) * STEP, LO, HI)


def evaluate(X, cfg):
    """Returns F (n,3), G (n,16; <=0 is feasible), and a dict of all results."""
    X = np.atleast_2d(X)
    N = X[:, 0]
    go = (X[:, 1] * 1e-3, X[:, 2] * 1e-3, X[:, 3], X[:, 4] * 1e-3)
    gf = (X[:, 5] * 1e-3, X[:, 6] * 1e-3, X[:, 7], X[:, 8] * 1e-3)
    mo, mf = cfg.mdot_ox / N, cfg.mdot_fu / N
    o = swirler(mo, cfg.ox, *go, cfg.xi_inlet)
    f = swirler(mf, cfg.fu, *gf, cfg.xi_inlet)

    r_post = go[0] / 2 + cfg.post_wall
    rs_o, rs_f = go[3] + go[1] / 2, gf[3] + gf[1] / 2     # vortex-chamber radii
    # ox sheet leaves the post lip and reaches the fuel film surface
    l_hit = np.maximum(f["r_core"] - go[0] / 2, 0) / o["tan"]
    recess = np.ceil((l_hit + cfg.impinge_margin) * 1e4 - 1e-9) / 1e4   # 0.1 mm grid
    # merged sheet: conserve axial and tangential momentum
    tan_mix = ((mo * o["u"] * o["tan"] + mf * f["u"] * f["tan"])
               / (mo * o["u"] + mf * f["u"]))
    half_mix = np.degrees(np.arctan(tan_mix))
    d_env = 2 * np.maximum(rs_o, rs_f) + 2 * cfg.body_wall
    d_face = PACK[np.round(N).astype(int) - 1] * d_env

    smd_o = smd_wang_lefebvre(cfg.ox, o["dp"], o["film"], o["half"], cfg.rho_gas)
    smd_f = smd_wang_lefebvre(cfg.fu, f["dp"], f["film"], f["half"], cfg.rho_gas)
    # SMD of a mixed spray: total volume / total surface
    vo, vf = mo / cfg.ox.rho, mf / cfg.fu.rho
    smd = (vo + vf) / (vo / smd_o + vf / smd_f)
    eo = tolerance_error(mo, cfg.ox, *go, cfg.xi_inlet, cfg.tol)
    ef = tolerance_error(mf, cfg.fu, *gf, cfg.xi_inlet, cfg.tol)
    e_of = np.hypot(eo, ef)

    F = np.column_stack([smd * 1e6, np.maximum(o["dp"], f["dp"]) / 1e5, e_of * 100])
    pc = cfg.pc
    G = np.column_stack([
        cfg.dp_min_frac - o["dp"] / pc, cfg.dp_min_frac - f["dp"] / pc,
        o["dp"] / pc - cfg.dp_max_frac, f["dp"] / pc - cfg.dp_max_frac,
        (cfg.half_angle_min - half_mix) / 45, (half_mix - cfg.half_angle_max) / 45,
        (r_post + cfg.core_gap - f["r_core"]) / r_post,
        (go[0] / 2 - rs_o) / rs_o, (gf[0] / 2 - rs_f) / rs_f,
        (r_post + cfg.core_gap - (rs_f - gf[1])) / r_post,
        go[2] * go[1] / (2 * np.pi * rs_o) - 0.6, gf[2] * gf[1] / (2 * np.pi * rs_f) - 0.6,
        d_face / (cfg.dc - 2e-3) - 1,
        recess / gf[0] - 1.0,
        go[3] / (go[0] / 2) / cfg.arm_ratio_max - 1, gf[3] / (gf[0] / 2) / cfg.arm_ratio_max - 1,
    ])
    G[np.abs(G) < 1e-9] = 0.0
    G = np.nan_to_num(G, nan=1e3, posinf=1e3)
    F = np.nan_to_num(F, nan=1e6, posinf=1e6)
    info = dict(ox=o, fu=f, smd_ox=smd_o, smd_fu=smd_f, smd=smd, recess=recess,
                half_mix=half_mix, d_env=d_env, d_face=d_face, rs_ox=rs_o, rs_fu=rs_f,
                r_post=r_post, err_ox=eo, err_fu=ef, err_of=e_of)
    return F, G, info


# ----------------------------------------------------------------------------
# 4. NSGA-II (Deb et al. 2002), constraint-domination
# ----------------------------------------------------------------------------
RADIX = np.round((HI - LO) / STEP).astype(np.int64) + 1
WEIGHT = np.append(np.cumprod(RADIX[:0:-1])[::-1], 1)     # mixed-radix place values


def key_of(X):
    """Grid index as one integer, in lexicographic order."""
    return np.round((X - LO) / STEP).astype(np.int64) @ WEIGHT


def rank_population(F, cv):
    """Front index for each individual (0 = best)."""
    f0, f1, f2 = F.T
    le = (f0[:, None] <= f0) & (f1[:, None] <= f1) & (f2[:, None] <= f2)
    dom = le & ~le.T                                       # i no worse than j, and not equal
    bad = cv > 0
    if bad.any():
        mixed = bad[:, None] | bad
        dom = np.where(mixed, cv[:, None] < cv, dom)
    count = dom.sum(0)
    rank, level = np.full(len(F), -1), 0
    while True:
        front = np.flatnonzero((count == 0) & (rank < 0))
        if len(front) == 0:
            return rank
        rank[front] = level
        count -= dom[front].sum(0)
        level += 1


def crowding(F):
    n, m = F.shape
    d = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for j in range(m):
        i = np.argsort(F[:, j], kind="stable")
        span = F[i[-1], j] - F[i[0], j]
        d[i[0]] = d[i[-1]] = np.inf
        if span > 0:
            d[i[1:-1]] += (F[i[2:], j] - F[i[:-2], j]) / span
    return d


def crowd_all(F, rank):
    c = np.zeros(len(F))
    for r in np.unique(rank):
        c[rank == r] = crowding(F[rank == r])
    return c


def make_children(P, rng, pc=0.9, eta_c=15, eta_m=20, p_jump=0.15):
    """Simulated binary crossover + polynomial mutation, snapped to the grid."""
    n, k = P.shape
    a, b = P[0::2], P[1::2]
    u = rng.random(a.shape)
    beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta_c + 1)),
                    (1 / (2 * (1 - u))) ** (1 / (eta_c + 1)))
    beta[rng.random(a.shape) > 0.5] = 1.0
    beta[rng.random(len(a)) > pc] = 1.0
    C = np.empty_like(P)
    C[0::2] = 0.5 * ((1 + beta) * a + (1 - beta) * b)
    C[1::2] = 0.5 * ((1 - beta) * a + (1 + beta) * b)
    u = rng.random((n, k))
    delta = np.where(u < 0.5, (2 * u) ** (1 / (eta_m + 1)) - 1,
                     1 - (2 * (1 - u)) ** (1 / (eta_m + 1)))
    # a mutation always moves at least one grid step
    move = delta * (HI - LO)
    move = np.sign(move) * np.maximum(np.abs(move), STEP)
    C = snap(np.clip(np.where(rng.random((n, k)) < 1.0 / k, C + move, C), LO, HI))
    # Element-count jump: change N and rescale every length by sqrt(N_old/N_new), which
    # holds velocity and dP. Without it, N is locked to the diameters and runs get stuck.
    jump = rng.random(n) < p_jump
    n_new = np.clip(C[:, 0] + rng.choice([-2, -1, 1, 2], n), LO[0], HI[0])
    scale = np.sqrt(C[:, 0] / n_new)[:, None]
    J = C.copy()
    J[:, 0] = n_new
    J[:, LENGTHS] *= scale
    return snap(np.where(jump[:, None], J, C))


def search(cfg, seed):
    rng, phase, tick = np.random.default_rng(seed), np.zeros(3), time.perf_counter
    n = cfg.pop
    X = snap(LO + rng.random((n, len(LO))) * (HI - LO))

    def ev(X):
        F, G, _ = evaluate(X, cfg)
        return F, np.maximum(G, 0).sum(1)

    F, cv = ev(X)
    rank = rank_population(F, cv)
    crowd = crowd_all(F, rank)
    for _ in range(cfg.gen):
        t0 = tick()
        i, j = rng.integers(0, n, (2, n))
        better = (rank[i] < rank[j]) | ((rank[i] == rank[j]) & (crowd[i] > crowd[j]))
        C = make_children(X[np.where(better, i, j)], rng)
        t1 = tick()
        Fc, cvc = ev(C)
        t2 = tick()
        X, F, cv = np.vstack([X, C]), np.vstack([F, Fc]), np.concatenate([cv, cvc])
        _, keep = np.unique(key_of(X), return_index=True)  # no clones
        X, F, cv = X[keep], F[keep], cv[keep]
        rank = rank_population(F, cv)
        crowd = crowd_all(F, rank)
        order = np.lexsort((-crowd, rank))[:n]
        X, F, cv, rank, crowd = X[order], F[order], cv[order], rank[order], crowd[order]
        phase += (t1 - t0, t2 - t1, tick() - t2)
    ok = (rank == 0) & (cv <= 0)
    return X[ok], F[ok], phase


def nsga2(cfg, pool=None):
    """Independent restarts, merged into one front."""
    seeds = [cfg.seed + 1000 * k for k in range(cfg.restarts)]
    runs = list((pool.map if pool else map)(search, [cfg] * len(seeds), seeds))
    X, F = np.vstack([r[0] for r in runs]), np.vstack([r[1] for r in runs])
    _, keep = np.unique(key_of(X), return_index=True)
    X, F = X[keep], F[keep]
    best = rank_population(F, np.zeros(len(F))) == 0
    X, F = X[best], F[best]
    order = np.argsort(F[:, 0], kind="stable")
    return X[order], F[order], sum(r[2] for r in runs)


def main(a):
    if len(a) == 8 and a[0] == "run":
        n, gen, restarts, procs, seed, reps = map(int, a[1:7])
        cfg = Config(pop=n, gen=gen, restarts=restarts, seed=seed).setup()
        pool = ProcessPoolExecutor(procs) if procs > 1 else None
        for _ in range(reps):
            t0 = time.perf_counter()
            X, F, ph = nsga2(cfg, pool)
            print("time %.6f %.6f %.6f %.6f" % (time.perf_counter() - t0, *ph), flush=True)
        if pool:
            pool.shutdown()
        np.savetxt(a[7], np.hstack([X, F]), delimiter=",", fmt="%.17g")
    elif len(a) == 3 and a[0] == "eval":
        F, G, _ = evaluate(np.loadtxt(a[1], delimiter=",", ndmin=2), Config().setup())
        np.savetxt(a[2], np.hstack([F, G]), delimiter=",", fmt="%.17g")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
