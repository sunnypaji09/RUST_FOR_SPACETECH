#!/usr/bin/env python3
"""
NSGA-II design of a liquid-liquid swirl-coaxial injector
========================================================
Default duty: 150 g/s total (oxidiser + fuel) into a chamber at 5 barg.

Element   : inner oxidiser swirler (closed, tangential holes) + outer fuel swirler,
            ox post recessed so the ox sheet meets the fuel sheet inside the cup.
Flow model: Abramovich/Kliachko swirl theory with Kliachko wall friction and an
            inlet-hole loss.
Drop size : Wang & Lefebvre (1987) pressure-swirl correlation.

Minimise  : f1  mass-weighted Sauter mean diameter (SMD)             [micron]
            f2  larger of the two injector pressure drops            [bar]
            f3  element O/F error from the drilling tolerance (RSS)  [%]

The mass flow is not a constraint the optimiser may miss. Each candidate geometry is
given its exact share of the flow, and the pressure drop needed to push it is solved.
Every diameter is on a 0.05 mm grid during the search, so nothing is rounded afterwards.

Run:
    python injector_design.py
    python injector_design.py --propellants LOX/Ethanol --of 1.4
    python injector_design.py --mdot 0.150 --pc 5 --pop 200 --gen 300
In a notebook / Colab:
    %run injector_design.py
Needs numpy and matplotlib only.

PRELIMINARY SIZING. Cold-flow the element before any hot fire.
"""
import argparse
import csv
import json
import os
from dataclasses import dataclass

import numpy as np

# ----------------------------------------------------------------------------
# 1. INPUTS
# ----------------------------------------------------------------------------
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


def flow_at_dp(dp, liq, geo, xi, m0=0.02):
    """Forward problem: mass flow for a given dP (friction depends on flow)."""
    m = np.full(np.shape(geo[0]), m0) if np.ndim(geo[0]) else m0
    for _ in range(40):
        m = np.sqrt(dp / swirler(m, liq, *geo, xi)["k"])
    return m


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
def rank_population(F, cv):
    """Front index for each individual (0 = best)."""
    le = np.all(F[:, None] <= F[None], axis=2)
    lt = np.any(F[:, None] < F[None], axis=2)
    feas = cv <= 0
    both = feas[:, None] & feas[None]
    dom = np.where(both, le & lt, cv[:, None] < cv[None])   # dom[i,j]: i beats j
    count = dom.sum(0)
    rank, level = np.full(len(F), -1), 0
    while (rank < 0).any():
        front = (count == 0) & (rank < 0)
        rank[front] = level
        count = count - dom[front].sum(0)
        level += 1
    return rank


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


def nsga2(cfg, verbose=True):
    """Independent restarts, merged into one non-dominated front."""
    runs = []
    for k in range(cfg.restarts):
        if verbose:
            print(f"--- restart {k + 1} of {cfg.restarts}")
        runs.append(nsga2_single(cfg, cfg.seed + 1000 * k, verbose))
    X = np.vstack([r[0] for r in runs])
    X, keep = np.unique(X, axis=0, return_index=True)
    F = np.vstack([r[1] for r in runs])[keep]
    best = rank_population(F, np.zeros(len(F))) == 0
    X, F = X[best], F[best]
    order = np.argsort(F[:, 0])
    return X[order], F[order]


def nsga2_single(cfg, seed, verbose=True):
    rng = np.random.default_rng(seed)
    npop = cfg.pop + cfg.pop % 2
    X = snap(LO + rng.random((npop, len(LO))) * (HI - LO))

    def ev(X):
        F, G, _ = evaluate(X, cfg)
        return F, np.maximum(G, 0).sum(1)

    F, cv = ev(X)
    rank = rank_population(F, cv)
    crowd = crowd_all(F, rank)
    for g in range(1, cfg.gen + 1):
        i, j = rng.integers(0, len(X), (2, npop))
        better = (rank[i] < rank[j]) | ((rank[i] == rank[j]) & (crowd[i] > crowd[j]))
        C = make_children(X[np.where(better, i, j)], rng)
        Fc, cvc = ev(C)
        X, keep = np.unique(np.vstack([X, C]), axis=0, return_index=True)  # no clones
        F, cv = np.vstack([F, Fc])[keep], np.concatenate([cv, cvc])[keep]
        rank = rank_population(F, cv)
        crowd = crowd_all(F, rank)
        order = np.lexsort((-crowd, rank))[:npop]
        X, F, cv, rank, crowd = X[order], F[order], cv[order], rank[order], crowd[order]
        if verbose and (g == 1 or g % 100 == 0):
            ok = cv <= 0
            best = F[ok].min(0) if ok.any() else np.full(3, np.nan)
            print(f"gen {g:4d} | feasible {ok.sum():4d}/{npop} | best SMD {best[0]:6.1f} um"
                  f" | best dP {best[1]:5.2f} bar | best O/F error {best[2]:5.2f} %")
    ok = (rank == 0) & (cv <= 0)
    if not ok.any():
        raise RuntimeError("No feasible design. Relax dp_max_frac, dc or the gene limits.")
    order = np.argsort(F[ok][:, 0])
    return X[ok][order], F[ok][order]


def pick(F, weights):
    """Compromise design: smallest weighted distance to the ideal point."""
    z = (F - F.min(0)) / np.maximum(np.ptp(F, axis=0), 1e-12)
    return int(np.argmin(np.sqrt(((z * np.asarray(weights)) ** 2).sum(1))))


# ----------------------------------------------------------------------------
# 5. CHECKS ON THE CHOSEN DESIGN
# ----------------------------------------------------------------------------
def unpack(x):
    return ((x[1] * 1e-3, x[2] * 1e-3, x[3], x[4] * 1e-3),
            (x[5] * 1e-3, x[6] * 1e-3, x[7], x[8] * 1e-3))


def monte_carlo(x, dp_ox, dp_fu, cfg, n=5000):
    """Build n injectors with hole errors (tol = 3 sigma), run at the design dP."""
    rng = np.random.default_rng(cfg.seed + 1)
    N, total = int(x[0]), []
    for geo, liq, dp in zip(unpack(x), (cfg.ox, cfg.fu), (dp_ox, dp_fu)):
        e = rng.normal(0, cfg.tol / 3, (3, n, N))
        g = (geo[0] + e[0], geo[1] + e[1], geo[2], geo[3] + e[2])
        total.append(flow_at_dp(dp, liq, g, cfg.xi_inlet))
    mo, mf = total
    return mo.sum(1) + mf.sum(1), mo.sum(1) / mf.sum(1), mo / mf


def report(x, cfg):
    F, G, r = evaluate(x, cfg)
    s = {k: float(v[0]) for k, v in r.items() if k not in ("ox", "fu")}
    o = {k: float(v[0]) for k, v in r["ox"].items()}
    f = {k: float(v[0]) for k, v in r["fu"].items()}
    N, (go, gf) = int(x[0]), unpack(x)
    # forward check: feed the solved dP back in, get the flow out
    mo = N * float(flow_at_dp(o["dp"], cfg.ox, go, cfg.xi_inlet))
    mf = N * float(flow_at_dp(f["dp"], cfg.fu, gf, cfg.xi_inlet))
    wo = N * float(flow_at_dp(o["dp"], LIQUIDS["Water"], go, cfg.xi_inlet))
    wf = N * float(flow_at_dp(f["dp"], LIQUIDS["Water"], gf, cfg.xi_inlet))
    mt, of_t, of_e = monte_carlo(x, o["dp"], f["dp"], cfg)

    L = []
    add = L.append
    add("=" * 70)
    add("SELECTED INJECTOR")
    add("=" * 70)
    add(f"{cfg.propellants}, O/F {cfg.of:.2f}, Pc {cfg.pc_barg:.2f} barg ({cfg.pc/1e5:.2f} bar abs)")
    add(f"Elements             : {N}")
    add(f"Total mass flow      : {(mo+mf)*1e3:.2f} g/s (ox {mo*1e3:.2f}, fuel {mf*1e3:.2f})")
    add(f"Chamber / face dia   : {cfg.dc*1e3:.1f} mm, pattern needs {s['d_face']*1e3:.1f} mm")
    add(f"Throat dia (estimate): {cfg.d_throat*1e3:.1f} mm")
    add("")
    add(f"{'PER ELEMENT':<32}{'OXIDISER':>14}{'FUEL':>14}")
    rows = [
        ("Nozzle bore [mm]", go[0]*1e3, gf[0]*1e3, ".2f"),
        ("Tangential hole dia [mm]", go[1]*1e3, gf[1]*1e3, ".2f"),
        ("Number of tangential holes", go[2], gf[2], ".0f"),
        ("Swirl arm, axis to hole CL [mm]", go[3]*1e3, gf[3]*1e3, ".2f"),
        ("Vortex chamber bore [mm]", 2e3*s["rs_ox"], 2e3*s["rs_fu"], ".2f"),
        ("Flow per element [g/s]", mo*1e3/N, mf*1e3/N, ".2f"),
        ("Pressure drop [bar]", o["dp"]/1e5, f["dp"]/1e5, ".2f"),
        ("Pressure drop / Pc(abs) [%]", o["dp"]/cfg.pc*100, f["dp"]/cfg.pc*100, ".1f"),
        ("Manifold pressure [barg]", cfg.pc_barg+o["dp"]/1e5, cfg.pc_barg+f["dp"]/1e5, ".2f"),
        ("Discharge coefficient [-]", o["cd"], f["cd"], ".3f"),
        ("Swirl number, effective [-]", o["Aeq"], f["Aeq"], ".2f"),
        ("Film thickness [mm]", o["film"]*1e3, f["film"]*1e3, ".3f"),
        ("Gas core dia [mm]", 2e3*o["r_core"], 2e3*f["r_core"], ".2f"),
        ("Free half-angle [deg]", o["half"], f["half"], ".1f"),
        ("Inlet Reynolds number", o["re"], f["re"], ".0f"),
        ("SMD [um]", s["smd_ox"]*1e6, s["smd_fu"]*1e6, ".0f"),
        ("Flow error, worst tolerance [%]", s["err_ox"]*100, s["err_fu"]*100, ".2f"),
    ]
    for name, a, b, fmt in rows:
        add(f"{name:<32}{a:>14{fmt}}{b:>14{fmt}}")
    add("")
    add(f"Ox post OD           : {2e3*s['r_post']:.2f} mm")
    add(f"Ox post recess       : {s['recess']*1e3:.1f} mm")
    add(f"Merged half-angle    : {s['half_mix']:.1f} deg")
    add(f"Combined SMD         : {s['smd']*1e6:.0f} um")
    add("")
    add(f"Drilling scatter (5000 builds, +/-{cfg.tol*1e3:.2f} mm = 3 sigma):")
    add(f"  total flow         : {mt.mean()*1e3:.1f} g/s, 95% within "
        f"{np.percentile(mt,2.5)*1e3:.1f} to {np.percentile(mt,97.5)*1e3:.1f}")
    add(f"  injector O/F       : 95% within {np.percentile(of_t,2.5):.2f} to {np.percentile(of_t,97.5):.2f}")
    add(f"  single-element O/F : 95% within {np.percentile(of_e,2.5):.2f} to {np.percentile(of_e,97.5):.2f}")
    add("")
    add("Water cold-flow target at the same pressure drops (all elements):")
    add(f"  ox side {wo*1e3:.1f} g/s at {o['dp']/1e5:.2f} bar, fuel side {wf*1e3:.1f} g/s at {f['dp']/1e5:.2f} bar")
    for side, d in (("ox", o), ("fuel", f)):
        if not 3e3 <= d["re"] <= 1e5:
            add(f"  WARNING: {side} inlet Re {d['re']:.0f} is outside the friction law range (3e3-1e5)")
    worst = int(np.argmax(G[0]))
    add(f"Tightest constraint  : {CONSTRAINTS[worst]} (margin {-G[0, worst]:.3f}, normalised)")
    text = "\n".join(L)
    data = dict(inputs=dict(propellants=cfg.propellants, of=cfg.of, mdot_kg_s=cfg.mdot,
                            pc_barg=cfg.pc_barg, rho_gas=cfg.rho_gas, dc_mm=cfg.dc*1e3),
                genes=dict(zip(NAMES, map(float, np.round(x, 3)))), common_SI=s, ox_SI=o, fuel_SI=f,
                water_cold_flow_kg_s=dict(ox=wo, fuel=wf))
    return text, data


# ----------------------------------------------------------------------------
# 6. OUTPUT FILES
# ----------------------------------------------------------------------------
def save_front(path, X, F, cfg):
    _, _, r = evaluate(X, cfg)
    cols = NAMES + ["SMD_um", "dP_max_bar", "OF_error_pct", "dP_ox_bar", "dP_fuel_bar",
                    "recess_mm", "half_angle_deg", "pattern_dia_mm"]
    D = np.column_stack([X, F, r["ox"]["dp"]/1e5, r["fu"]["dp"]/1e5,
                         r["recess"]*1e3, r["half_mix"], r["d_face"]*1e3])
    with open(path, "w", newline="") as h:
        w = csv.writer(h)
        w.writerow(cols)
        w.writerows(np.round(D, 3).tolist())


def draw_element(ax, x, cfg):
    """Axial section to scale. Axial lengths are layout suggestions only."""
    from matplotlib.patches import Rectangle
    _, _, r = evaluate(x, cfg)
    go, gf = unpack(x)
    mm = 1e3
    rec = r["recess"][0]*mm
    rno, rnf, rp = go[0]/2*mm, gf[0]/2*mm, r["r_post"][0]*mm
    rso, rsf = r["rs_ox"][0]*mm, r["rs_fu"][0]*mm
    rco, rcf = r["ox"]["r_core"][0]*mm, r["fu"]["r_core"][0]*mm
    lnf = max(0.5*2*rnf, rec + 1)
    lcf = 2*gf[1]*mm + 1
    web = 2.0
    lco = max(2*go[1]*mm + 1, 2*rso*0.8)
    z1, z2, z3 = -lnf, -lnf-lcf, -lnf-lcf-web
    z4 = z3 - lco
    rb = max(rso, rsf) + cfg.body_wall*mm
    metal, cox, cfu = "#C9CDD2", "#1F6FB2", "#D9822B"

    def box(r0, r1, za, zb, c, **k):
        for a, b in ((r0, r1), (-r1, -r0)):
            ax.add_patch(Rectangle((za, a), zb-za, b-a, fc=c, lw=0, **k))
    box(0, rb, z4-2, 0, metal)
    box(0, rsf, z2, z1, "white")                        # fuel chamber
    box(0, rnf, z1, 0, "white")                         # fuel nozzle / cup
    box(0, rp, z3, -rec, metal)                         # ox post
    box(0, rno, z3-.01, -rec, "white")
    box(0, rso, z4, z3, "white")                        # ox chamber
    box(max(rcf, rp), rsf, z2, z1, cfu)                 # fuel film
    box(rcf, rnf, z1, 0, cfu)
    box(rco, rso, z4, z3, cox)                          # ox film
    box(rco, rno, z3-.01, -rec, cox)
    for rs, d, zc, c in ((rso, go[1]*mm, z4+go[1]*mm/2+.5, cox), (rsf, gf[1]*mm, z2+gf[1]*mm/2+.5, cfu)):
        for sgn in (1, -1):                             # tangential hole mouths
            ax.add_patch(plt_circle((zc, sgn*(rs-d/2)), d/2, ec="black", fc=c, lw=0.8))
    tip = 0.8*rnf + 3
    t = np.tan(np.radians(r["half_mix"][0]))
    for sgn in (1, -1):
        ax.plot([-rec, -rec + (rcf-rno)/r["ox"]["tan"][0]], [sgn*rno, sgn*rcf], color=cox, lw=1.2)
        ax.plot([0, tip], [sgn*rnf, sgn*(rnf+t*tip)], color="black", lw=1, ls="--")
    ax.axhline(0, color="0.5", lw=0.6, ls="-.")
    top = max(rb, rnf+t*tip)
    ax.set(xlim=(z4-2.5, tip+.5), ylim=(-top-.5, top+.5), aspect="equal",
           xlabel="Axial position from face (mm)", ylabel="Radius (mm)")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Rectangle((0, 0), 1, 1, fc=cox), Rectangle((0, 0), 1, 1, fc=cfu),
                       Rectangle((0, 0), 1, 1, fc=metal), Line2D([], [], color="black", ls="--", lw=1)],
              labels=["Oxidiser", "Fuel", "Metal", "Merged spray"], frameon=False,
              loc="center left", bbox_to_anchor=(1.02, 0.5), handlelength=1.4)


def plt_circle(*a, **k):
    from matplotlib.patches import Circle
    return Circle(*a, **k)


def plot(path, X, F, i, cfg):
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left"})
    fig = plt.figure(figsize=(7.2, 6.6), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15])
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    ns = np.unique(X[:, 0]).astype(int)
    cols = plt.cm.viridis(np.linspace(0, 0.8, len(ns)))
    marks = "osD^vP*Xph<>"
    for ax, j, lab in ((axs[0], 1, "Largest injector pressure drop (bar)"),
                       (axs[1], 2, "Element O/F error from drilling (%)")):
        for n, c, m in zip(ns, cols, marks):
            k = X[:, 0] == n
            ax.scatter(F[k, j], F[k, 0], s=16, color=c, marker=m, alpha=0.8, lw=0,
                       label=str(n))
        ax.scatter(F[i, j], F[i, 0], s=130, facecolors="none", edgecolors="#C2185B", lw=1.8,
                   label="Selected")
        ax.set(xlabel=lab, ylabel="Mean drop size, SMD (µm)")
        ax.margins(0.06)
    axs[0].set_title("Finer spray costs feed pressure")
    axs[1].set_title("Finer spray needs tighter drilling")
    handles, labels = axs[1].get_legend_handles_labels()
    leg = fig.legend(handles, labels, title="Number of elements", frameon=False,
                     loc="outside upper center", ncol=len(labels), columnspacing=1.2)
    for h in leg.legend_handles:
        h.set_sizes([28])
    draw_element(axs[2], X[i], cfg)
    axs[2].set_title("Selected element in section (radii to scale, axial lengths suggested)")
    fig.savefig(path, dpi=300)
    return fig


# ----------------------------------------------------------------------------
# 7. MAIN
# ----------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(description="NSGA-II swirl-coaxial injector design")
    p.add_argument("--propellants", choices=PROPELLANTS, default="LOX/RP-1")
    p.add_argument("--mdot", type=float, default=0.150, help="total flow, kg/s")
    p.add_argument("--pc", type=float, default=5.0, help="chamber pressure, barg")
    p.add_argument("--of", type=float, default=None, help="mixture ratio")
    p.add_argument("--dc", type=float, default=None, help="chamber diameter, mm")
    p.add_argument("--dpmax", type=float, default=0.60, help="max dP / Pc(abs)")
    p.add_argument("--pop", type=int, default=200)
    p.add_argument("--gen", type=int, default=300)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--restarts", type=int, default=3)
    p.add_argument("--out", default="injector_results")
    a, _ = p.parse_known_args(argv)
    cfg = Config(propellants=a.propellants, mdot=a.mdot, pc_barg=a.pc, of=a.of,
                 dc=a.dc/1e3 if a.dc else None, dp_max_frac=a.dpmax,
                 pop=a.pop, gen=a.gen, seed=a.seed,
                 restarts=a.restarts).setup()

    X, F = nsga2(cfg)
    i = pick(F, cfg.weights)
    text, data = report(X[i], cfg)
    print("\n" + text)

    os.makedirs(a.out, exist_ok=True)
    save_front(os.path.join(a.out, "pareto_front.csv"), X, F, cfg)
    with open(os.path.join(a.out, "selected_design.txt"), "w") as h:
        h.write(text + "\n")
    with open(os.path.join(a.out, "selected_design.json"), "w") as h:
        json.dump(data, h, indent=2)
    plot(os.path.join(a.out, "injector_design.png"), X, F, i, cfg)
    print(f"\n{len(X)} Pareto designs. Files saved in: {os.path.abspath(a.out)}")
    return cfg, X, F, i


if __name__ == "__main__":
    main()
