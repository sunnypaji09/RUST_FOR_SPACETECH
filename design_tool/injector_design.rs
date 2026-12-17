//! NSGA-II design of a liquid-liquid swirl-coaxial injector (Rust version)
//! =======================================================================
//! Default duty: 150 g/s total (oxidiser + fuel) into a chamber at 5 barg.
//! Same physics, constraints, objectives and operators as injector_design.py.
//!
//! Minimise: f1 mass-weighted Sauter mean diameter (SMD)            [micron]
//!           f2 larger of the two injector pressure drops           [bar]
//!           f3 element O/F error from the drilling tolerance (RSS) [%]
//!
//! Standard library only, one file, no crates:
//!     rustc --edition 2021 -C opt-level=3 -C target-cpu=native injector_design.rs
//!     ./injector_design                     (Windows: .\injector_design.exe)
//!     ./injector_design --propellants LOX/Ethanol --of 1.4
//! Options: --mdot kg/s  --pc barg  --of  --dc mm  --dpmax frac  --pop  --gen
//!          --seed  --restarts  --threads  --out folder
//!
//! PRELIMINARY SIZING. Cold-flow the element before any hot fire.

use std::cmp::Ordering;
use std::f64::consts::{PI, SQRT_2};
use std::fmt::Write as _;
use std::io::{BufRead, Write as _};
use std::time::Instant;

// ---------------------------------------------------------------------------
// 1. INPUTS
// ---------------------------------------------------------------------------
const P_ATM: f64 = 1.01325e5;

#[derive(Clone, Copy)]
struct Liquid {
    name: &'static str,
    rho: f64,   // kg/m3
    mu: f64,    // Pa.s
    sigma: f64, // N/m
    pv: f64,    // Pa
}
const LOX: Liquid = Liquid { name: "LOX, 92 K", rho: 1134.0, mu: 1.87e-4, sigma: 0.0127, pv: 1.22e5 };
const RP1: Liquid = Liquid { name: "RP-1, 298 K", rho: 806.0, mu: 1.60e-3, sigma: 0.0235, pv: 5.0e2 };
const ETHANOL: Liquid = Liquid { name: "Ethanol, 298 K", rho: 786.0, mu: 1.09e-3, sigma: 0.0219, pv: 7.8e3 };
const WATER: Liquid = Liquid { name: "Water, 298 K", rho: 997.0, mu: 8.93e-4, sigma: 0.0721, pv: 3.2e3 };

#[derive(Clone)]
struct Config {
    propellants: String,
    ox: Liquid,
    fu: Liquid,
    mdot: f64,    // kg/s total
    pc_barg: f64,
    of: f64,
    // design rules
    dp_min_frac: f64,
    dp_max_frac: f64,
    half_angle_min: f64,
    half_angle_max: f64,
    post_wall: f64,
    core_gap: f64,
    body_wall: f64,
    impinge_margin: f64,
    arm_ratio_max: f64,
    xi_inlet: f64,
    tol: f64,
    contraction: f64,
    // optimiser
    pop: usize,
    gen: usize,
    seed: u64,
    restarts: usize,
    threads: usize,
    weights: [f64; 3],
    out: String,
    // derived
    pc: f64,
    mdot_ox: f64,
    mdot_fu: f64,
    rho_gas: f64,
    d_throat: f64,
    dc: f64,
}

fn fail(msg: &str) -> ! {
    eprintln!("error: {msg}");
    std::process::exit(2)
}

fn config() -> Config {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: &str| -> Option<String> {
        args.iter().position(|a| a == k).map(|i| {
            args.get(i + 1).cloned().unwrap_or_else(|| fail(&format!("{k} needs a value")))
        })
    };
    let num = |k: &str, d: f64| -> f64 {
        get(k).map_or(d, |v| v.parse().unwrap_or_else(|_| fail(&format!("{k}: '{v}' is not a number"))))
    };
    let int = |k: &str, d: usize| -> usize {
        get(k).map_or(d, |v| v.parse().unwrap_or_else(|_| fail(&format!("{k}: '{v}' is not a whole number"))))
    };
    let known = ["--propellants", "--mdot", "--pc", "--of", "--dc", "--dpmax", "--pop", "--gen",
                 "--seed", "--restarts", "--threads", "--out", "--eval"];
    for a in args.iter().filter(|a| a.starts_with("--")) {
        if !known.contains(&a.as_str()) { fail(&format!("unknown option {a}")) }
    }
    let propellants = get("--propellants").unwrap_or("LOX/RP-1".into());
    // Gas values are rounded estimates near 6 bar(a). Replace them with your CEA output.
    //                         O/F  Tgas[K]  M[g/mol]  c*[m/s] (delivered)
    let (ox, fu, of0, tg, mw, cstar) = match propellants.as_str() {
        "LOX/RP-1" => (LOX, RP1, 2.3, 3300.0, 22.5, 1680.0),
        "LOX/Ethanol" => (LOX, ETHANOL, 1.4, 3100.0, 22.5, 1620.0),
        p => fail(&format!("unknown propellants '{p}'. Use LOX/RP-1 or LOX/Ethanol")),
    };
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut c = Config {
        propellants, ox, fu,
        mdot: num("--mdot", 0.150), pc_barg: num("--pc", 5.0), of: num("--of", of0),
        dp_min_frac: 0.20, dp_max_frac: num("--dpmax", 0.60),
        half_angle_min: 30.0, half_angle_max: 50.0,
        post_wall: 0.6e-3, core_gap: 0.3e-3, body_wall: 1.5e-3, impinge_margin: 0.5e-3,
        arm_ratio_max: 3.0, xi_inlet: 0.5, tol: 0.03e-3, contraction: 7.0,
        pop: int("--pop", 200), gen: int("--gen", 300), seed: int("--seed", 1) as u64,
        restarts: int("--restarts", 3).max(1), threads: int("--threads", cores).max(1),
        weights: [0.4, 0.3, 0.3], out: get("--out").unwrap_or("injector_results_rust".into()),
        pc: 0.0, mdot_ox: 0.0, mdot_fu: 0.0, rho_gas: 0.0, d_throat: 0.0, dc: 0.0,
    };
    c.pop = (c.pop + c.pop % 2).max(4);
    c.pc = c.pc_barg * 1e5 + P_ATM;
    c.mdot_ox = c.mdot * c.of / (1.0 + c.of);
    c.mdot_fu = c.mdot / (1.0 + c.of);
    c.rho_gas = c.pc * mw / (8314.46 * tg);
    c.d_throat = (4.0 * c.mdot * cstar / c.pc / PI).sqrt();
    c.dc = match num("--dc", 0.0) {
        d if d > 0.0 => d / 1e3,
        _ => c.d_throat * c.contraction.sqrt(),
    };
    for l in [c.ox, c.fu] {
        if l.pv > c.pc { fail(&format!("{} would flash: vapour pressure is above Pc", l.name)) }
    }
    c
}

// ---------------------------------------------------------------------------
// 2. SWIRL ELEMENT PHYSICS (SI units)
// ---------------------------------------------------------------------------
/// Filling coefficient phi from A = sqrt(2)(1-phi)/phi^1.5.
/// With y = sqrt(phi) this is A y^3 + sqrt(2) y^2 - sqrt(2) = 0, which is convex and rising
/// for y > 0, so Newton from y = 1 always walks down to the single root.
fn fill_from_a(a: f64) -> f64 {
    let mut y = 1.0;
    for _ in 0..60 {
        let step = (y * y * (a * y + SQRT_2) - SQRT_2) / (y * (3.0 * a * y + 2.0 * SQRT_2));
        y -= step;
        if step.abs() < 1e-14 { break }
    }
    y * y
}

#[derive(Clone, Copy)]
struct Geo { dn: f64, din: f64, n: f64, arm: f64 }

#[derive(Clone, Copy)]
struct Swirl { dp: f64, k: f64, cd: f64, aeq: f64, re: f64, r_core: f64, film: f64, half: f64, tan: f64, u: f64 }

fn swirler(mdot: f64, liq: &Liquid, g: Geo, xi: f64) -> Swirl {
    let (rn, rin) = (g.dn / 2.0, g.din / 2.0);
    let re = 4.0 * mdot / (PI * liq.mu * g.n.sqrt() * g.din);
    let lam = 0.3164 / re.sqrt().sqrt();
    // Kliachko: wall friction lowers the effective swirl number
    let aeq = g.arm * rn / (g.n * rin * rin + 0.5 * lam * g.arm * (g.arm - rn).max(0.0));
    let phi = fill_from_a(aeq);
    let cd = phi * (phi / (2.0 - phi)).sqrt();
    let (area_n, area_in) = (PI * rn * rn, g.n * PI * rin * rin);
    let k = (1.0 / (cd * area_n).powi(2) + xi / (area_in * area_in)) / (2.0 * liq.rho);
    let s = (1.0 - phi).sqrt();
    let t = 2.0 * cd * aeq;
    let tan = t / ((1.0 + s).powi(2) - t * t).max(1e-9).sqrt();
    Swirl { dp: k * mdot * mdot, k, cd, aeq, re, r_core: s * rn, film: rn * (1.0 - s),
            half: tan.atan().to_degrees(), tan, u: mdot / (liq.rho * phi * area_n) }
}

/// Forward problem: mass flow for a given dP (friction depends on flow).
fn flow_at_dp(dp: f64, liq: &Liquid, g: Geo, xi: f64) -> f64 {
    (0..40).fold(0.02, |m, _| (dp / swirler(m, liq, g, xi).k).sqrt())
}

/// Wang & Lefebvre (1987) pressure-swirl drop size.
fn smd_wl(l: &Liquid, s: &Swirl, rho_gas: f64) -> f64 {
    let tc = s.film * s.half.to_radians().cos();
    4.52 * (l.sigma * l.mu * l.mu / (rho_gas * s.dp * s.dp)).powf(0.25) * tc.powf(0.25)
        + 0.39 * (l.sigma * l.rho / (rho_gas * s.dp)).powf(0.25) * tc.powf(0.75)
}

/// Relative flow error at fixed dP, RSS over nozzle, hole and arm, each +/- tol.
fn tolerance_error(mdot: f64, l: &Liquid, g: Geo, xi: f64, tol: f64) -> f64 {
    [(tol, 0.0, 0.0), (0.0, tol, 0.0), (0.0, 0.0, tol)].iter().map(|&(a, b, c)| {
        let hi = swirler(mdot, l, Geo { dn: g.dn + a, din: g.din + b, n: g.n, arm: g.arm + c }, xi).k;
        let lo = swirler(mdot, l, Geo { dn: g.dn - a, din: g.din - b, n: g.n, arm: g.arm - c }, xi).k;
        (0.25 * (hi / lo).ln()).powi(2)
    }).sum::<f64>().sqrt()
}

// ---------------------------------------------------------------------------
// 3. DESIGN VARIABLES, OBJECTIVES, CONSTRAINTS
// ---------------------------------------------------------------------------
const NV: usize = 9;
const NG: usize = 16;
type Genes = [f64; NV];
// (name, low, high, grid step), lengths in mm
const GENES: [(&str, f64, f64, f64); NV] = [
    ("n_elements", 1.0, 12.0, 1.0),
    ("ox_d_nozzle", 1.0, 8.0, 0.05), ("ox_d_hole", 0.5, 3.0, 0.05),
    ("ox_n_holes", 3.0, 6.0, 1.0), ("ox_arm", 0.5, 8.0, 0.05),
    ("fu_d_nozzle", 3.0, 16.0, 0.05), ("fu_d_hole", 0.5, 3.0, 0.05),
    ("fu_n_holes", 3.0, 6.0, 1.0), ("fu_arm", 1.0, 10.0, 0.05),
];
const LENGTHS: [usize; 6] = [1, 2, 4, 5, 6, 8];
// enclosing-circle diameter / element diameter for 1..12 equal circles
const PACK: [f64; 12] = [1.0, 2.0, 2.1547, 2.4142, 2.7013, 3.0, 3.0, 3.3048, 3.6131, 3.8130, 3.9238, 4.0296];
const CONSTRAINTS: [&str; NG] = [
    "ox dP min", "fuel dP min", "ox dP max", "fuel dP max", "spray angle min", "spray angle max",
    "fuel core clears ox post", "ox chamber >= nozzle", "fuel chamber >= nozzle",
    "fuel holes clear ox post", "ox hole spacing", "fuel hole spacing", "fits chamber",
    "recess length", "ox swirl arm ratio", "fuel swirl arm ratio"];

fn snap(x: &mut Genes) {
    for (v, &(_, lo, hi, st)) in x.iter_mut().zip(&GENES) {
        *v = (lo + ((*v - lo) / st).round_ties_even() * st).clamp(lo, hi);
    }
}

fn unpack(x: &Genes) -> (Geo, Geo) {
    (Geo { dn: x[1] * 1e-3, din: x[2] * 1e-3, n: x[3], arm: x[4] * 1e-3 },
     Geo { dn: x[5] * 1e-3, din: x[6] * 1e-3, n: x[7], arm: x[8] * 1e-3 })
}

struct Eval {
    f: [f64; 3], g: [f64; NG], ox: Swirl, fu: Swirl,
    smd_ox: f64, smd_fu: f64, smd: f64, recess: f64, half_mix: f64, d_face: f64,
    rs_ox: f64, rs_fu: f64, r_post: f64, err_ox: f64, err_fu: f64,
}

fn evaluate(x: &Genes, c: &Config) -> Eval {
    let (go, gf) = unpack(x);
    let (mo, mf) = (c.mdot_ox / x[0], c.mdot_fu / x[0]);
    let o = swirler(mo, &c.ox, go, c.xi_inlet);
    let f = swirler(mf, &c.fu, gf, c.xi_inlet);
    let r_post = go.dn / 2.0 + c.post_wall;
    let (rs_o, rs_f) = (go.arm + go.din / 2.0, gf.arm + gf.din / 2.0);
    // ox sheet leaves the post lip and reaches the fuel film surface
    let l_hit = (f.r_core - go.dn / 2.0).max(0.0) / o.tan;
    let recess = ((l_hit + c.impinge_margin) * 1e4 - 1e-9).ceil() / 1e4;
    // merged sheet: conserve axial and tangential momentum
    let half_mix = ((mo * o.u * o.tan + mf * f.u * f.tan) / (mo * o.u + mf * f.u)).atan().to_degrees();
    let d_env = 2.0 * rs_o.max(rs_f) + 2.0 * c.body_wall;
    let d_face = PACK[x[0].round() as usize - 1] * d_env;
    let (so, sf) = (smd_wl(&c.ox, &o, c.rho_gas), smd_wl(&c.fu, &f, c.rho_gas));
    let (vo, vf) = (mo / c.ox.rho, mf / c.fu.rho);
    let smd = (vo + vf) / (vo / so + vf / sf);
    let eo = tolerance_error(mo, &c.ox, go, c.xi_inlet, c.tol);
    let ef = tolerance_error(mf, &c.fu, gf, c.xi_inlet, c.tol);
    let pc = c.pc;
    let mut g = [
        c.dp_min_frac - o.dp / pc, c.dp_min_frac - f.dp / pc,
        o.dp / pc - c.dp_max_frac, f.dp / pc - c.dp_max_frac,
        (c.half_angle_min - half_mix) / 45.0, (half_mix - c.half_angle_max) / 45.0,
        (r_post + c.core_gap - f.r_core) / r_post,
        (go.dn / 2.0 - rs_o) / rs_o, (gf.dn / 2.0 - rs_f) / rs_f,
        (r_post + c.core_gap - (rs_f - gf.din)) / r_post,
        go.n * go.din / (2.0 * PI * rs_o) - 0.6, gf.n * gf.din / (2.0 * PI * rs_f) - 0.6,
        d_face / (c.dc - 2e-3) - 1.0, recess / gf.dn - 1.0,
        go.arm / (go.dn / 2.0) / c.arm_ratio_max - 1.0, gf.arm / (gf.dn / 2.0) / c.arm_ratio_max - 1.0,
    ];
    for v in g.iter_mut() {
        if !v.is_finite() { *v = 1e3 } else if v.abs() < 1e-9 { *v = 0.0 }
    }
    let mut obj = [smd * 1e6, o.dp.max(f.dp) / 1e5, eo.hypot(ef) * 100.0];
    for v in obj.iter_mut() { if !v.is_finite() { *v = 1e6 } }
    Eval { f: obj, g, ox: o, fu: f, smd_ox: so, smd_fu: sf, smd, recess, half_mix, d_face,
           rs_ox: rs_o, rs_fu: rs_f, r_post, err_ox: eo, err_fu: ef }
}

// ---------------------------------------------------------------------------
// 4. NSGA-II (Deb et al. 2002), constraint-domination
// ---------------------------------------------------------------------------
/// xoshiro256++ seeded by splitmix64
struct Rng([u64; 4]);
impl Rng {
    fn new(mut s: u64) -> Self {
        Rng(std::array::from_fn(|_| {
            s = s.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^ (z >> 31)
        }))
    }
    fn next(&mut self) -> u64 {
        let s = &mut self.0;
        let r = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        r
    }
    fn f(&mut self) -> f64 { (self.next() >> 11) as f64 / (1u64 << 53) as f64 }
    fn below(&mut self, n: usize) -> usize { (self.f() * n as f64) as usize }
    fn normal(&mut self) -> f64 {
        (-2.0 * (1.0 - self.f()).ln()).sqrt() * (2.0 * PI * self.f()).cos()
    }
}

#[derive(Clone)]
struct Ind { x: Genes, f: [f64; 3], cv: f64, rank: usize, crowd: f64 }

fn individual(x: Genes, c: &Config) -> Ind {
    let e = evaluate(&x, c);
    Ind { x, f: e.f, cv: e.g.iter().map(|v| v.max(0.0)).sum(), rank: 0, crowd: 0.0 }
}

fn dominates(a: &Ind, b: &Ind) -> bool {
    if a.cv <= 0.0 && b.cv <= 0.0 {
        a.f[0] <= b.f[0] && a.f[1] <= b.f[1] && a.f[2] <= b.f[2] && a.f != b.f
    } else {
        a.cv < b.cv
    }
}

/// Fast non-dominated sort plus crowding distance. Sets rank and crowd in place.
fn rank_and_crowd(p: &mut [Ind]) {
    let n = p.len();
    let mut beats: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut count = vec![0u32; n];
    for i in 0..n {
        for j in i + 1..n {
            if dominates(&p[i], &p[j]) { beats[i].push(j as u32); count[j] += 1 }
            else if dominates(&p[j], &p[i]) { beats[j].push(i as u32); count[i] += 1 }
        }
    }
    let mut front: Vec<usize> = (0..n).filter(|&i| count[i] == 0).collect();
    let mut level = 0;
    while !front.is_empty() {
        for &i in &front { p[i].rank = level; p[i].crowd = 0.0 }
        let mut idx = front.clone();
        for m in 0..3 {
            idx.sort_by(|&a, &b| p[a].f[m].total_cmp(&p[b].f[m]));
            let (a, b) = (idx[0], idx[idx.len() - 1]);
            let span = p[b].f[m] - p[a].f[m];
            p[a].crowd = f64::INFINITY;
            p[b].crowd = f64::INFINITY;
            if span > 0.0 {
                for w in idx.windows(3) { let d = (p[w[2]].f[m] - p[w[0]].f[m]) / span; p[w[1]].crowd += d }
            }
        }
        let mut next = Vec::new();
        for &i in &front {
            for &j in &beats[i] {
                count[j as usize] -= 1;
                if count[j as usize] == 0 { next.push(j as usize) }
            }
        }
        front = next;
        level += 1;
    }
}

/// Simulated binary crossover, polynomial mutation and element-count jump, on the grid.
fn children(a: &Genes, b: &Genes, rng: &mut Rng) -> [Genes; 2] {
    const PC: f64 = 0.9;
    const ETA_C: f64 = 15.0;
    const ETA_M: f64 = 20.0;
    const P_JUMP: f64 = 0.15;
    let mut kids = [*a, *b];
    if rng.f() <= PC {
        for k in 0..NV {
            if rng.f() > 0.5 { continue }
            let u = rng.f();
            let beta = if u <= 0.5 { 2.0 * u } else { 1.0 / (2.0 * (1.0 - u)) }.powf(1.0 / (ETA_C + 1.0));
            kids[0][k] = 0.5 * ((1.0 + beta) * a[k] + (1.0 - beta) * b[k]);
            kids[1][k] = 0.5 * ((1.0 - beta) * a[k] + (1.0 + beta) * b[k]);
        }
    }
    for c in kids.iter_mut() {
        for (v, &(_, lo, hi, st)) in c.iter_mut().zip(&GENES) {
            if rng.f() < 1.0 / NV as f64 {
                let u = rng.f();
                let d = if u < 0.5 { (2.0 * u).powf(1.0 / (ETA_M + 1.0)) - 1.0 }
                        else { 1.0 - (2.0 * (1.0 - u)).powf(1.0 / (ETA_M + 1.0)) } * (hi - lo);
                *v += d.signum() * d.abs().max(st); // always moves at least one grid step
            }
        }
        snap(c);
        // Change N and rescale lengths by sqrt(N_old/N_new), which holds velocity and dP.
        if rng.f() < P_JUMP {
            let new = (c[0] + [-2.0, -1.0, 1.0, 2.0][rng.below(4)]).clamp(GENES[0].1, GENES[0].2);
            let scale = (c[0] / new).sqrt();
            c[0] = new;
            for i in LENGTHS { c[i] *= scale }
            snap(c);
        }
    }
    kids
}

fn cmp_genes(a: &Genes, b: &Genes) -> Ordering {
    a.iter().zip(b).map(|(p, q)| p.total_cmp(q)).find(|o| o.is_ne()).unwrap_or(Ordering::Equal)
}

fn unique(p: &mut Vec<Ind>) {
    p.sort_by(|a, b| cmp_genes(&a.x, &b.x));
    p.dedup_by(|a, b| a.x == b.x);
}

fn nsga2_single(c: &Config, seed: u64) -> Vec<Ind> {
    let mut rng = Rng::new(seed);
    let mut pop: Vec<Ind> = (0..c.pop).map(|_| {
        let mut x: Genes = std::array::from_fn(|i| GENES[i].1 + rng.f() * (GENES[i].2 - GENES[i].1));
        snap(&mut x);
        individual(x, c)
    }).collect();
    rank_and_crowd(&mut pop);
    for _ in 0..c.gen {
        let pick = |rng: &mut Rng| {
            let (a, b) = (&pop[rng.below(pop.len())], &pop[rng.below(pop.len())]);
            if a.rank < b.rank || (a.rank == b.rank && a.crowd > b.crowd) { a.x } else { b.x }
        };
        let mut kids = Vec::with_capacity(2 * c.pop);
        for _ in 0..c.pop / 2 {
            let (a, b) = (pick(&mut rng), pick(&mut rng));
            for x in children(&a, &b, &mut rng) { kids.push(individual(x, c)) }
        }
        pop.append(&mut kids);
        unique(&mut pop); // no clones
        rank_and_crowd(&mut pop);
        pop.sort_by(|a, b| a.rank.cmp(&b.rank).then(b.crowd.total_cmp(&a.crowd)));
        pop.truncate(c.pop);
    }
    pop.retain(|i| i.rank == 0 && i.cv <= 0.0);
    pop
}

/// Independent restarts (in parallel), merged into one non-dominated front.
fn nsga2(c: &Config) -> Vec<Ind> {
    let seeds: Vec<u64> = (0..c.restarts as u64).map(|k| c.seed + 1000 * k).collect();
    let mut all = Vec::new();
    for batch in seeds.chunks(c.threads) {
        std::thread::scope(|s| {
            let jobs: Vec<_> = batch.iter().map(|&sd| s.spawn(move || nsga2_single(c, sd))).collect();
            for j in jobs { all.extend(j.join().expect("optimiser thread failed")) }
        });
    }
    if all.is_empty() { fail("no feasible design. Relax --dpmax, --dc or the gene limits") }
    unique(&mut all);
    rank_and_crowd(&mut all);
    all.retain(|i| i.rank == 0);
    all.sort_by(|a, b| a.f[0].total_cmp(&b.f[0]));
    all
}

/// Compromise design: smallest weighted distance to the ideal point.
fn pick(front: &[Ind], w: &[f64; 3]) -> usize {
    let lim = |m: usize| front.iter().fold((f64::MAX, f64::MIN), |(l, h), i| (l.min(i.f[m]), h.max(i.f[m])));
    let l = [lim(0), lim(1), lim(2)];
    let d = |i: &Ind| (0..3).map(|m| (w[m] * (i.f[m] - l[m].0) / (l[m].1 - l[m].0).max(1e-12)).powi(2)).sum::<f64>();
    (0..front.len()).min_by(|&a, &b| d(&front[a]).total_cmp(&d(&front[b]))).unwrap()
}

// ---------------------------------------------------------------------------
// 5. REPORT
// ---------------------------------------------------------------------------
fn percentile(v: &mut [f64], q: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    let p = q / 100.0 * (v.len() - 1) as f64;
    let i = p.floor() as usize;
    v[i] + (p - i as f64) * (v[(i + 1).min(v.len() - 1)] - v[i])
}

fn report(x: &Genes, c: &Config) -> String {
    let e = evaluate(x, c);
    let (go, gf) = unpack(x);
    let (o, f, nel, xi) = (e.ox, e.fu, x[0], c.xi_inlet);
    // forward check: feed the solved dP back in, get the flow out
    let mo = nel * flow_at_dp(o.dp, &c.ox, go, xi);
    let mf = nel * flow_at_dp(f.dp, &c.fu, gf, xi);
    let wo = nel * flow_at_dp(o.dp, &WATER, go, xi);
    let wf = nel * flow_at_dp(f.dp, &WATER, gf, xi);
    // Monte Carlo: 5000 injectors with hole errors (tol = 3 sigma) at the design dP
    let mut rng = Rng::new(c.seed + 1);
    let (mut tot, mut of_t, mut of_e) = (vec![], vec![], vec![]);
    for _ in 0..5000 {
        let (mut so, mut sf) = (0.0, 0.0);
        for _ in 0..nel as usize {
            let mut vary = |g: Geo| Geo {
                dn: g.dn + c.tol / 3.0 * rng.normal(), din: g.din + c.tol / 3.0 * rng.normal(),
                n: g.n, arm: g.arm + c.tol / 3.0 * rng.normal() };
            let a = flow_at_dp(o.dp, &c.ox, vary(go), xi);
            let b = flow_at_dp(f.dp, &c.fu, vary(gf), xi);
            so += a; sf += b;
            of_e.push(a / b);
        }
        tot.push((so + sf) * 1e3);
        of_t.push(so / sf);
    }
    let mean = tot.iter().sum::<f64>() / tot.len() as f64;
    let bar = "=".repeat(70);
    let mut s = String::new();
    macro_rules! add { ($($t:tt)*) => { writeln!(s, $($t)*).unwrap() } }
    add!("{bar}\nSELECTED INJECTOR\n{bar}");
    add!("{}, O/F {:.2}, Pc {:.2} barg ({:.2} bar abs)", c.propellants, c.of, c.pc_barg, c.pc / 1e5);
    add!("Elements             : {nel}");
    add!("Total mass flow      : {:.2} g/s (ox {:.2}, fuel {:.2})", (mo + mf) * 1e3, mo * 1e3, mf * 1e3);
    add!("Chamber / face dia   : {:.1} mm, pattern needs {:.1} mm", c.dc * 1e3, e.d_face * 1e3);
    add!("Throat dia (estimate): {:.1} mm\n", c.d_throat * 1e3);
    add!("{:<32}{:>14}{:>14}", "PER ELEMENT", "OXIDISER", "FUEL");
    for (name, a, b, p) in [
        ("Nozzle bore [mm]", go.dn * 1e3, gf.dn * 1e3, 2),
        ("Tangential hole dia [mm]", go.din * 1e3, gf.din * 1e3, 2),
        ("Number of tangential holes", go.n, gf.n, 0),
        ("Swirl arm, axis to hole CL [mm]", go.arm * 1e3, gf.arm * 1e3, 2),
        ("Vortex chamber bore [mm]", 2e3 * e.rs_ox, 2e3 * e.rs_fu, 2),
        ("Flow per element [g/s]", mo * 1e3 / nel, mf * 1e3 / nel, 2),
        ("Pressure drop [bar]", o.dp / 1e5, f.dp / 1e5, 2),
        ("Pressure drop / Pc(abs) [%]", o.dp / c.pc * 100.0, f.dp / c.pc * 100.0, 1),
        ("Manifold pressure [barg]", c.pc_barg + o.dp / 1e5, c.pc_barg + f.dp / 1e5, 2),
        ("Discharge coefficient [-]", o.cd, f.cd, 3),
        ("Swirl number, effective [-]", o.aeq, f.aeq, 2),
        ("Film thickness [mm]", o.film * 1e3, f.film * 1e3, 3),
        ("Gas core dia [mm]", 2e3 * o.r_core, 2e3 * f.r_core, 2),
        ("Free half-angle [deg]", o.half, f.half, 1),
        ("Inlet Reynolds number", o.re, f.re, 0),
        ("SMD [um]", e.smd_ox * 1e6, e.smd_fu * 1e6, 0),
        ("Flow error, worst tolerance [%]", e.err_ox * 100.0, e.err_fu * 100.0, 2),
    ] {
        add!("{name:<32}{a:>14.p$}{b:>14.p$}");
    }
    add!("\nOx post OD           : {:.2} mm", 2e3 * e.r_post);
    add!("Ox post recess       : {:.1} mm", e.recess * 1e3);
    add!("Merged half-angle    : {:.1} deg", e.half_mix);
    add!("Combined SMD         : {:.0} um\n", e.smd * 1e6);
    add!("Drilling scatter (5000 builds, +/-{:.2} mm = 3 sigma):", c.tol * 1e3);
    add!("  total flow         : {mean:.1} g/s, 95% within {:.1} to {:.1}", percentile(&mut tot, 2.5), percentile(&mut tot, 97.5));
    add!("  injector O/F       : 95% within {:.2} to {:.2}", percentile(&mut of_t, 2.5), percentile(&mut of_t, 97.5));
    add!("  single-element O/F : 95% within {:.2} to {:.2}\n", percentile(&mut of_e, 2.5), percentile(&mut of_e, 97.5));
    add!("Water cold-flow target at the same pressure drops (all elements):");
    add!("  ox side {:.1} g/s at {:.2} bar, fuel side {:.1} g/s at {:.2} bar", wo * 1e3, o.dp / 1e5, wf * 1e3, f.dp / 1e5);
    for (side, re) in [("ox", o.re), ("fuel", f.re)] {
        if !(3e3..=1e5).contains(&re) {
            add!("  WARNING: {side} inlet Re {re:.0} is outside the friction law range (3e3-1e5)");
        }
    }
    let w = (0..NG).max_by(|&a, &b| e.g[a].total_cmp(&e.g[b])).unwrap();
    add!("Tightest constraint  : {} (margin {:.3}, normalised)", CONSTRAINTS[w], -e.g[w]);
    s
}

fn save_front(path: &std::path::Path, front: &[Ind], c: &Config) -> std::io::Result<()> {
    let mut s = GENES.iter().map(|g| g.0).collect::<Vec<_>>().join(",");
    s += ",SMD_um,dP_max_bar,OF_error_pct,dP_ox_bar,dP_fuel_bar,recess_mm,half_angle_deg,pattern_dia_mm\n";
    for i in front {
        let e = evaluate(&i.x, c);
        let row: Vec<String> = i.x.iter().chain(&i.f)
            .chain(&[e.ox.dp / 1e5, e.fu.dp / 1e5, e.recess * 1e3, e.half_mix, e.d_face * 1e3])
            .map(|v| format!("{v:.3}")).collect();
        s += &(row.join(",") + "\n");
    }
    std::fs::write(path, s)
}

// ---------------------------------------------------------------------------
// 6. MAIN
// ---------------------------------------------------------------------------
fn main() -> std::io::Result<()> {
    let c = config();

    // --eval genes.csv : print objectives and constraints for given designs (cross-checks)
    if let Some(p) = std::env::args().skip_while(|a| a != "--eval").nth(1) {
        let mut out = std::io::BufWriter::new(std::io::stdout().lock());
        for line in std::io::BufReader::new(std::fs::File::open(p)?).lines() {
            let v: Vec<f64> = line?.split(',').map(|s| s.trim().parse().unwrap_or_else(|_| fail("bad gene value"))).collect();
            let x: Genes = v.try_into().unwrap_or_else(|_| fail("each line needs 9 genes"));
            let e = evaluate(&x, &c);
            let r: Vec<String> = e.f.iter().chain(&e.g).map(|v| format!("{v:e}")).collect();
            writeln!(out, "{}", r.join(","))?;
        }
        return Ok(());
    }

    let t0 = Instant::now();
    let front = nsga2(&c);
    let t_opt = t0.elapsed().as_secs_f64();
    let best = pick(&front, &c.weights);
    let text = report(&front[best].x, &c);
    let dir = std::path::Path::new(&c.out);
    std::fs::create_dir_all(dir)?;
    save_front(&dir.join("pareto_front.csv"), &front, &c)?;
    std::fs::write(dir.join("selected_design.txt"), &text)?;
    println!("{text}");
    println!("{} Pareto designs. Files saved in: {}", front.len(), dir.display());
    println!("Evaluations {} | optimiser {:.4} s | total {:.4} s | threads {}",
             c.restarts * c.pop * (c.gen + 1), t_opt, t0.elapsed().as_secs_f64(), c.threads.min(c.restarts));
    Ok(())
}
