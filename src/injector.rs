//! NSGA-II swirl-coaxial injector optimizer, Rust 2021, standard library only.
//! Same algorithm and random stream as the C++, Julia and Numba versions.
//!   rustc --edition 2021 -C opt-level=3 -C target-cpu=native injector.rs -o injector_rs
//!   ./injector_rs run POP GEN RESTARTS THREADS SEED REPEATS front.csv
//!   ./injector_rs eval genes.csv out.csv
use std::f64::consts::{PI, SQRT_2};
use std::io::Write;
use std::time::Instant;

const NV: usize = 9;
const NG: usize = 16;
type Genes = [f64; NV];

// ---------------------------------------------------------------- inputs
#[derive(Clone, Copy)]
struct Liquid { rho: f64, mu: f64, sigma: f64 }
const OX: Liquid = Liquid { rho: 1134.0, mu: 1.87e-4, sigma: 0.0127 }; // LOX
const FU: Liquid = Liquid { rho: 806.0, mu: 1.60e-3, sigma: 0.0235 }; // RP-1
const PC: f64 = 5.0 * 1e5 + 1.01325e5;
const MDOT: f64 = 0.150;
const OF: f64 = 2.3;
const MDOT_OX: f64 = MDOT * OF / (1.0 + OF);
const MDOT_FU: f64 = MDOT / (1.0 + OF);
const RHO_G: f64 = PC * 22.5 / (8314.46 * 3300.0);
const DP_MIN: f64 = 0.20;
const DP_MAX: f64 = 0.60;
const HALF_MIN: f64 = 30.0;
const HALF_MAX: f64 = 50.0;
const POST_WALL: f64 = 0.6e-3;
const CORE_GAP: f64 = 0.3e-3;
const BODY_WALL: f64 = 1.5e-3;
const MARGIN: f64 = 0.5e-3;
const ARM_MAX: f64 = 3.0;
const XI: f64 = 0.5;
const TOL: f64 = 0.03e-3;
const LO: Genes = [1.0, 1.0, 0.5, 3.0, 0.5, 3.0, 0.5, 3.0, 1.0];
const HI: Genes = [12.0, 8.0, 3.0, 6.0, 8.0, 16.0, 3.0, 6.0, 10.0];
const STEP: Genes = [1.0, 0.05, 0.05, 1.0, 0.05, 0.05, 0.05, 1.0, 0.05];
const LENGTHS: [usize; 6] = [1, 2, 4, 5, 6, 8];
const PACK: [f64; 12] = [1.0, 2.0, 2.1547, 2.4142, 2.7013, 3.0, 3.0, 3.3048, 3.6131, 3.8130, 3.9238, 4.0296];

fn chamber_diameter() -> f64 { (4.0 * MDOT * 1680.0 / PC / PI).sqrt() * 7f64.sqrt() }

// ---------------------------------------------------------------- physics
#[derive(Clone, Copy)]
struct Geo { dn: f64, din: f64, n: f64, arm: f64 }
struct Swirl { dp: f64, k: f64, r_core: f64, film: f64, half: f64, tan: f64, u: f64 }

fn fill_from_a(a: f64) -> f64 {
    let mut y = 1.0;
    for _ in 0..60 {
        let step = (y * y * (a * y + SQRT_2) - SQRT_2) / (y * (3.0 * a * y + 2.0 * SQRT_2));
        y -= step;
        if step.abs() < 1e-14 { break }
    }
    y * y
}

fn swirler(mdot: f64, q: &Liquid, g: Geo) -> Swirl {
    let (rn, rin) = (g.dn / 2.0, g.din / 2.0);
    let re = 4.0 * mdot / (PI * q.mu * g.n.sqrt() * g.din);
    let lam = 0.3164 / re.sqrt().sqrt();
    let aeq = g.arm * rn / (g.n * rin * rin + 0.5 * lam * g.arm * (g.arm - rn).max(0.0));
    let phi = fill_from_a(aeq);
    let cd = phi * (phi / (2.0 - phi)).sqrt();
    let (an, ai) = (PI * rn * rn, g.n * PI * rin * rin);
    let ca = cd * an;
    let k = (1.0 / (ca * ca) + XI / (ai * ai)) / (2.0 * q.rho);
    let s = (1.0 - phi).sqrt();
    let (t, s1) = (2.0 * cd * aeq, 1.0 + s);
    let tan = t / (s1 * s1 - t * t).max(1e-9).sqrt();
    Swirl { dp: k * mdot * mdot, k, r_core: s * rn, film: rn * (1.0 - s),
            half: tan.atan() * (180.0 / PI), tan, u: mdot / (q.rho * phi * an) }
}

fn smd(l: &Liquid, s: &Swirl) -> f64 {
    let tc = s.film * (s.half * (PI / 180.0)).cos();
    4.52 * (l.sigma * l.mu * l.mu / (RHO_G * s.dp * s.dp)).powf(0.25) * tc.powf(0.25)
        + 0.39 * (l.sigma * l.rho / (RHO_G * s.dp)).powf(0.25) * tc.powf(0.75)
}

fn tolerance_error(mdot: f64, l: &Liquid, g: Geo) -> f64 {
    let mut total = 0.0;
    for (a, b, c) in [(TOL, 0.0, 0.0), (0.0, TOL, 0.0), (0.0, 0.0, TOL)] {
        let hi = swirler(mdot, l, Geo { dn: g.dn + a, din: g.din + b, n: g.n, arm: g.arm + c }).k;
        let lo = swirler(mdot, l, Geo { dn: g.dn - a, din: g.din - b, n: g.n, arm: g.arm - c }).k;
        let e = 0.25 * (hi / lo).ln();
        total += e * e;
    }
    total.sqrt()
}

/// Returns objectives, constraints (feasible when <= 0) and the total violation.
fn evaluate(x: &Genes, dc: f64) -> ([f64; 3], [f64; NG], f64) {
    let a = Geo { dn: x[1] * 1e-3, din: x[2] * 1e-3, n: x[3], arm: x[4] * 1e-3 };
    let b = Geo { dn: x[5] * 1e-3, din: x[6] * 1e-3, n: x[7], arm: x[8] * 1e-3 };
    let (mo, mf) = (MDOT_OX / x[0], MDOT_FU / x[0]);
    let (o, q) = (swirler(mo, &OX, a), swirler(mf, &FU, b));
    let post = a.dn / 2.0 + POST_WALL;
    let (rso, rsf) = (a.arm + a.din / 2.0, b.arm + b.din / 2.0);
    let hit = (q.r_core - a.dn / 2.0).max(0.0) / o.tan;
    let recess = ((hit + MARGIN) * 1e4 - 1e-9).ceil() / 1e4;
    let half = ((mo * o.u * o.tan + mf * q.u * q.tan) / (mo * o.u + mf * q.u)).atan() * (180.0 / PI);
    let face = PACK[x[0].round() as usize - 1] * (2.0 * rso.max(rsf) + 2.0 * BODY_WALL);
    let (vo, vf) = (mo / OX.rho, mf / FU.rho);
    let d32 = (vo + vf) / (vo / smd(&OX, &o) + vf / smd(&FU, &q));
    let err = tolerance_error(mo, &OX, a).hypot(tolerance_error(mf, &FU, b));
    let mut g = [
        DP_MIN - o.dp / PC, DP_MIN - q.dp / PC, o.dp / PC - DP_MAX, q.dp / PC - DP_MAX,
        (HALF_MIN - half) / 45.0, (half - HALF_MAX) / 45.0, (post + CORE_GAP - q.r_core) / post,
        (a.dn / 2.0 - rso) / rso, (b.dn / 2.0 - rsf) / rsf, (post + CORE_GAP - (rsf - b.din)) / post,
        a.n * a.din / (2.0 * PI * rso) - 0.6, b.n * b.din / (2.0 * PI * rsf) - 0.6,
        face / (dc - 2e-3) - 1.0, recess / b.dn - 1.0,
        a.arm / (a.dn / 2.0) / ARM_MAX - 1.0, b.arm / (b.dn / 2.0) / ARM_MAX - 1.0];
    let mut f = [d32 * 1e6, o.dp.max(q.dp) / 1e5, err * 100.0];
    let mut cv = 0.0;
    for v in g.iter_mut() {
        if !v.is_finite() { *v = 1e3 } else if v.abs() < 1e-9 { *v = 0.0 }
        cv += v.max(0.0);
    }
    for v in f.iter_mut() { if !v.is_finite() { *v = 1e6 } }
    (f, g, cv)
}

// ---------------------------------------------------------------- NSGA-II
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
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        r
    }
    fn f(&mut self) -> f64 { (self.next() >> 11) as f64 / 9007199254740992.0 }
    fn below(&mut self, n: usize) -> usize { (self.f() * n as f64) as usize }
}

fn snap(x: &mut Genes) {
    for k in 0..NV {
        x[k] = (LO[k] + ((x[k] - LO[k]) / STEP[k]).round_ties_even() * STEP[k]).clamp(LO[k], HI[k]);
    }
}

/// Grid index as one integer, in lexicographic order.
fn key_of(x: &Genes) -> i64 {
    (0..NV).fold(0, |key, k| {
        key * (((HI[k] - LO[k]) / STEP[k]).round_ties_even() as i64 + 1) + ((x[k] - LO[k]) / STEP[k]).round_ties_even() as i64
    })
}

#[derive(Clone, Default)]
struct Pop { x: Vec<Genes>, f: Vec<[f64; 3]>, cv: Vec<f64>, rank: Vec<i32>, crowd: Vec<f64> }
impl Pop {
    fn len(&self) -> usize { self.x.len() }
    fn resize(&mut self, n: usize) {
        self.x.resize(n, [0.0; NV]); self.f.resize(n, [0.0; 3]); self.cv.resize(n, 0.0);
        self.rank.resize(n, 0); self.crowd.resize(n, 0.0);
    }
    fn keep_best(&self) -> Pop {
        let mut q = Pop::default();
        for i in 0..self.len() {
            if self.rank[i] == 0 && self.cv[i] <= 0.0 { q.x.push(self.x[i]); q.f.push(self.f[i]); q.cv.push(self.cv[i]) }
        }
        q.resize(q.x.len());
        q
    }
}

#[derive(Default)]
struct Work { beats: Vec<i32>, nb: Vec<i32>, count: Vec<i32>, front: Vec<i32>, next: Vec<i32>, idx: Vec<i32>, key: Vec<i64> }

fn dominates(p: &Pop, i: usize, j: usize) -> bool {
    if p.cv[i] <= 0.0 && p.cv[j] <= 0.0 {
        let (a, b) = (&p.f[i], &p.f[j]);
        a[0] <= b[0] && a[1] <= b[1] && a[2] <= b[2] && (a[0] < b[0] || a[1] < b[1] || a[2] < b[2])
    } else {
        p.cv[i] < p.cv[j]
    }
}

fn rank_and_crowd(p: &mut Pop, w: &mut Work) {
    let n = p.len();
    w.beats.resize(n * n, 0);
    w.nb.clear(); w.nb.resize(n, 0);
    w.count.clear(); w.count.resize(n, 0);
    for i in 0..n {
        for j in i + 1..n {
            if dominates(p, i, j) { w.beats[i * n + w.nb[i] as usize] = j as i32; w.nb[i] += 1; w.count[j] += 1 }
            else if dominates(p, j, i) { w.beats[j * n + w.nb[j] as usize] = i as i32; w.nb[j] += 1; w.count[i] += 1 }
        }
    }
    w.front.clear();
    w.front.extend((0..n as i32).filter(|&i| w.count[i as usize] == 0));
    let mut level = 0;
    while !w.front.is_empty() {
        for &i in &w.front { p.rank[i as usize] = level; p.crowd[i as usize] = 0.0 }
        w.idx.clone_from(&w.front);
        for m in 0..3 {
            let f = &p.f;
            w.idx.sort_by(|&a, &b| f[a as usize][m].total_cmp(&f[b as usize][m]));
            let (a, b) = (w.idx[0] as usize, w.idx[w.idx.len() - 1] as usize);
            let span = f[b][m] - f[a][m];
            p.crowd[a] = f64::INFINITY;
            p.crowd[b] = f64::INFINITY;
            if span > 0.0 {
                for t in w.idx.windows(3) { p.crowd[t[1] as usize] += (f[t[2] as usize][m] - f[t[0] as usize][m]) / span }
            }
        }
        w.next.clear();
        for &i in &w.front {
            let i = i as usize;
            for &j in &w.beats[i * n..i * n + w.nb[i] as usize] {
                w.count[j as usize] -= 1;
                if w.count[j as usize] == 0 { w.next.push(j) }
            }
        }
        std::mem::swap(&mut w.front, &mut w.next);
        level += 1;
    }
}

fn children(a: &Genes, b: &Genes, r: &mut Rng) -> [Genes; 2] {
    let mut kids = [*a, *b];
    if r.f() <= 0.9 {
        for k in 0..NV {
            if r.f() > 0.5 { continue }
            let u = r.f();
            let base = if u <= 0.5 { 2.0 * u } else { 1.0 / (2.0 * (1.0 - u)) };
            let beta = base.powf(1.0 / 16.0);
            kids[0][k] = 0.5 * ((1.0 + beta) * a[k] + (1.0 - beta) * b[k]);
            kids[1][k] = 0.5 * ((1.0 - beta) * a[k] + (1.0 + beta) * b[k]);
        }
    }
    for c in kids.iter_mut() {
        for k in 0..NV {
            if r.f() < 1.0 / NV as f64 {
                let u = r.f();
                let t = if u < 0.5 { (2.0 * u).powf(1.0 / 21.0) - 1.0 } else { 1.0 - (2.0 * (1.0 - u)).powf(1.0 / 21.0) };
                let d = t * (HI[k] - LO[k]);
                c[k] += d.abs().max(STEP[k]).copysign(d);
            }
        }
        snap(c);
        if r.f() < 0.15 {
            let new = (c[0] + [-2.0, -1.0, 1.0, 2.0][r.below(4)]).clamp(LO[0], HI[0]);
            let scale = (c[0] / new).sqrt();
            c[0] = new;
            for i in LENGTHS { c[i] *= scale }
            snap(c);
        }
    }
    kids
}

/// Sort by key and drop duplicates.
fn unique_by_key(p: &Pop, out: &mut Pop, w: &mut Work) {
    w.key.clear();
    w.key.extend(p.x.iter().map(key_of));
    w.idx.clear();
    w.idx.extend(0..p.len() as i32);
    let key = &w.key;
    w.idx.sort_by_key(|&i| key[i as usize]);
    w.idx.dedup_by_key(|i| key[*i as usize]);
    out.resize(w.idx.len());
    for (m, &i) in w.idx.iter().enumerate() {
        let i = i as usize;
        out.x[m] = p.x[i]; out.f[m] = p.f[i]; out.cv[m] = p.cv[i];
    }
}

fn search(n: usize, gen: usize, seed: u64, phase: &mut [f64; 3]) -> Pop {
    let dc = chamber_diameter();
    let (mut r, mut w) = (Rng::new(seed), Work::default());
    let (mut p, mut all, mut uniq) = (Pop::default(), Pop::default(), Pop::default());
    p.resize(n);
    for i in 0..n {
        for k in 0..NV { p.x[i][k] = LO[k] + r.f() * (HI[k] - LO[k]) }
        snap(&mut p.x[i]);
        (p.f[i], _, p.cv[i]) = evaluate(&p.x[i], dc);
    }
    rank_and_crowd(&mut p, &mut w);
    for _ in 0..gen {
        let t0 = Instant::now();
        let pick = |r: &mut Rng| {
            let (i, j) = (r.below(n), r.below(n));
            if p.rank[i] < p.rank[j] || (p.rank[i] == p.rank[j] && p.crowd[i] > p.crowd[j]) { i } else { j }
        };
        all.clone_from(&p);
        all.resize(2 * n);
        for k in (0..n).step_by(2) {
            let (a, b) = (pick(&mut r), pick(&mut r));
            [all.x[n + k], all.x[n + k + 1]] = children(&p.x[a], &p.x[b], &mut r);
        }
        let t1 = Instant::now();
        for i in n..2 * n { (all.f[i], _, all.cv[i]) = evaluate(&all.x[i], dc) }
        let t2 = Instant::now();
        unique_by_key(&all, &mut uniq, &mut w);
        rank_and_crowd(&mut uniq, &mut w);
        w.idx.clear();
        w.idx.extend(0..uniq.len() as i32);
        let (rank, crowd) = (&uniq.rank, &uniq.crowd);
        w.idx.sort_by(|&a, &b| {
            let (a, b) = (a as usize, b as usize);
            rank[a].cmp(&rank[b]).then(crowd[b].total_cmp(&crowd[a]))
        });
        for (i, &j) in w.idx[..n].iter().enumerate() {
            let j = j as usize;
            p.x[i] = uniq.x[j]; p.f[i] = uniq.f[j]; p.cv[i] = uniq.cv[j]; p.rank[i] = rank[j]; p.crowd[i] = crowd[j];
        }
        let t3 = Instant::now();
        for (s, d) in phase.iter_mut().zip([t1 - t0, t2 - t1, t3 - t2]) { *s += d.as_secs_f64() }
    }
    p
}

/// Independent restarts, merged into one front.
fn nsga2(n: usize, gen: usize, restarts: usize, threads: usize, seed: u64, phase: &mut [f64; 3]) -> Pop {
    let ids: Vec<u64> = (0..restarts as u64).collect();
    let (mut all, mut u, mut w) = (Pop::default(), Pop::default(), Work::default());
    for batch in ids.chunks(threads) {
        std::thread::scope(|s| {
            let jobs: Vec<_> = batch.iter().map(|&k| s.spawn(move || {
                let mut ph = [0.0; 3];
                (search(n, gen, seed + 1000 * k, &mut ph).keep_best(), ph)
            })).collect();
            for j in jobs {
                let (q, ph) = j.join().expect("search thread failed");
                all.x.extend(q.x); all.f.extend(q.f);
                for (a, b) in phase.iter_mut().zip(ph) { *a += b }
            }
        });
    }
    all.resize(all.x.len());
    unique_by_key(&all, &mut u, &mut w);
    rank_and_crowd(&mut u, &mut w);
    let q = u.keep_best();
    let mut idx: Vec<usize> = (0..q.len()).collect();
    idx.sort_by(|&a, &b| q.f[a][0].total_cmp(&q.f[b][0]));
    Pop { x: idx.iter().map(|&i| q.x[i]).collect(), f: idx.iter().map(|&i| q.f[i]).collect(), ..Pop::default() }
}

fn join(v: &[f64]) -> String { v.iter().map(|x| format!("{x:e}")).collect::<Vec<_>>().join(",") }

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a.first().map(String::as_str) {
        Some("run") if a.len() == 8 => {
            let mut front = Pop::default();
            for _ in 0..a[6].parse::<usize>()? {
                let mut ph = [0.0; 3];
                let t0 = Instant::now();
                front = nsga2(a[1].parse()?, a[2].parse()?, a[3].parse()?, a[4].parse()?, a[5].parse()?, &mut ph);
                println!("time {:.6} {:.6} {:.6} {:.6}", t0.elapsed().as_secs_f64(), ph[0], ph[1], ph[2]);
            }
            let mut h = std::io::BufWriter::new(std::fs::File::create(&a[7])?);
            for (x, f) in front.x.iter().zip(&front.f) { writeln!(h, "{},{}", join(x), join(f))? }
        }
        Some("eval") if a.len() == 3 => {
            let mut h = std::io::BufWriter::new(std::fs::File::create(&a[2])?);
            for line in std::fs::read_to_string(&a[1])?.lines() {
                let v = line.split(',').map(str::parse).collect::<Result<Vec<f64>, _>>()?;
                let x: Genes = v.try_into().map_err(|_| "each line needs 9 genes")?;
                let (f, g, _) = evaluate(&x, chamber_diameter());
                writeln!(h, "{},{}", join(&f), join(&g))?;
            }
        }
        _ => return Err("usage: run POP GEN RESTARTS THREADS SEED REPEATS out.csv | eval in.csv out.csv".into()),
    }
    Ok(())
}
