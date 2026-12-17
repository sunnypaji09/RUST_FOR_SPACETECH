// NSGA-II swirl-coaxial injector optimizer, Go, standard library only.
// Same algorithm and random stream as the C++, Rust, Julia and Numba versions.
//
//	GOAMD64=v3 go build -o injector_go injector.go
//	./injector_go run POP GEN RESTARTS THREADS SEED REPEATS front.csv
//	./injector_go eval genes.csv out.csv
//
// Go may fuse a multiply and an add into one rounding on some CPUs. An explicit
// float64() around a product forbids that, so results match the other languages.
package main

import (
	"bufio"
	"cmp"
	"fmt"
	"log"
	"math"
	"math/bits"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	nv = 9
	ng = 16
)

type genes [nv]float64

// ---------------------------------------------------------------- inputs
type liquid struct{ rho, mu, sigma float64 }

var (
	ox = liquid{1134.0, 1.87e-4, 0.0127} // LOX
	fu = liquid{806.0, 1.60e-3, 0.0235}  // RP-1
)

// Variables, not constants: Go evaluates constants exactly, the other languages in float64.
var (
	five, mdot, of = 5.0, 0.150, 2.3
	pc             = float64(five*1e5) + 1.01325e5
	mdotOx         = mdot * of / (1.0 + of)
	mdotFu         = mdot / (1.0 + of)
	tGas           = 3300.0
	rhoG           = pc * 22.5 / (8314.46 * tGas)
	dc             = math.Sqrt(4.0*mdot*1680.0/pc/math.Pi) * math.Sqrt(7.0)
)

const (
	pi        float64 = math.Pi
	sqrt2     float64 = math.Sqrt2
	dpMin     float64 = 0.20
	dpMax     float64 = 0.60
	halfMin   float64 = 30.0
	halfMax   float64 = 50.0
	postWall  float64 = 0.6e-3
	coreGap   float64 = 0.3e-3
	bodyWall  float64 = 1.5e-3
	margin    float64 = 0.5e-3
	armMax    float64 = 3.0
	xi        float64 = 0.5
	tol       float64 = 0.03e-3
	degPerRad float64 = 180.0 / math.Pi
	radPerDeg float64 = math.Pi / 180.0
	twoPow53  float64 = 9007199254740992.0
)

var (
	lo      = genes{1, 1, .5, 3, .5, 3, .5, 3, 1}
	hi      = genes{12, 8, 3, 6, 8, 16, 3, 6, 10}
	step    = genes{1, .05, .05, 1, .05, .05, .05, 1, .05}
	lengths = [6]int{1, 2, 4, 5, 6, 8}
	pack    = [12]float64{1, 2, 2.1547, 2.4142, 2.7013, 3, 3, 3.3048, 3.6131, 3.8130, 3.9238, 4.0296}
	jumps   = [4]float64{-2, -1, 1, 2}
)

// ---------------------------------------------------------------- physics
type geo struct{ dn, din, n, arm float64 }
type swirl struct{ dp, k, rCore, film, half, tan, u float64 }

func fillFromA(a float64) float64 {
	y := 1.0
	for i := 0; i < 60; i++ {
		s := (float64(y*y*(float64(a*y)+sqrt2)) - sqrt2) / (y * (float64(3.0*a*y) + 2.0*sqrt2))
		y -= s
		if math.Abs(s) < 1e-14 {
			break
		}
	}
	return y * y
}

func swirler(mdot float64, q *liquid, g geo) swirl {
	rn, rin := g.dn/2.0, g.din/2.0
	re := 4.0 * mdot / (pi * q.mu * math.Sqrt(g.n) * g.din)
	lam := 0.3164 / math.Sqrt(math.Sqrt(re))
	aeq := g.arm * rn / (float64(g.n*rin*rin) + float64(0.5*lam*g.arm*max(g.arm-rn, 0.0)))
	phi := fillFromA(aeq)
	cd := phi * math.Sqrt(phi/(2.0-phi))
	an, ai := pi*rn*rn, g.n*pi*rin*rin
	ca := cd * an
	k := (1.0/(ca*ca) + xi/(ai*ai)) / (2.0 * q.rho)
	s := math.Sqrt(1.0 - phi)
	t, s1 := 2.0*cd*aeq, 1.0+s
	tan := t / math.Sqrt(max(float64(s1*s1)-float64(t*t), 1e-9))
	return swirl{k * mdot * mdot, k, s * rn, rn * (1.0 - s), math.Atan(tan) * degPerRad, tan,
		mdot / (q.rho * phi * an)}
}

func smd(l *liquid, s *swirl) float64 {
	tc := s.film * math.Cos(s.half*radPerDeg)
	return float64(4.52*math.Pow(l.sigma*l.mu*l.mu/(rhoG*s.dp*s.dp), 0.25)*math.Pow(tc, 0.25)) +
		float64(0.39*math.Pow(l.sigma*l.rho/(rhoG*s.dp), 0.25)*math.Pow(tc, 0.75))
}

func toleranceError(mdot float64, l *liquid, g geo) float64 {
	total := 0.0
	for _, d := range [3][3]float64{{tol, 0, 0}, {0, tol, 0}, {0, 0, tol}} {
		up := swirler(mdot, l, geo{g.dn + d[0], g.din + d[1], g.n, g.arm + d[2]}).k
		dn := swirler(mdot, l, geo{g.dn - d[0], g.din - d[1], g.n, g.arm - d[2]}).k
		e := 0.25 * math.Log(up/dn)
		total += float64(e * e)
	}
	return math.Sqrt(total)
}

// evaluate fills objectives f and constraints g (feasible when <= 0) and returns the total violation.
func evaluate(x *genes, f *[3]float64, g *[ng]float64) float64 {
	a := geo{x[1] * 1e-3, x[2] * 1e-3, x[3], x[4] * 1e-3}
	b := geo{x[5] * 1e-3, x[6] * 1e-3, x[7], x[8] * 1e-3}
	mo, mf := mdotOx/x[0], mdotFu/x[0]
	o, q := swirler(mo, &ox, a), swirler(mf, &fu, b)
	post := a.dn/2.0 + postWall
	rso, rsf := a.arm+a.din/2.0, b.arm+b.din/2.0
	hit := max(q.rCore-a.dn/2.0, 0.0) / o.tan
	recess := math.Ceil(float64((hit+margin)*1e4)-1e-9) / 1e4
	half := math.Atan((float64(mo*o.u*o.tan)+float64(mf*q.u*q.tan))/(float64(mo*o.u)+float64(mf*q.u))) * degPerRad
	face := pack[int(math.Round(x[0]))-1] * (float64(2.0*max(rso, rsf)) + 2.0*bodyWall)
	vo, vf := mo/ox.rho, mf/fu.rho
	d32 := (vo + vf) / (vo/smd(&ox, &o) + vf/smd(&fu, &q))
	err := math.Hypot(toleranceError(mo, &ox, a), toleranceError(mf, &fu, b))
	*g = [ng]float64{dpMin - o.dp/pc, dpMin - q.dp/pc, o.dp/pc - dpMax, q.dp/pc - dpMax,
		(halfMin - half) / 45.0, (half - halfMax) / 45.0, (post + coreGap - q.rCore) / post,
		(a.dn/2.0 - rso) / rso, (b.dn/2.0 - rsf) / rsf, (post + coreGap - (rsf - b.din)) / post,
		a.n*a.din/(2.0*pi*rso) - 0.6, b.n*b.din/(2.0*pi*rsf) - 0.6,
		face/(dc-2e-3) - 1.0, recess/b.dn - 1.0,
		a.arm/(a.dn/2.0)/armMax - 1.0, b.arm/(b.dn/2.0)/armMax - 1.0}
	*f = [3]float64{d32 * 1e6, max(o.dp, q.dp) / 1e5, err * 100.0}
	cv := 0.0
	for i, v := range g {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			g[i] = 1e3
		} else if math.Abs(v) < 1e-9 {
			g[i] = 0
		}
		cv += max(g[i], 0.0)
	}
	for i, v := range f {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			f[i] = 1e6
		}
	}
	return cv
}

// ---------------------------------------------------------------- NSGA-II
type rng [4]uint64 // xoshiro256++ seeded by splitmix64

func newRng(seed uint64) *rng {
	var r rng
	for i := range r {
		seed += 0x9E3779B97F4A7C15
		z := seed
		z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
		z = (z ^ (z >> 27)) * 0x94D049BB133111EB
		r[i] = z ^ (z >> 31)
	}
	return &r
}

func (s *rng) f() float64 {
	r := bits.RotateLeft64(s[0]+s[3], 23) + s[0]
	t := s[1] << 17
	s[2] ^= s[0]
	s[3] ^= s[1]
	s[1] ^= s[2]
	s[0] ^= s[3]
	s[2] ^= t
	s[3] = bits.RotateLeft64(s[3], 45)
	return float64(r>>11) / twoPow53
}
func (s *rng) below(n int) int { return int(s.f() * float64(n)) }

func clamp(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func snap(x *genes) {
	for k := range x {
		x[k] = clamp(lo[k]+float64(math.RoundToEven((x[k]-lo[k])/step[k])*step[k]), lo[k], hi[k])
	}
}

// keyOf returns the grid index as one integer, in lexicographic order.
func keyOf(x *genes) int64 {
	var key int64
	for k := range x {
		key = key*(int64(math.RoundToEven((hi[k]-lo[k])/step[k]))+1) + int64(math.RoundToEven((x[k]-lo[k])/step[k]))
	}
	return key
}

type pop struct {
	x     []genes
	f     [][3]float64
	cv    []float64
	rank  []int32
	crowd []float64
}

func newPop(n int) *pop {
	return &pop{make([]genes, n), make([][3]float64, n), make([]float64, n), make([]int32, n), make([]float64, n)}
}

type work struct {
	beats, nb, count, front, next, idx []int32
	key                                []int64
}

func newWork(n int) *work {
	return &work{beats: make([]int32, n*n), nb: make([]int32, n), count: make([]int32, n), key: make([]int64, n)}
}

// better is split out so that the compiler can inline both functions.
func better(a, b *[3]float64) bool {
	return a[0] <= b[0] && a[1] <= b[1] && a[2] <= b[2] && *a != *b
}

func dominates(p *pop, i, j int) bool {
	if p.cv[i] <= 0 && p.cv[j] <= 0 {
		return better(&p.f[i], &p.f[j])
	}
	return p.cv[i] < p.cv[j]
}

// rankAndCrowd sets rank and crowding distance of the first n members.
func rankAndCrowd(p *pop, n int, w *work) {
	nb, count := w.nb[:n], w.count[:n]
	clear(nb)
	clear(count)
	for i := 0; i < n; i++ {
		for j := i + 1; j < n; j++ {
			if dominates(p, i, j) {
				w.beats[i*n+int(nb[i])] = int32(j)
				nb[i]++
				count[j]++
			} else if dominates(p, j, i) {
				w.beats[j*n+int(nb[j])] = int32(i)
				nb[j]++
				count[i]++
			}
		}
	}
	w.front = w.front[:0]
	for i, c := range count {
		if c == 0 {
			w.front = append(w.front, int32(i))
		}
	}
	for level := int32(0); len(w.front) > 0; level++ {
		for _, i := range w.front {
			p.rank[i], p.crowd[i] = level, 0
		}
		w.idx = append(w.idx[:0], w.front...)
		idx := w.idx
		for m := 0; m < 3; m++ {
			slices.SortStableFunc(idx, func(a, b int32) int { return cmp.Compare(p.f[a][m], p.f[b][m]) })
			a, b := idx[0], idx[len(idx)-1]
			span := p.f[b][m] - p.f[a][m]
			p.crowd[a], p.crowd[b] = math.Inf(1), math.Inf(1)
			if span > 0 {
				for k := 1; k+1 < len(idx); k++ {
					p.crowd[idx[k]] += (p.f[idx[k+1]][m] - p.f[idx[k-1]][m]) / span
				}
			}
		}
		w.next = w.next[:0]
		for _, i := range w.front {
			for _, j := range w.beats[int(i)*n : int(i)*n+int(nb[i])] {
				count[j]--
				if count[j] == 0 {
					w.next = append(w.next, j)
				}
			}
		}
		w.front, w.next = w.next, w.front
	}
}

func children(a, b, c0, c1 *genes, r *rng) {
	*c0, *c1 = *a, *b
	if r.f() <= 0.9 {
		for k := 0; k < nv; k++ {
			if r.f() > 0.5 {
				continue
			}
			u := r.f()
			base := 2.0 * u
			if u > 0.5 {
				base = 1.0 / (2.0 * (1.0 - u))
			}
			beta := math.Pow(base, 1.0/16.0)
			c0[k] = 0.5 * (float64((1.0+beta)*a[k]) + float64((1.0-beta)*b[k]))
			c1[k] = 0.5 * (float64((1.0-beta)*a[k]) + float64((1.0+beta)*b[k]))
		}
	}
	for _, c := range [2]*genes{c0, c1} {
		for k := 0; k < nv; k++ {
			if r.f() < 1.0/float64(nv) {
				u := r.f()
				var t float64
				if u < 0.5 {
					t = math.Pow(2.0*u, 1.0/21.0) - 1.0
				} else {
					t = 1.0 - math.Pow(2.0*(1.0-u), 1.0/21.0)
				}
				d := t * (hi[k] - lo[k])
				c[k] += math.Copysign(max(math.Abs(d), step[k]), d)
			}
		}
		snap(c)
		if r.f() < 0.15 {
			n := clamp(c[0]+jumps[r.below(4)], lo[0], hi[0])
			scale := math.Sqrt(c[0] / n)
			c[0] = n
			for _, i := range lengths {
				c[i] *= scale
			}
			snap(c)
		}
	}
}

// iota32 returns s resized to n and filled with 0..n-1.
func iota32(s []int32, n int) []int32 {
	s = s[:0]
	for i := 0; i < n; i++ {
		s = append(s, int32(i))
	}
	return s
}

// uniqueByKey sorts by key, drops duplicates and returns the number kept.
func uniqueByKey(p, out *pop, n int, w *work) int {
	key := w.key[:n]
	for i := range key {
		key[i] = keyOf(&p.x[i])
	}
	w.idx = iota32(w.idx, n)
	slices.SortStableFunc(w.idx, func(a, b int32) int { return cmp.Compare(key[a], key[b]) })
	m := 0
	for k, i := range w.idx {
		if k > 0 && key[i] == key[w.idx[k-1]] {
			continue
		}
		out.x[m], out.f[m], out.cv[m] = p.x[i], p.f[i], p.cv[i]
		m++
	}
	return m
}

type result struct {
	x     []genes
	f     [][3]float64
	phase [3]float64
}

func search(n, gen int, seed uint64) (res result) {
	r, w := newRng(seed), newWork(2*n)
	p, all, uniq := newPop(n), newPop(2*n), newPop(2*n)
	var g [ng]float64
	for i := range p.x {
		for k := range lo {
			p.x[i][k] = lo[k] + float64(r.f()*(hi[k]-lo[k]))
		}
		snap(&p.x[i])
		p.cv[i] = evaluate(&p.x[i], &p.f[i], &g)
	}
	rankAndCrowd(p, n, w)
	pick := func() int {
		i := r.below(n)
		j := r.below(n)
		if p.rank[i] < p.rank[j] || (p.rank[i] == p.rank[j] && p.crowd[i] > p.crowd[j]) {
			return i
		}
		return j
	}
	for it := 0; it < gen; it++ {
		t0 := time.Now()
		copy(all.x, p.x)
		copy(all.f, p.f)
		copy(all.cv, p.cv)
		for k := 0; k < n; k += 2 {
			a := pick()
			b := pick()
			children(&p.x[a], &p.x[b], &all.x[n+k], &all.x[n+k+1], r)
		}
		t1 := time.Now()
		for i := n; i < 2*n; i++ {
			all.cv[i] = evaluate(&all.x[i], &all.f[i], &g)
		}
		t2 := time.Now()
		m := uniqueByKey(all, uniq, 2*n, w)
		rankAndCrowd(uniq, m, w)
		w.idx = iota32(w.idx, m)
		slices.SortStableFunc(w.idx, func(a, b int32) int {
			if c := cmp.Compare(uniq.rank[a], uniq.rank[b]); c != 0 {
				return c
			}
			return cmp.Compare(uniq.crowd[b], uniq.crowd[a])
		})
		for i := range p.x {
			j := w.idx[i]
			p.x[i], p.f[i], p.cv[i], p.rank[i], p.crowd[i] = uniq.x[j], uniq.f[j], uniq.cv[j], uniq.rank[j], uniq.crowd[j]
		}
		t3 := time.Now()
		res.phase[0] += t1.Sub(t0).Seconds()
		res.phase[1] += t2.Sub(t1).Seconds()
		res.phase[2] += t3.Sub(t2).Seconds()
	}
	for i := range p.x {
		if p.rank[i] == 0 && p.cv[i] <= 0 {
			res.x, res.f = append(res.x, p.x[i]), append(res.f, p.f[i])
		}
	}
	return res
}

// nsga2 runs independent restarts and merges them into one front.
func nsga2(n, gen, restarts, threads int, seed uint64) (out result) {
	runs := make([]result, restarts)
	for b := 0; b < restarts; b += threads {
		var wg sync.WaitGroup
		for k := b; k < min(b+threads, restarts); k++ {
			wg.Go(func() { runs[k] = search(n, gen, seed+1000*uint64(k)) })
		}
		wg.Wait()
	}
	all := &pop{}
	for _, q := range runs {
		all.x, all.f = append(all.x, q.x...), append(all.f, q.f...)
		for j := range out.phase {
			out.phase[j] += q.phase[j]
		}
	}
	n = len(all.x)
	all.cv = make([]float64, n)
	u, w := newPop(n), newWork(n)
	m := uniqueByKey(all, u, n, w)
	rankAndCrowd(u, m, w)
	var best []int
	for i := 0; i < m; i++ {
		if u.rank[i] == 0 {
			best = append(best, i)
		}
	}
	slices.SortStableFunc(best, func(a, b int) int { return cmp.Compare(u.f[a][0], u.f[b][0]) })
	for _, i := range best {
		out.x, out.f = append(out.x, u.x[i]), append(out.f, u.f[i])
	}
	return out
}

func row(h *bufio.Writer, parts ...[]float64) {
	s := make([]string, 0, nv+ng)
	for _, p := range parts {
		for _, v := range p {
			s = append(s, strconv.FormatFloat(v, 'g', -1, 64))
		}
	}
	fmt.Fprintln(h, strings.Join(s, ","))
}

func create(path string) (*bufio.Writer, func()) {
	h, err := os.Create(path)
	if err != nil {
		log.Fatal(err)
	}
	b := bufio.NewWriter(h)
	return b, func() {
		if err := b.Flush(); err != nil {
			log.Fatal(err)
		}
		h.Close()
	}
}

func main() {
	a := os.Args[1:]
	switch {
	case len(a) == 8 && a[0] == "run":
		var v [6]int
		for i := range v {
			n, err := strconv.Atoi(a[i+1])
			if err != nil {
				log.Fatal(err)
			}
			v[i] = n
		}
		var front result
		for rep := 0; rep < v[5]; rep++ {
			t0 := time.Now()
			front = nsga2(v[0], v[1], v[2], v[3], uint64(v[4]))
			fmt.Printf("time %.6f %.6f %.6f %.6f\n", time.Since(t0).Seconds(), front.phase[0], front.phase[1], front.phase[2])
		}
		h, done := create(a[7])
		for i := range front.x {
			row(h, front.x[i][:], front.f[i][:])
		}
		done()
	case len(a) == 3 && a[0] == "eval":
		data, err := os.ReadFile(a[1])
		if err != nil {
			log.Fatal(err)
		}
		h, done := create(a[2])
		for _, line := range strings.Fields(string(data)) {
			var x genes
			var f [3]float64
			var g [ng]float64
			for i, c := range strings.Split(line, ",") {
				if x[i], err = strconv.ParseFloat(c, 64); err != nil {
					log.Fatal(err)
				}
			}
			evaluate(&x, &f, &g)
			row(h, f[:], g[:])
		}
		done()
	default:
		log.Fatal("usage: run POP GEN RESTARTS THREADS SEED REPEATS out.csv | eval in.csv out.csv")
	}
}
