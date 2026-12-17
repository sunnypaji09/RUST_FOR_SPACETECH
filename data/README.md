# Benchmark data

Measured on 17 December 2026 on one cloud virtual machine (two virtual Intel Xeon cores at 2.10 GHz, Linux).

| File | Contents |
|---|---|
| `timings.csv` | Every timing, in seconds. `kind`: `warm` (one core, after start-up), `two` (two cores), `cold` (whole process, one search: use `wall`), `scale` (population sweep), `flags` (build settings) |
| `fronts.csv` | Pareto fronts for 20 seeds. The five compiled versions found the same designs, so they are stored once, as `C++` |
| `agreement.npz` | Objectives of the same 20,444 designs from all six versions (drop size in µm, pressure drop in bar, O/F error in %). The C++ array is named `Cpp` |
| `hypervolume.json` | Front quality per seed |
| `summary.json` | Build times, memory, code size, and agreement statistics |

In `timings.csv`, `variation`, `physics`, and `selection` are the parts of `total`. With two cores they add up the time of both.
