# Rocket injector optimization in five languages

One engineering problem, written six times: size a rocket injector with a genetic algorithm (NSGA-II) in
**C++, Rust, Go, Julia, and Python** (once with **NumPy**, once with **Numba**), then compare speed, start-up time,
memory, and code size.

The injector is a liquid-liquid swirl coaxial design that delivers 150 g/s of LOX/RP-1 into a chamber at 5 barg.
The optimizer trades drop size, pressure drop, and sensitivity to drilling errors, over 9 variables and 16 constraints.

Paper: [Comparing Python, Numba, Julia, C++, Rust, and Go for Optimization Based Algorithms in Rocket Science](paper/Comparing_Five_Languages_for_Rocket_Optimization.pdf)

## Results

One search evaluates 180,600 designs. Times are medians on one core of a shared cloud machine.

| | C++ | Rust | Numba | Julia | Go | NumPy |
|---|---|---|---|---|---|---|
| Search time, after start-up | **0.61 s** | 0.77 s | 0.81 s | 0.85 s | 1.07 s | 3.37 s |
| First search in a new process | **0.62 s** | 0.78 s | 11.5 s | 5.0 s | 1.07 s | 3.5 s |
| Build time | 2.8 s | 1.8 s | – | – | 0.3 s | – |
| Peak memory | 7 MB | 5 MB | 253 MB | 373 MB | 7 MB | 42 MB |

![Search time by language](paper/figures/fig4_time.png)

- The five compiled versions share one algorithm and one random-number stream. They found the same Pareto front for all 20 seeds tested.
- Rust, Numba, and Julia are too close to rank firmly.
- Tuning the NumPy code gained a factor of 2.4, more than switching between any two compiled languages.
- If the physics model takes a millisecond or more per design, the optimizer language changes the run time by less than 1%.

## Run it

NumPy and Numba versions need Python 3.10 or later:

```
pip install -r requirements.txt
python src/injector_numpy.py run 200 300 3 1 1 3 front.csv
```

The arguments are population, generations, restarts, threads, seed, repeats, and output file. Every version takes the
same ones. Each repeat prints `time`, followed by the total, variation, physics, and selection times in seconds.

Build the compiled versions (any compiler that is missing is skipped), check that all versions agree, and time them:

```
bash scripts/build.sh
python scripts/benchmark.py --quick
```

| Version | Needs | Tested with |
|---|---|---|
| C++ | a C++17 compiler | GCC 13.3 |
| Rust | Rust 1.79 or later | 1.97 |
| Go | Go 1.25 or later | 1.27 |
| Julia | Julia 1.9 or later, no packages | 1.13 |
| Numba | see `requirements.txt` | 0.68 |

Only the versions in the last column were tested, on Linux. On Windows, run the build script from Git Bash.

Redraw the paper's result figures from the published data with `python scripts/make_figures.py`.

## Design an injector

`design_tool/` holds a fuller program for actual design work. It accepts other duties and propellants and reports the
chosen geometry, drilling scatter, and water cold-flow targets. The Python one also draws the element.

```
python design_tool/injector_design.py --mdot 0.150 --pc 5 --propellants LOX/Ethanol --of 1.4
```

The propellants and gas properties are assumptions. Replace them with your own before using a result.

> **Preliminary sizing only.** The model rests on ideal swirl theory and a published drop-size correlation, and has not
> been checked against test data. Cold-flow the element before any hot fire.

## Contents

| Folder | Contents |
|---|---|
| `src/` | The six benchmark programs |
| `design_tool/` | The injector design program, in Python and Rust |
| `scripts/` | Build, benchmark, and figure scripts |
| `data/` | All timings and Pareto fronts behind the paper |
| `paper/` | The paper, its LaTeX source, and figures |

## Authors

Kiran Purohit and Claude. Claude is an AI model developed by Anthropic. It wrote the code, ran the benchmarks, and
drafted the paper at the direction of Kiran Purohit.
