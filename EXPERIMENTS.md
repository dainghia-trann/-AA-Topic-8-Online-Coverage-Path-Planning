# Running the experiments (E1-E11)

Everything runs from the project root (the folder with `README.md`).
Results go to `results/<experiment>/`; tables and figures for the report go to `results/report/`.

## 1. Set up a computer (once)

Works on any Windows, Linux or macOS computer with Python 3.10 or newer.

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
pytest                              # all tests should pass
```

Copy the whole project folder (including `maps/`) to the other computer, or clone the Git repository there.
The maps and `starts.csv` files are part of the project, so every computer runs exactly the same instances.

## 2. Maps (already made; only needed again if you change them)

```powershell
python -m experiments.make_random_maps ...           # main, scaling, tiny sets (see the scripts' --help)
python -m experiments.select_houseexpo_maps --json-dir ..\HouseExpo\HouseExpo\json
python -m experiments.make_adversarial_maps
python -m experiments.make_starts --maps maps/main maps/scaling maps/indoor maps/tiny maps/adversarial
```

## 3. Run

```powershell
python -m experiments.batch --list                   # experiments and number of jobs
python -m experiments.batch E1 --limit 20            # pilot: 20 jobs, check that everything works
python -m experiments.batch E1                       # all jobs, all CPU cores but one
python -m experiments.batch E4 --workers 2           # scaling: fewer workers = cleaner timing
python -m experiments.exact_optimum                  # E7: exact optimum of the tiny maps
python -m experiments.profile_methods                # E5: profiling
```

* **Stopping is safe.** Every finished job is written to `runs.csv` at once. Run the same command again and it continues where it stopped.
* **Progress** is printed every 10 jobs with an estimate of the time left.
* **Keep the computer awake** (Windows: Settings > System > Power > Sleep = Never while running).
* **Order:** E1 first (main result), then E4, E7, E8, then E3, E6 and E11.

### Several computers

Split the jobs, then merge the results folders:

```powershell
# computer A                                    # computer B
python -m experiments.batch E1 --part 1/2       python -m experiments.batch E1 --part 2/2

# afterwards, on one computer, with B's results copied to other_pc\results:
python -m experiments.batch --merge results/E1 other_pc/results/E1
```

`environment.json` keeps the hardware and versions of every computer that ran jobs (needed in the report).
Note that computation times from different computers are not directly comparable: run E4 (scaling, where time is the result) on one computer.

## 4. Tables and figures

```powershell
python -m analysis.analyze E1 E3 E4 E6 E7 E8 E11     # or: all
python -m analysis.analyze all --out ..\Report\generated
```

Each table is saved as `.tex` (to `\input` in the report) and `.csv`; figures as `.pdf`.
E2 (coverage over time) and E9 (start positions) are produced together with E1.

## Experiments

| Exp. | Command | Jobs | What it is |
|---|---|---|---|
| E1 | `batch E1` | 13,000 | main comparison, 100 random 40x40 maps; BA*, BCD on 5 starts, eps*, C* on 2 starts |
| E2 | from E1 | - | coverage over time |
| E3 | `batch E3` | 7,000 | 100 HouseExpo maps; eps*, C* on 1 start |
| E4 | `batch E4 --workers 2` | 4,040 | scaling 10x10 to 160x160, with peak memory |
| E5 | `profile_methods` | - | profiling |
| E6 | `batch E6` | 3,003 | design-choice ablations at lidar 3 (needs E1 for the comparison) |
| E7 | `batch E7` + `exact_optimum` | 3,100 | optimality gap on tiny maps |
| E8 | `batch E8` | 496 | comb maps |
| E9 | from E1 | - | start sensitivity |
| E10 | `batch E10` | - | BA* on grid copies of the paper's maps (put them in `maps/paper/` first) |
| E11 | `batch E11` | 4,026 | sensor range: lidar 1 and 5 for BA*, eps*, C* (lidar 3 from E1) |

Settings (lidar range, seeds, which starts) are in `experiments/configs.py`; the methods in `experiments/methods.py`.
