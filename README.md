# OCPP_Grid

This python project is made for the grid version of Online Coverage Path Planning. It simulate physical grid workspace and a simple robot attached with a short-range lidar sensor. Algorithms (BA*, epsilon*, C*,...) will receive information from robot and guide it to cover every reachable free cell of the workspace.

![Demo](experiments/results/epsilon_star_test.gif)

## Algorithms

| Algorithm | Idea | Details |
|---|---|---|
| BA* | BM movement, A*SPT backtracking | [README](algorithms/ba_star/README.md) |
| ε* | ETM + MAPS | [README](algorithms/epsilon_star/README.md) |
| C* | planned | – |
| TRO | planned | – |
## Quick start

```powershell
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

python -m experiments.run_ba_star          # BA* on maps/test.bmp
python -m experiments.run_epsilon_star     # epsilon* on maps/test.bmp
pytest                                     # tests
```

Add `--help` to any run command to see its options.

## Project structure

```
algorithms/       BA*, epsilon*, shared A*
navigation/       geometry, path following
robot/            robot body (move, go_to, lidar)
world/            true map + simulator
evaluation/       coverage, path length, turns
experiments/      run scripts (figures → experiments/results/)
visualization.py  figures and animations
tests/            pytest
```

## Architecture

![Module call diagram](docs/images/architecture.png)

- Algorithms never read the true map: only robot commands and lidar scans.
- The simulator keeps the true pose and rejects illegal moves.
- The robot does not have access to the true map

## Results (maps/test.bmp, start (1, 1))

| Algorithm | Path length | Turns | Coverage |
|---|---|---|---|
| BA* (euclidean) | 791.99 | 132 | 100% |
| BA* (astar) | 749.89 | 136 | 100% |
| ε* | … | … | … |

**Authors:** Tran Dai Nghia, Nguyen Doan Phuc An, Phan Nhat Minh