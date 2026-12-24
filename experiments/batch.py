"""Batch runner: run an experiment's jobs in parallel and save the results.

From the project root:
    python -m experiments.batch --list                    # experiments and job counts
    python -m experiments.batch E1                        # run E1 with all CPU cores but one
    python -m experiments.batch E1 --workers 4            # choose the number of processes
    python -m experiments.batch E1 --limit 20             # only the first 20 jobs (pilot run)
    python -m experiments.batch E4 --workers 2            # fewer workers = cleaner timing
    python -m experiments.batch E1 --part 1/2             # split the jobs over 2 computers
    python -m experiments.batch --merge results/E1 other_pc/results/E1   # combine results

Output (results/<experiment>/):
    runs.csv          one row per finished job (written immediately, so nothing is lost)
    curves.csv        coverage-over-time per job (path length at 1%, 2%, ..., 100%)
    environment.json  Python, numpy, OS and CPU of every computer that ran jobs

Resuming: jobs already in runs.csv are skipped, so after a stop (Ctrl+C, power
cut, closed laptop) just run the same command again.
Several computers: give each one a different --part (1/2 and 2/2), copy the
results folders together, then --merge them.
"""

import argparse
import csv
import json
import multiprocessing
import os
import platform
import time
from pathlib import Path

from evaluation.run_info import environment
from experiments.configs import EXPERIMENTS
from experiments.jobs import CURVE_LEVELS, density_from_name, estimated_cost, job_id, run_job
from experiments.methods import METHODS
from world.workspace import load_bmp_map

RESULTS = Path(os.environ.get("OCPP_RESULTS", "results"))   # set OCPP_RESULTS to write elsewhere


def read_starts(folder):
    """{map file name: [(label, x, y), ...]} from <folder>/starts.csv."""
    starts = {}
    with open(Path(folder) / "starts.csv", newline="") as f:
        for row in csv.DictReader(f):
            starts.setdefault(row["map"], []).append((row["label"], int(row["x"]), int(row["y"])))
    return starts


def build_jobs(name):
    """All jobs of one experiment, in a fixed order."""
    config = EXPERIMENTS[name]
    folder = Path(config["maps"])
    if not (folder / "starts.csv").exists():
        raise SystemExit(f"{folder}/starts.csv not found: make the maps and run experiments.make_starts first")
    starts = read_starts(folder)
    jobs = []
    for map_name in sorted(starts):
        if config.get("filter") and config["filter"] not in map_name:
            continue
        ws = load_bmp_map(folder / map_name)
        seeds_cfg = config["seeds"]
        for method, lidar, wanted in config["runs"]:
            if METHODS[method]["randomized"]:
                seeds = seeds_cfg.get(ws.width, [0]) if isinstance(seeds_cfg, dict) else seeds_cfg
            else:
                seeds = [0]
            for label, x, y in starts[map_name]:
                if wanted != "all" and label not in wanted:
                    continue
                for seed in seeds:
                    job = {"experiment": name, "map_set": folder.name, "map": map_name,
                           "map_path": str(folder / map_name), "width": ws.width, "height": ws.height,
                           "density": density_from_name(map_name), "start_label": label,
                           "start_x": x, "start_y": y, "method": method,
                           "algorithm": METHODS[method]["algorithm"], "lidar_range": lidar,
                           "seed": seed, "memory": bool(config.get("memory"))}
                    job["job_id"] = job_id(job)
                    jobs.append(job)
    return jobs


def done_ids(csv_path):
    if not csv_path.exists():
        return set()
    with open(csv_path, newline="") as f:
        return {row["job_id"] for row in csv.DictReader(f)}


def append_row(csv_path, row):
    """Append one row; write the header first if the file is new."""
    new = not csv_path.exists() or csv_path.stat().st_size == 0
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def save_environment(out_dir, workers):
    path = out_dir / "environment.json"
    records = json.loads(path.read_text()) if path.exists() else []
    record = environment()
    record.update({"machine": platform.node(), "workers": workers,
                   "logical_cpus": os.cpu_count(), "started": time.strftime("%Y-%m-%d %H:%M:%S")})
    records.append(record)
    path.write_text(json.dumps(records, indent=2))


def run(name, workers, limit=None, part=None):
    out_dir = RESULTS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_csv, curves_csv = out_dir / "runs.csv", out_dir / "curves.csv"

    jobs = build_jobs(name)
    if part:                                         # e.g. "2/3": every 3rd job starting at the 2nd
        k, n = map(int, part.split("/"))
        jobs = jobs[k - 1::n]
    finished = done_ids(runs_csv)
    todo = [j for j in jobs if j["job_id"] not in finished]
    already = len(jobs) - len(todo)
    todo.sort(key=estimated_cost, reverse=True)      # long jobs first: workers end together
    if limit:
        todo = todo[:limit]
    print(f"{name}: {len(jobs)} jobs, {already} already done, {len(todo)} to run with {workers} worker(s)")
    if not todo:
        return
    save_environment(out_dir, workers)

    started, failures = time.time(), 0
    with multiprocessing.Pool(workers) as pool:
        for i, (row, curve) in enumerate(pool.imap_unordered(run_job, todo), 1):
            append_row(runs_csv, row)
            append_row(curves_csv, curve)
            failures += not row["success"]
            if i % 10 == 0 or i == len(todo):
                elapsed = time.time() - started
                left = elapsed / i * (len(todo) - i)
                print(f"  {i}/{len(todo)} done, {failures} failed, "
                      f"{elapsed / 60:.1f} min so far, about {left / 60:.1f} min left", flush=True)


def merge(target, sources):
    """Add the rows of other results folders to `target`, skipping jobs it already has."""
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    for name in ("runs.csv", "curves.csv"):
        have = done_ids(target / name)
        added = 0
        for source in sources:
            path = Path(source) / name
            if not path.exists():
                continue
            with open(path, newline="") as f:
                for row in csv.DictReader(f):
                    if row["job_id"] not in have:
                        append_row(target / name, row)
                        have.add(row["job_id"])
                        added += 1
        print(f"{target / name}: added {added} rows")
    envs = json.loads((target / "environment.json").read_text()) if (target / "environment.json").exists() else []
    for source in sources:
        path = Path(source) / "environment.json"
        if path.exists():
            envs += json.loads(path.read_text())
    (target / "environment.json").write_text(json.dumps(envs, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", nargs="?", help="E1, E3, E4, E6, E7, E8 or E10")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--limit", type=int, default=None, help="run at most this many jobs (pilot)")
    parser.add_argument("--part", default=None, help="k/n: run only part k of n (several computers)")
    parser.add_argument("--list", action="store_true", help="list experiments and job counts")
    parser.add_argument("--merge", nargs="+", metavar="FOLDER", help="TARGET SOURCE...: merge results folders")
    args = parser.parse_args()

    if args.merge:
        merge(args.merge[0], args.merge[1:])
    elif args.list:
        for name, config in EXPERIMENTS.items():
            try:
                count = len(build_jobs(name))
            except SystemExit as missing:
                count = f"- ({missing})"
            print(f"{name}: {count} jobs  {config['note']}")
    elif args.experiment:
        run(args.experiment, args.workers, args.limit, args.part)
    else:
        parser.print_help()


if __name__ == "__main__":                # required on Windows: worker processes import this file
    main()
