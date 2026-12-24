"""Helpers shared by the experiment scripts (run_ba_star.py, run_epsilon_star.py)."""


def first_free_cell(workspace):
    """Bottom-left-most free cell (scan x, then y); the default start cell."""
    return min(workspace.free_cells())


def print_report(run_info, stats, extra=None, peak_memory_mb=None, environment=None):
    """Print one run's metrics in the same layout for every algorithm.

    run_info:  {"success", "error"} from evaluation.run_info.run_algorithm
    stats:     dict from evaluation.metrics.evaluate
    extra:     algorithm-specific lines, e.g. {"BM runs": 12}
    """
    print(f"  success:          {run_info['success']}" +
          (f"  ({run_info['error']})" if run_info["error"] else ""))
    for label, value in (extra or {}).items():
        print(f"  {label + ':':<18}{value}")
    print(f"  coverage:         {stats['coverage_rate'] * 100:.2f} %")
    print(f"  path length:      {stats['path_length']:.2f} cells")
    print(f"  turns:            {stats['turns']}  (total {stats['turn_angle_deg']:.0f} deg)")
    print(f"  overlap:          {stats['overlap'] * 100:.2f} %")
    print(f"  completion time:  {stats['completion_time_s']:.1f} s  (motion model)")
    print(f"  energy:           {stats['energy']:.1f} units  (motion model)")
    print(f"  computation time: {stats['computation_time_s'] * 1000:.1f} ms over {stats['steps']} steps")
    print(f"  time per step:    median {stats['step_time_median_s'] * 1000:.3f} ms, "
          f"max {stats['step_time_max_s'] * 1000:.3f} ms")
    if peak_memory_mb is not None:
        print(f"  peak memory:      {peak_memory_mb:.2f} MB  (separate run with tracemalloc)")
    if environment is not None:
        print("  environment:      " + ", ".join(f"{k} {v}" for k, v in environment.items()))
