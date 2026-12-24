"""Information about a run and the machine it ran on (for reproducibility).

Section 3.3 of the course requires recording hardware, library versions,
runtime and peak memory together with every result.
"""

import platform
import tracemalloc

import numpy


def environment():
    """Where the experiment ran: Python, numpy, operating system and CPU."""
    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
    }


def measure_peak_memory(run_function):
    """Call run_function() once under tracemalloc; return the peak memory in MB.

    tracemalloc slows Python down a lot, so this must be a SEPARATE run from
    the timed one. The algorithms are deterministic for a fixed map, start
    and seed, so the extra run repeats exactly the same path.
    The value counts memory allocated by Python while the run is active
    (maps, models, lists); it includes Python's object overhead, so compare
    how it grows with map size rather than its absolute value.
    If run_function raises, tracemalloc is still stopped and the error is re-raised.
    """
    tracemalloc.start()
    try:
        run_function()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak / 1e6


def run_algorithm(simulator, run_function):
    """Run one algorithm with the thinking-time clock; record success or failure.

    run_function() must start the algorithm (e.g. lambda: BAStar().run(robot)).
    Returns (result, info): result is what run_function returned (None if it
    failed); info = {"success": bool, "error": str} for the results table.
    RuntimeError covers IllegalMoveError and the algorithms' "did not finish" errors.
    """
    simulator.start_clock()
    try:
        result = run_function()
        info = {"success": True, "error": ""}
    except RuntimeError as error:
        result = None
        info = {"success": False, "error": f"{type(error).__name__}: {error}"}
    finally:
        simulator.stop_clock()
    return result, info
