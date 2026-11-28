"""Common helpers for the Group 38 scoring code: paths, column families and a run tracker.

Every script in ``src/`` imports its paths from here so that nothing is hard-coded twice.
HK_DATA: the organisers' files (default: a folder named "Dataset files" next to the repository, as for the notebook).
HK_OUT: everything built from them (default: outputs/ in the repository; never committed).
The tracker measures wall time and peak resident memory (psutil sampling thread) so that each run can be
reported (frugality section of the paper).
"""
from __future__ import annotations

import os
import resource
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import psutil

REPO = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("HK_DATA", str(REPO.parent / "Dataset files")))
OUT = Path(os.environ.get("HK_OUT", str(REPO / "outputs")))
CACHE = OUT / "cache"
ARTIFACTS = OUT / "scores"
PARAMS_DIR = OUT / "params"
SUBMISSIONS = OUT / "submissions"

RAW_FILES = {
    "train": RAW / "x_train_final.csv",
    "test": RAW / "x_test_final.csv",
    "italy": RAW / "x_Italia.csv",
}
TEMPLATE = RAW / "y_test_zero.csv"
TARGET_COLS = ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]
NON_NUMERIC = ["id", "clean_text", "date", "source"]


def column_family(col: str) -> str:
    """Return the family name of a numeric column (used for NaN-rate tables and feature selection).

    Families follow the prefixes of the organisers' feature dictionary: ``nrc``, ``ctx``, ``glove``,
    ``native``, ``en`` and ``style`` (everything else: length, punctuation, binary cues).
    """
    for prefix in ("nrc_", "ctx_", "glove_", "native_", "en_"):
        if col.startswith(prefix):
            return prefix[:-1]
    return "style"


@contextmanager
def track(label: str, interval: float = 0.25):
    """Measure wall time and peak RSS (MB) of the enclosed block.

    Yields a dict that is filled on exit with ``runtime_s``, ``peak_rss_mb`` (psutil sampling of this process
    and its children) and ``maxrss_mb`` (``getrusage`` high-water mark of this process). Prints a one-line summary.
    """
    proc = psutil.Process()
    stats = {"label": label, "peak_rss_mb": 0.0}
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            try:
                rss = proc.memory_info().rss
                for ch in proc.children(recursive=True):
                    try:
                        rss += ch.memory_info().rss
                    except psutil.Error:
                        pass
                stats["peak_rss_mb"] = max(stats["peak_rss_mb"], rss / 2**20)
            except psutil.Error:
                pass
            stop.wait(interval)

    th = threading.Thread(target=sample, daemon=True)
    t0 = time.time()
    c0 = _cpu_seconds(proc)
    th.start()
    try:
        yield stats
    finally:
        stop.set()
        th.join()
        stats["runtime_s"] = time.time() - t0
        stats["cpu_s"] = _cpu_seconds(proc) - c0
        stats["energy_wh"] = green_algorithms_wh(stats["runtime_s"], stats["cpu_s"], stats["peak_rss_mb"])
        # ru_maxrss is in bytes on macOS, kilobytes on Linux
        mx = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        stats["maxrss_mb"] = mx / 2**20 if mx > 2**31 or os.uname().sysname == "Darwin" else mx / 1024
        print(f"[track] {label}: {stats['runtime_s']:.1f} s wall, {stats['cpu_s']:.1f} s CPU, peak RSS "
              f"{stats['peak_rss_mb']:.0f} MB (maxrss {stats['maxrss_mb']:.0f} MB), ~{stats['energy_wh']:.3f} Wh",
              flush=True)


# Green Algorithms (Lannelongue et al. 2021): E = t * (n_c * P_c * u_c + mem_GB * 0.3725 W/GB) * PUE.
# n_c * u_c is replaced by the measured CPU time / wall time. P_CORE_W is an ASSUMPTION (Apple does not publish a
# per-core TDP for the M4); PUE = 1 (a laptop, no data centre).
P_CORE_W = 5.0
P_MEM_W_PER_GB = 0.3725
PUE = 1.0


def green_algorithms_wh(wall_s: float, cpu_s: float, peak_mb: float) -> float:
    """Energy estimate in Wh from measured CPU seconds, wall time and peak memory (Green Algorithms formula)."""
    joules = (cpu_s * P_CORE_W + wall_s * (peak_mb / 1024) * P_MEM_W_PER_GB) * PUE
    return joules / 3600.0


def _cpu_seconds(proc) -> float:
    """User + system CPU seconds of this process and its (live) children."""
    t = proc.cpu_times()
    total = t.user + t.system + getattr(t, "children_user", 0.0) + getattr(t, "children_system", 0.0)
    for ch in proc.children(recursive=True):
        try:
            ct = ch.cpu_times()
            total += ct.user + ct.system
        except psutil.Error:
            pass
    return total
