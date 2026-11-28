"""Folders used by the Task 2 scripts.

HK_DATA: the organisers' files (default: a folder named "Dataset files" next to the repository, as for the notebook).
HK_OUT: everything the pipeline builds from them (default: outputs/ in the repository; never committed).
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("HK_DATA", os.path.join(os.path.dirname(ROOT), "Dataset files"))
OUT = os.environ.get("HK_OUT", os.path.join(ROOT, "outputs"))
CACHE = os.path.join(OUT, "cache")      # parquet copies of the raw CSVs (src/data_cache.py)
SCORES = os.path.join(OUT, "scores")    # per-speech scores T0, T1, T4c (src/)
FRAMES = os.path.join(OUT, "frames")    # theme tags and analysis frames (analysis/build_full.py)
