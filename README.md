# Hi!ckathon #7, Group 38

Our project for the Hi! PARIS Hi!ckathon #7, **AI & Democracy: from parliamentary speeches to democratic insights**
(ENSTA, 27-30 November 2026), group 38.

- Task 1: an unsupervised valence and arousal score for every parliamentary speech (no labels, no pre-trained models).
- Task 2: has emotion in parliamentary speech risen? Our answer: emotional intensity in parliamentary speech rises
  clearly and robustly only in the UK Commons (about +0.11 SD per decade since 1988); in the US Congress, the French
  Sénat and the Assemblée nationale the rise is small and fragile, and changes in topic mix explain almost none of it
  anywhere.

Website: TBD: website link. Official Hi!ckathon #7 repository: TBD: official Hi!ckathon #7 repository link.

## What is where

```
notebooks/   Task 1 notebook (hickathon7_group38.ipynb), its saved parameters (params/), requirements, LIVE_CHECK.md
paper/       2-page scientific paper: Typst source, PDF, figure script and figure
whitebook/   1-page White Book: Typst source, PDF, figure script and figure
docs/        the website (static page: index.html, app.js, data/, the two PDFs, a Node test)
src/         scoring code: data cache, T0, T1, the recovered-lexicon methods T4a / T4c (all used by Task 2), and the
             training script of the T6 text student (methods_t6.py; its saved students are in notebooks/params/)
analysis/    Task 2 analysis: theme tags, analysis frames, trend models and figure scripts
figures/     Task 2 figures (PNG) and the tables behind them (data/*.json)
```

## Data

The data belong to the Hi!ckathon organisers and are not in this repository. To run anything, put the organisers'
files (`x_train_final.csv`, `x_test_final.csv`, `x_Italia.csv`, `sample_x_test.csv`, `y_test_zero.csv`,
`dictionnaire_thematiques_parlement.xlsx`) in a folder named `Dataset files` next to the repository folder:

```
some-folder/
  Dataset files/          the organisers' files
  hickathon7-group38/     this repository
```

or point the environment variable `HK_DATA` to the folder that holds them.

Environment variables (all optional):

| Variable | What it does | Default |
|---|---|---|
| `HK_DATA` | folder with the organisers' files | `../Dataset files` (next to the repository) |
| `HK_EVAL_CSV` | file scored by the notebook's Evaluation section | `sample_x_test.csv` in `HK_DATA` |
| `HK_OUT` | where the Task 2 pipeline writes its caches, scores and frames | `outputs/` in the repository (not committed) |

## Task 1: the notebook

`notebooks/hickathon7_group38.ipynb` runs top to bottom in a few seconds with `FULL_RUN = False` (the default): it
scores the organisers' 10,000-row sample with the saved parameters in `notebooks/params/`, and section 8
(Evaluation) re-runs preprocessing and inference on those 10,000 rows. The saved outputs in the notebook come from a
`FULL_RUN = True` run on the full data.

Live check, in a Python >= 3.11 environment:

```bash
pip install -r notebooks/requirements.txt
cd notebooks
python -c "import numpy, pandas, pyarrow, scipy, sklearn, nbconvert; print('env ok')"
time jupyter nbconvert --to notebook --execute hickathon7_group38.ipynb --output live_run.ipynb --ExecutePreprocessor.kernel_name=python3
head -3 outputs/predictions_sample_group38.csv && wc -l outputs/predictions_sample_group38.csv
```

The first prediction should read `295300,0.553616,0.366616` and the file should have 10,001 lines.
`notebooks/LIVE_CHECK.md` lists the full expected output and what to do if something goes wrong.

## Task 2: rerun the analysis

From the repository root, in a Python 3.12 environment (about 20 min in total on a laptop, peak memory about 6 GB):

```bash
pip install -r analysis/requirements.txt
python src/data_cache.py train test italy     # raw CSVs to parquet (outputs/cache/)
python src/run_method.py T0                   # scores (outputs/scores/)
python src/run_method.py T1
python src/methods_t4a.py                     # recovered lexicon, about 9 min
python src/methods_t4c.py
python analysis/build_full.py                 # theme tags + analysis frames (outputs/frames/), about 10 min
python analysis/full_trends.py                # F1, F2, F4, F7
python analysis/f1b_share_emotional.py
python analysis/f3_theatre.py
python analysis/f5_comparability.py
python analysis/f6_events.py
python analysis/f8_llm_style.py
python analysis/f9_sensitivity.py             # needs f1b first
python docs/build_web_data.py                 # copies the tables the website reads into docs/data/
```

The figures land in `figures/` and their tables in `figures/data/` (JSON; a CSV copy is written next to each one but
not committed). `python paper/make_paper_figure.py` and `python whitebook/make_whitebook_figure.py` redraw the paper
and White Book figures from those tables. `node docs/test_site.js` checks the website against its data.

The paper and the White Book are written in [Typst](https://typst.app): `typst compile paper/group38_paper.typ` and
`typst compile whitebook/group38_whitebook.typ`.
