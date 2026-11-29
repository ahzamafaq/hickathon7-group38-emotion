# Live code check (group 38)

The check asks for preprocessing and inference on 10,000 rows, live. The notebook does this in section 8
(Evaluation), starting from the raw `sample_x_test.csv`. With `FULL_RUN = False` (the default) the whole notebook
runs in a few seconds, so we just run all of it from a fresh kernel. It needs no internet, no big file and no cache.

## The commands

The organisers' files must sit in a folder named `Dataset files` next to the repository folder, because the notebook
reads `../../Dataset files/` (or see "Data location" below). Run from the repository root, in a Python >= 3.11
environment with `notebooks/requirements.txt` installed:

```bash
cd notebooks

# 1. Check that the environment imports everything
python -c "import lightgbm, numpy, pandas, pyarrow, scipy, sklearn, nbconvert; print('env ok')"

# 2. Run the notebook top to bottom in a fresh kernel, timed (FULL_RUN = False)
time jupyter nbconvert --to notebook --execute hickathon7_group38.ipynb --output live_run.ipynb --ExecutePreprocessor.kernel_name=python3

# 3. Print the output of the Evaluation section (plain text) and the predictions file
python -c "import nbformat; nb = nbformat.read('live_run.ipynb', 4); i = next(k for k, c in enumerate(nb.cells) if c.source.startswith('## 8.')); [print(o.get('text') or o['data']['text/plain']) for c in nb.cells[i:] if c.cell_type == 'code' for o in c.outputs]"
head -3 outputs/predictions_sample_group38.csv && wc -l outputs/predictions_sample_group38.csv
md5 -q outputs/predictions_sample_group38.csv      # on Linux: md5sum outputs/predictions_sample_group38.csv
```

- `--ExecutePreprocessor.kernel_name=python3` runs the notebook in the kernel of the environment you are in. The
  notebook's metadata names the kernel of our own environment (`hk38`), which other machines do not have.
- Data location: if the data folder is somewhere else, run `export HK_DATA="/path/to/Dataset files"` before step 2
  (or set `DATA_DIR_OVERRIDE` in section 0).
- Only the first 10,000 lines: the notebook reads at most `EVAL_NROWS = 10000` lines of the input file (section 0),
  as `pd.read_csv(path, nrows=10000)` would. To run on the organisers' `train.csv`: `export HK_EVAL_CSV=/path/to/train.csv`
  before running; section 8 then prints `Evaluation: 10,000 rows from train.csv ...`.
- Another input file: `export HK_EVAL_CSV=/path/to/their.csv` before step 2 makes section 8 run on that file (it
  needs the same columns as the organisers' files). If the data folder has no `sample_x_test.csv`, sections 1-7 use
  it too.
- To run it interactively instead of step 2: `jupyter lab hickathon7_group38.ipynb`, pick the Python 3 kernel, then
  Kernel > Restart Kernel and Run All Cells, and scroll to section 8.

## What a correct output looks like (10,000 rows, final method F)

- Step 2 prints `env ok`.
- Step 3 prints two `[NbConvertApp]` lines (converting, then writing `live_run.ipynb`), one harmless
  `[IPKernelApp] WARNING | Kernel is running over TCP without encryption ...` line (local kernel, ignore it), and a
  total time of about 15 s (rehearsal from a fresh clone: `real 15.37`). The parameters folder `params/` is
  135 MB (the F4 text students are most of it).
- Step 4 prints, in this order:
  - `valid: predictions_sample_group38.csv (10,000 rows), columns and id order as expected, finite, not constant`;
  - `Preprocessing: NaN filled 0, unknown source 0, texts cleaned 2,538, video placeholders 25`;
  - the timing table. Every method line must say `loaded t0_params.json` / `loaded t1_params.json` /
    `loaded t4c_params.json` / `loaded final.json`. F takes about 5 s (its text students and word lists), T4c about
    0.5 s, T0 and T1 about 0.01 s or less (the table below explains any other line);
  - the statistics table: valence mean 0.4788, sd 0.0725, min 0.0526, max 0.9874; arousal mean 0.5135,
    sd 0.0790, min 0.2243, max 1.0062. F is not clipped to [0, 1], so a few values above 1 (or below 0) are expected;
  - `Evaluation: 10,000 rows from sample_x_test.csv to outputs/predictions_sample_group38.csv (F) in 6.40 s;
    kernel peak memory so far 634 MB` (all four methods; time and memory vary a little);
  - the first five predictions (295300: 0.4364 / 0.3959, ...);
  - the "same answer" table (T0, T1, T4c, F): all zeros, `ids_compared` 10000. With another input file it
    prints `No id of <file> occurs in sections 1-7: nothing to compare (expected for a new file).`
- In section 6 (step 4 does not print it) the gate tables are headed "diagnostic on 10,000 TRAIN rows (not a
  verdict)", and T1 and F may read "not met" on the procedural gate there. This is expected: the sample holds
  train rows, whose procedural formulas differ from the test ones. The verdicts on the 372,812 test rows are in the
  notebook as submitted (saved from a FULL_RUN): T0, T1, T4c and F pass every gate. F passes 15 of the 18 minimal
  pairs there (F3 passed 12, F2 15).
- The predictions file, and its md5:

```
id,valence_chunks_weighted_mean,arousal_chunks_weighted_mean
295300,0.436351,0.395863
598326,0.402756,0.602027
   10001 outputs/predictions_sample_group38.csv
e4167518f52ff7afe6681ede5efc5e8e
```

These values are for the final method F, built from upload F4 (`FINAL_METHOD` in section 0). With
`FINAL_METHOD = "T4c"` the first row is `295300,0.553616,0.366616` (md5 `b62d442259e16fec6f82d8cb24288406`); with
`FINAL_METHOD = "T1"` `295300,0.552386,0.370061`. Rehearse again at Sun 14:00,
after the last change, from a fresh clone of `main` once the `notebook` branch is merged.

The saved FULL_RUN (28 Nov 22:12, 17 min 11 s, kernel peak about 5.3 GB; F alone 682 s on the 1,242,708 rows)
wrote section 7's `group38_submission_F.csv`. It matches the uploaded `group38_F4_features_final.csv`: same ids and
order, max abs diff 1e-6 (one unit of the 6th decimal) on 68,720 valence and 31,376 arousal values of 372,812, equal
elsewhere. The solver wrote F4 from its stored score vectors, and the x0 scores recomputed from the raw files match
those vectors only to a few 1e-7 before rounding (`src/final_model.py --check` reports 1.12e-6 / 7.8e-7 against the
rounded file).

## If something goes wrong

| Symptom | Meaning / fix |
|---|---|
| `No such kernel named hk38` | add `--ExecutePreprocessor.kernel_name=python3` to step 2 (the notebook names our own kernel) |
| section 0 prints `MISSING sample_x_test.csv` and section 1 stops | the data folder is not `../../Dataset files`: `export HK_DATA="/path/to/Dataset files"` (or set `DATA_DIR_OVERRIDE`) and rerun step 3. `MISSING` on train / test / template is normal in quick mode (they are `FULL_RUN only`) |
| section 0 stops with `FileNotFoundError ... notebooks/outputs` | the notebook was run as a script from outside `notebooks/`: `cd "$LIVE/notebooks"` first (nbconvert and Jupyter always run it in its own folder) |
| the coaches give their own 10,000-row file | `export HK_EVAL_CSV=/path/to/their.csv` and rerun step 3. This also works if their folder has no `sample_x_test.csv` (then set `HK_DATA` to that folder too) |
| a timing line says `re-fitted on 10,000 rows` | a JSON file of T0, T1 or T4c is missing from `params/`, so it was re-fitted on the rows at hand (valid predictions, slightly different). Check that `notebooks/params/` came with the clone |
| a timing line says `SKIPPED: ...` | a comparison method (T0 or T1) could not run, for example because its parameter file is missing. The final method's file is still written and validated |
| `RuntimeError: the final method F cannot run: FileNotFoundError: params/final_features/final.json is missing ...`, or `RuntimeError: T4c cannot run and later steps need it: ... No such file ... t4a_lexicon_en.json` | a file the final method needs (F reads T4c and every file in `params/final_features/` and its subfolders `valence_ext/`, `valence_F2/`, `celled_A/`, `push2/`) is missing from `params/` (the message names it): restore `notebooks/params/` from git |
| `RuntimeError: the final method F cannot run: KeyError: "final.json uses the external score ..."` | `final.json` names an x0 score that `EXTERNAL_SCORES` (5.3) does not have, so it is not F4's `final.json`: restore `notebooks/params/final_features/` from git |
| `ModuleNotFoundError: No module named 'lightgbm'` (first code cell) | the env lacks LightGBM, which F uses to apply its saved "!" models: install `requirements.txt` (last row) |
| the predictions file has the right first row but another md5, or a wrong first row | a file in `params/final_features/` differs from git (for example a missing `excl_transfer_fold*.txt`, which F would not notice): `git status notebooks/params` and restore it |
| `UserWarning: ... rows have a blank or unknown source` | those rows are scored with pooled parameters (the mean of the four parliaments) and the run goes on |
| on HFactory or in JupyterLab, with the data somewhere else | add a first cell `%env HK_DATA=/path/to/data` (or set `DATA_DIR_OVERRIDE` in section 0), then Restart Kernel and Run All Cells |
| the environment is broken | `uv venv .venv-live --python 3.12 && uv pip install --python .venv-live/bin/python -r requirements.txt` (internet once; 3.11 worked before F was added, not retested since), then use `.venv-live/bin/jupyter` with `--ExecutePreprocessor.kernel_name=python3`. In `jupyter lab` from that env, pick the kernel Python 3 (ipykernel), not `hk38` (it points to the broken our environment) |

## Where F's parameters come from

F's code reads everything from `notebooks/params/final_features/`: the atoms and their coefficients, each family's
columns, transforms, weights and test-row constants, the PL constants (`perlang_spec.json`), the small "!" models and
the subfolders of the x0 scores. The columns that section 1 loads for F also come from `final.json` (and from the
frozen `final_V.json` models in the subfolders). `probe_weights.json` (the solver's weight per upload) is only shown
in 5.3.

The folder was written by `python src/final_model.py --export <final>.csv --params <folder>` from the solver's final
file and checked with `python src/final_model.py --check "$HK_DATA/x_test_final.csv" <final>.csv --params <folder>`
(the README, "Task 1: how the final model was built", lists the steps and what they need). The code already handles
any number of families and atoms (`d0:`, `raw:`, `zlang:`, `x0:`, `fr_centred`, `one`) and more small models. A model
family has `"columns": null` and a `file_map`, and its files are `<family>_features.json` and `<family>_fold*.txt`
(LightGBM models, scored as the clipped logit of the mean fold probability). The x0 scores of F are in
`EXTERNAL_SCORES` (5.3): `V_S` skeleton text student, `V_C` ceremony against conflict, `V_L` scaling by length, `negV`,
`absV`, `celled_A`, and the second round's sitting mood, text students and cue lists (files in
`final_features/push2/`). A new x0 score needs one function `f(df, folder, inputs)` added there (`inputs` holds the FR
flag, the known shapes and a cache); without it F stops with an error naming the atom.
