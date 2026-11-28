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
python -c "import numpy, pandas, pyarrow, scipy, sklearn, nbconvert; print('env ok')"

# 2. Run the notebook top to bottom in a fresh kernel, timed (FULL_RUN = False)
time jupyter nbconvert --to notebook --execute hickathon7_group38.ipynb --output live_run.ipynb --ExecutePreprocessor.kernel_name=python3

# 3. Print the output of the Evaluation section (plain text) and the predictions file
python -c "import nbformat; nb = nbformat.read('live_run.ipynb', 4); i = next(k for k, c in enumerate(nb.cells) if c.source.startswith('## 8.')); [print(o.get('text') or o['data']['text/plain']) for c in nb.cells[i:] if c.cell_type == 'code' for o in c.outputs]"
head -3 outputs/predictions_sample_group38.csv && wc -l outputs/predictions_sample_group38.csv
```

- `--ExecutePreprocessor.kernel_name=python3` runs the notebook in the kernel of the environment you are in. The
  notebook's metadata names the kernel of our own environment (`hk38`), which other machines do not have.
- Data location: if the data folder is somewhere else, run `export HK_DATA="/path/to/Dataset files"` before step 2
  (or set `DATA_DIR_OVERRIDE` in section 0).
- Another input file: `export HK_EVAL_CSV=/path/to/their.csv` before step 2 makes section 8 run on that file (it
  needs the same columns as the organisers' files). If the data folder has no `sample_x_test.csv`, sections 1-7 use
  it too.
- To run it interactively instead of step 2: `jupyter lab hickathon7_group38.ipynb`, pick the Python 3 kernel, then
  Kernel > Restart Kernel and Run All Cells, and scroll to section 8.

## What a correct output looks like (10,000 rows)

- Step 1 prints `env ok`.
- Step 2 prints two `[NbConvertApp]` lines (converting, then writing `live_run.ipynb`), possibly one harmless
  `[IPKernelApp] WARNING | Kernel is running over TCP without encryption ...` line (local kernel, ignore it), and a
  total time of about 7-8 s on a laptop.
- Step 3 prints, in this order:
  - `valid: predictions_sample_group38.csv (10,000 rows), columns and id order as expected, finite, not constant`;
  - `Preprocessing: NaN filled 0, unknown source 0, texts cleaned 2,538, video placeholders 25`;
  - the timing table. Every method line must say `loaded t0_params.json` / `loaded t1_params.json` /
    `loaded t4c_params.json` / `loaded t6_params.json`. T6 takes about 2 s, T4c about 0.5 s, T0 and T1 about
    0.01 s (the table below explains any other line);
  - the statistics table: valence mean 0.5802, sd 0.0587, min 0.154, max 0.9122; arousal mean 0.4595,
    sd 0.0443, min 0.175, max 0.8066;
  - `Evaluation: 10,000 rows from sample_x_test.csv to outputs/predictions_sample_group38.csv (T4c) in 2.5 s;
    kernel peak memory so far 672 MB` (all four methods; time and memory vary a little);
  - the first five predictions (295300: 0.5536 / 0.3666, ...);
  - the "same answer" table (T0, T1, T4c, T6): all zeros, `ids_compared` 10000. With another input file it prints
    `No id of <file> occurs in sections 1-7: nothing to compare (expected for a new file).`
- In section 6 (step 3 does not print it) the gate tables are headed "diagnostic on 10,000 TRAIN rows (not a
  verdict)", and T1 reads "not met" on the procedural gate there. This is expected: the sample holds train rows,
  whose procedural formulas differ from the test ones. The verdicts on the 372,812 test rows are in the notebook as
  submitted (saved from a FULL_RUN), where T0, T1, T4c and T6 pass every gate.
- The predictions file:

```
id,valence_chunks_weighted_mean,arousal_chunks_weighted_mean
295300,0.553616,0.366616
598326,0.565727,0.470819
   10001 outputs/predictions_sample_group38.csv
```

These values are for the final method T4c (`FINAL_METHOD` in section 0). With `FINAL_METHOD = "T1"` the first row
is `295300,0.552386,0.370061`.

## If something goes wrong

| Symptom | Meaning / fix |
|---|---|
| `No such kernel named hk38` | add `--ExecutePreprocessor.kernel_name=python3` to step 2 (in JupyterLab, pick the Python 3 kernel) |
| `No such kernel named python3` | the environment has no Jupyter kernel: `pip install -r requirements.txt` (it includes `ipykernel`) |
| section 0 prints `MISSING sample_x_test.csv` and section 1 stops | the data folder is not `../../Dataset files`: `export HK_DATA="/path/to/Dataset files"` (or set `DATA_DIR_OVERRIDE`) and rerun step 2. `MISSING` on train / test / template is normal in quick mode (they are `FULL_RUN only`) |
| section 0 stops with `FileNotFoundError ... notebooks/outputs` | the notebook was run as a script from outside `notebooks/`: `cd notebooks` first (nbconvert and Jupyter always run it in its own folder) |
| the coaches give their own 10,000-row file | `export HK_EVAL_CSV=/path/to/their.csv` and rerun step 2. This also works if their folder has no `sample_x_test.csv` (then set `HK_DATA` to that folder too) |
| a timing line says `re-fitted on 10,000 rows` | a JSON file of T0, T1 or T4c is missing from `params/`, so it was re-fitted on the rows at hand (valid predictions, slightly different). Check that `notebooks/params/` came with the clone |
| a timing line says `SKIPPED: ...` | a comparison method (T0, T1 or T6) could not run, for example because a T6 student file is missing. The final method's file is still written and validated |
| `RuntimeError: the final method T4c cannot run: ... No such file ... t4a_lexicon_en.json` | a file the final method needs is missing from `params/` (the message names it): restore `notebooks/params/` from git |
| `UserWarning: ... rows have a blank or unknown source` | those rows are scored with pooled parameters (the mean of the four parliaments) and the run goes on |
| on HFactory or in JupyterLab, with the data somewhere else | add a first cell `%env HK_DATA=/path/to/data` (or set `DATA_DIR_OVERRIDE` in section 0), then Restart Kernel and Run All Cells |
| a fresh environment is needed | from the repository root: `python3.12 -m venv .venv && .venv/bin/pip install -r notebooks/requirements.txt` (internet once; 3.11 works too), then use `.venv/bin/jupyter` in step 2 |
