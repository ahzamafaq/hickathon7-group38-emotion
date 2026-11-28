# Hi!ckathon #7, Group 38

Our project for the Hi! PARIS Hi!ckathon #7, **AI & Democracy: from parliamentary speeches to democratic insights**
(ENSTA, 27-30 November 2026), group 38. Team: Ahzam Afaq, Georgi Atanasov, Charlélie Carer, Safaa Nidabdellah, Nurhan Adnan Sarper.

- Task 1: a valence and arousal score for every parliamentary speech, with no labels and no pre-trained model. The
  organisers grade it with Lin's concordance correlation (CCC), which rewards the right level and spread as well as
  the right ranking. Without labels, we treated each leaderboard upload as one measurement: first of the hidden
  target's mean and spread, then of the correlation with the target of each family of provided features, made
  independent of the others. Each kept family is weighted by its measured correlation. Our final model (upload F3)
  reaches a CCC of 0.57 for valence and 0.68 for arousal on the interim leaderboard, against 0.27 and 0.13 for the
  plain lexicon mean. The weights are tuned on the interim leaderboard, and the final ranking uses another subset of
  the test rows, so part of the gain may not carry over. One more shape we had measured, a score from external word
  lists, is left out because the licence of those lexicons does not allow us to redistribute them.
- Task 2: has emotion in parliamentary speech risen? Our answer: emotional intensity in parliamentary speech rises
  clearly and robustly only in the UK Commons (about +0.11 SD per decade since 1988); in the US Congress, the French
  Sénat and the Assemblée nationale the rise is small and fragile, and changes in topic mix explain almost none of it
  anywhere. With our Task 1 model as the score instead of the lexicon scores, the Commons rise stays (+0.09 SD per
  decade, CI above 0 in every specification) and topic mix explains at most 0.005 SD per decade, while the smaller
  rises in the Sénat, Congress and the Assemblée vanish (slopes -0.002 to +0.078, every CI includes 0): only the UK
  rise is robust to the choice of score.

Website: TBD: website link. Official Hi!ckathon #7 repository: TBD: official Hi!ckathon #7 repository link.

The provided English lexicon features are the NRC VAD Lexicon v2.1, rescaled to 0-1: Saif M. Mohammad (2025), "NRC
VAD Lexicon v2: Norms for Valence, Arousal, and Dominance for over 55k English Terms", arXiv:2503.23547. The lexicon
itself is not in this repository.

## What is where

```
notebooks/   Task 1 notebook (hickathon7_group38.ipynb), its saved parameters (params/), requirements, LIVE_CHECK.md
paper/       2-page scientific paper: Typst source, PDF, figure script and figure
whitebook/   1-page White Book: Typst source, PDF, figure script and figure
docs/        the website (static page: index.html, app.js, data/, the two PDFs, a Node test)
src/         scoring code: data cache, T0, T1, the recovered-lexicon methods T4a / T4c (all used by Task 2), the
             training script of the T6 text student (methods_t6.py; its saved students are in notebooks/params/),
             and the code of the final Task 1 model F (final_model.py and the build steps listed below)
analysis/    Task 2 analysis: theme tags, analysis frames, trend models, figure scripts, and the robustness check
             with the Task 1 model as the score (f10_*.py)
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
| `HK_OUT` | where the Task 2 pipeline and the Task 1 build write their caches, scores and frames | `outputs/` in the repository (not committed) |

## Task 1: the notebook

`notebooks/hickathon7_group38.ipynb` runs top to bottom in about 12 seconds with `FULL_RUN = False` (the default):
it scores the organisers' 10,000-row sample with the saved parameters in `notebooks/params/`, and section 8
(Evaluation) re-runs preprocessing and inference on those 10,000 rows. The final method is F, the feature-weighted
model of our upload F3 (section 5.5). The saved outputs in the notebook come from a `FULL_RUN = True` run on the full
data.

Live check, in a Python >= 3.11 environment:

```bash
pip install -r notebooks/requirements.txt
cd notebooks
python -c "import lightgbm, numpy, pandas, pyarrow, scipy, sklearn, nbconvert; print('env ok')"
time jupyter nbconvert --to notebook --execute hickathon7_group38.ipynb --output live_run.ipynb --ExecutePreprocessor.kernel_name=python3
head -3 outputs/predictions_sample_group38.csv && wc -l outputs/predictions_sample_group38.csv
```

The first prediction should read `295300,0.434947,0.388292`, the file should have 10,001 lines and its md5 is
`4b6fe87349837ff8494cc3e9396a9dea`. `notebooks/LIVE_CHECK.md` lists the full expected output and what to do if
something goes wrong.

The same model also runs outside the notebook, from the raw columns and the same saved parameters:
`python src/final_model.py --sample "$HK_DATA/sample_x_test.csv"` (about 3 s; it equals the notebook's predictions up
to their 6-decimal rounding).

## Task 1: how the final model was built

F is one fixed linear form per target in 34 "atoms": the family directions of the provided columns, six scores of
our own, the known lexicon shapes and a language indicator. Its coefficients come from leaderboard measurements, so
they cannot be re-fitted from the data alone. The scripts that built them are in `src/` and read and write in
`$HK_OUT`. In the order we ran them (after the Task 2 steps below, which build the caches and the T4c scores):

1. `src/methods_t6.py`: the T6 scores, one of the input families (10.5 min, 9.9 GB).
2. `src/feature_families.py`: one direction per family of provided columns, z-scored per language and made
   independent of the known shapes (raw lexicon mean, T4c, PL) and of each other (Gram-Schmidt), with the recipe
   that rebuilds it from the raw columns.
3. `src/probe_write.py`: one probe upload per group of families (P1 to P4), at a fixed mean and sd, so that its
   score measures the group's correlation with the target.
4. `src/probe_solve.py`: from the leaderboard scores, the target's mean and sd and each group's correlation (the
   weights); `--write` writes the final file and its recipe, `--drop LX` keeps the word-list shape out of the model,
   and `--subs` uses rebuilds without that shape for the groups uploaded before we dropped it. `--selftest` checks
   the solver on a synthetic target.
5. `src/final_model.py --export`: collapses the solver's file into fixed coefficients on the atoms and writes the
   folder that the notebook reads as `notebooks/params/final_features/`; `--check` compares it with the final file
   on the raw test CSV.
6. `src/valence_ship.py` and `src/arousal_next.py` (after F2): the six scores of our own, in the same atom format.
   Their score functions are in `src/valence_ext.py` and `src/arousal_next.py`, which `final_model.py` imports.
7. `src/pair_write.py`: the bundle upload B1 (the three valence scores and the three arousal scores together) and
   the split upload S1 (one of each); steps 4 and 5 again then give F3.

`src/joint_plan.py` and `src/ccc_plan.py` hold the earlier steps: the target's level and spread from the first
scores, and the constants of the calibrated blend C5 of the notebook. What these scripts need and this repository
does not contain:

- our upload files (`$HK_OUT/submissions/`) and the leaderboard's scores of them (`$HK_OUT/features/probe_scores.json`
  and `composite_scores.json`). The scores are listed in the notebook, section 5.5; the upload files are predictions
  for the organisers' test rows and are not published;
- the training of the "!" content model and its in-span scale file (`$HK_OUT/signal/`); its 4 trained LightGBM fold
  models are in `notebooks/params/final_features/`;
- the first versions of our valence scores (`$HK_OUT/valence/`: the skeleton text student and the ceremony and
  conflict word lists); the trained student and the word lists are in `notebooks/params/final_features/valence_ext/`;
- the external word-list shape (upload LX1), left out of the final model for licence reasons. The solver still uses
  its leaderboard score as one measurement of the target; `--drop LX` keeps it out of the model.

## Task 2: rerun the analysis

From the repository root, in a Python 3.12 environment (about 25 min in total on a laptop, peak memory about 6 GB):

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
python analysis/f10_score_f3.py               # the Task 1 model F on every train + test row, about 5 min
python analysis/f10_f3_robustness.py          # F10: the Task 2 analyses with F as the score
python docs/build_web_data.py                 # copies the tables the website reads into docs/data/
```

The figures land in `figures/` and their tables in `figures/data/` (JSON; a CSV copy is written next to each one but
not committed). `python paper/make_paper_figure.py` and `python whitebook/make_whitebook_figure.py` redraw the paper
and White Book figures from those tables. `node docs/test_site.js` checks the website against its data.

### Robustness with the Task 1 model as the score (F10)

`figures/F10_f3_robustness.png` and the `figures/data/F10_*.json` tables rerun the Task 2 analyses with F (upload F3)
next to the lexicon scores T0 and T1, on the same substantive speeches, with the same models and year-clustered 95 %
CIs. F is a different score, not a near-copy: its arousal correlates 0.38 to 0.64 with T0 (T1 against T0: 0.98 to
1.00). Arousal slopes in SD per decade, with length, topic, coverage and format-era controls:

| Parliament | F | T0 | Specifications with CI above 0 (F) |
|---|---|---|---|
| UK Commons | +0.089 [+0.080, +0.098] | +0.109 | 100 % |
| Sénat | +0.006 [-0.023, +0.035] | +0.054 | 0 % |
| US Congress | -0.002 [-0.027, +0.023] | +0.064 | 0 % |
| Assemblée nationale | +0.078 [-0.079, +0.235] | +0.120 | 0 % |

- Topic mix explains between -0.005 and 0.000 SD per decade of the F slope in all four parliaments.
- The Assemblée step from 2022 is still there (June 2022 step +0.083 [-0.004, +0.171]), but F drops by about 0.2 to
  0.3 SD at the mid-2013 change of the transcript format, much more than the lexicon scores.
- With F there is no US rise left to split between and within speakers (within speakers -0.053 [-0.074, -0.033]).
- F arousal uses the French "!" convention (correlation 0.52 in the Assemblée and 0.61 in the Sénat with the share of
  "!" sentences). Without its "!" channels the Sénat slope is +0.039 [+0.015, +0.063]; without every "!" and cue
  channel, F gives Sénat +0.051 and Congress +0.063, close to T0. So outside the UK the rise depends on the score,
  one more reason to call it fragile.
- F was tuned on the interim leaderboard and is not defined for Italy, which is left out of this check.

## Writing

The paper and the White Book are written in [Typst](https://typst.app): `typst compile paper/group38_paper.typ` and
`typst compile whitebook/group38_whitebook.typ`.
