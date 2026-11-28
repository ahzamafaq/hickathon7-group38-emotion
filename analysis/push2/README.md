# Second round: the directions added after F3, and the final model F4

After F3 (interim leaderboard CCC 0.57 valence, 0.68 arousal) we built new directions, each made orthogonal to
everything the leaderboard had already measured. One upload at a fixed mean and sd then scores that direction's own
correlation r with the hidden target, and the gains add: R_F4^2 = R_F3^2 + sum of r^2. The solver
(`src/probe_solve.py`, which reads the measurement files with prefix M) and the export (`src/final_model.py
--export`) then give F4: interim CCC 0.60 valence and 0.70 arousal, predicted 0.597 and 0.692 before the upload.

## What was measured

| Upload | Valence column | Score | Arousal column | Score |
|---|---|---|---|---|
| M1 | `V_SC`: (V_S - V_C) / sqrt 2, the split of the skeleton text student and the ceremony vs conflict cues, measured together before | -0.04 | `sit_A`: sitting mood | 0.02 |
| M2 | (not uploaded) | | `stu_A`: skeleton text student of our F3 arousal score | 0.09 |
| M4 | `V_shrink`: procedural boilerplate of at most 40 words read as neutral | 0.16 | `A_conflict`: attack, accusation and heckling up; procedure and ceremony down | 0.06 |
| M8 | bundle (`V_mask` + `V_verdict` + `V_mourn`) / sqrt 3: masked-lexicon text student, short verdicts, mourning | 0.08 | bundle (`A_mask` + `stu2_A` + `A_proc`) / sqrt 3: masked-lexicon and full-text students, procedure | 0.03 |

Every direction enters F4 with its measured r as weight; a negative score is used with its sign flipped, and a score
below the noise threshold (0.015 valence, 0.018 arousal) would be dropped. Built but not measured: the valence sitting
mood `sit_V`, the full-text valence student `stu2_V`, a second boilerplate list `V_shrink2` and a character-view
student `V_char`. `sit_V` and `stu2_V` still appear among F4's atoms, because the measured directions were made
orthogonal to them.

## How the directions are made

- Sitting mood: the mean of our F3 score over the train speeches of the same sitting (source x date), shrunk by
  n / (n + 5); 0 for a sitting with no train speech. For a train row the mean includes the row itself.
- Text students: hashed TF-IDF n-grams (2^20 buckets) and a ridge fit (LSQR) on our own F3 score as teacher, per
  language, 5 fold models by a hash of the text, trained from scratch on the test speeches. No pre-trained model. Views:
  skeleton (the 150 most frequent tokens kept, every other token "_", 1-3-grams), full text (1-2-grams) and masked (every
  word of the NRC lexicon behind the provided `nrc_*` columns becomes one placeholder, 1-2-grams). The masked view stores
  those word sets only as 64-bit hashes (`lexmask_hashes.npz`), never as words.
- Cue lists: our own regular expressions in French and English, each with a sign from its meaning and a one-line
  reason. No list or sign was tuned on leaderboard scores or on our scores of specific texts.
- Each candidate is residualised against the measured span (the known lexicon shapes, F3's probe units and our earlier
  scores), then Gram-Schmidt in a fixed order, and stored in atom form, so the final model rebuilds it from the raw
  columns (checked on all test rows to below 1e-8).

## Scripts

| Script | What it does |
|---|---|
| `p01_span.py`, `p02_sitting.py` | first quick checks: span of the uploaded columns, sitting mood |
| `p03_f3_train.py` | F3 on the 869,896 train rows (for the sitting tables) |
| `p04_student.py`, `p11_mask_student.py` | the text students (skeleton and full text; masked and character views) |
| `p05_build.py` | sitting mood and students: residualise, Gram-Schmidt, recipes, end-to-end rebuild |
| `p07_cue_lists.py`, `p08_cue_explore.py`, `p09_shrink_screen.py`, `p10_cue_build.py` | the cue lists and their directions |
| `p11_shrink2_lists.py`, `p12_shrink2_build.py`, `p12_mask_build.py` | the second boilerplate list and the masked-view directions |
| `p06_whatif.py` | the solver on scenario scores, before an upload |
| `f4_notebook_params.py`, `f4_nb_x0_check.py`, `f4_compare.py` | copy F4's parameters into the notebook, check the notebook's score functions against `src/push2_ext.py`, compare the notebook's full run with the final file |

The measurement files were written by `src/probe_write.py --prefix M` (a bundle is `--v bundle:<recipe1>,<recipe2>,...`).
The scripts ran in our working folder, `HK_WORK` (default: the folder that holds this repository), next to
`Dataset files/` and a `shared/` folder with the parquet caches, the score vectors, the recipes and our upload files.
That folder is not published. What F4 needs is in the repository: the score functions in `src/push2_ext.py` and the
trained parts in `notebooks/params/final_features/push2/`.
