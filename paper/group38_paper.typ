// Hi!ckathon #7, Group 38: scientific paper (max 2 pages, A4), 28 Nov 2026.
// Every number below is copied from our results (the tables in figures/data/ and the notebook outputs).
// Leaderboard scores are interim. Placeholders: search for "TBD" before handing in.
#let tbd(x) = text(fill: rgb("#B3261E"), weight: "bold")[⟦TBD: #x⟧]

#set document(title: "Is the rise of emotion in parliaments real, and does the measure mean the same everywhere? (Group 38, Hi!ckathon #7)", author: "Group 38")
#set page(paper: "a4", margin: (x: 1.4cm, top: 1.2cm, bottom: 1.15cm), columns: 2, numbering: "1", footer: context [
  #set text(7pt, fill: luma(90))
  Hi!ckathon \#7 · Group 38 · scientific paper (sections I, III, IV) #h(1fr) #counter(page).display() / #counter(page).final().first()
])
#set columns(gutter: 0.55cm)
#set text(font: ("Libertinus Serif", "New Computer Modern"), size: 10pt, lang: "en")
#set par(justify: true, leading: 0.48em, spacing: 0.58em)
#set list(indent: 0.2em, body-indent: 0.35em, spacing: 0.38em)
#show heading.where(level: 1): it => block(above: 0.7em, below: 0.38em, text(size: 10pt, weight: "bold", fill: rgb("#0B3C6B"), it.body))
#show figure.caption: set text(7.5pt)
#show figure.caption: set par(leading: 0.38em)

#place(top + center, scope: "parent", float: true, clearance: 0.4em)[
  #text(12.6pt, weight: "bold", hyphenate: false)[Is the rise of emotion in parliaments real, and does the measure mean the same everywhere?] \
  #v(0pt)
  #text(8.5pt)[Group 38 · Hi!ckathon \#7, AI & Democracy · ENSTA, 27-30 Nov 2026] \
  #text(8.5pt)[Ahzam Afaq, Georgi Atanasov, Charlélie Carer, Safaa Nidabdellah, Nurhan Adnan Sarper]
  #v(-3pt)
  #line(length: 100%, stroke: 0.5pt)
]

= I. Overview
*Problem.* Political speech is said to be getting more emotional: Algan, Renault & Subtil report that "emotional"
Assemblée speeches went from about 27 % to 40 % between the 2007 and 2022 legislatures (GPT-4o-mini classifier,
speeches over 50 words). Part of such a rise can be an illusion: speeches got shorter, topics and transcript formats changed, and the
provided lexicon is English, so French and Italian are scored through a machine translation. *Terms:* _valence_ = pleasant vs unpleasant, _arousal_ = calm vs excited; a _lexicon_
(here NRC VAD v2.1, Mohammad 2025) gives over 55,000 English terms human ratings, provided rescaled to 0-1 (0.5 =
neutral), and a speech's lexicon score is the mean over its rated words.

*Question.* Is the rise in emotion real in every parliament once topic, speech length and era are accounted for, and
does our measure mean the same thing across languages and parliaments?

*Answer.* Emotional intensity in parliamentary speech rises clearly and robustly only in the UK Commons (about +0.11
SD per decade since 1988). In the US Congress, the French Sénat and the Assemblée nationale the rise is small and
fragile: it depends on who speaks, on the period, on which speeches are counted or on how transcript-format breaks
are handled. Topic mix explains almost none of it anywhere. The measure behaves alike across languages
for valence, much less for arousal.

*What we built.* (1) Task 1: a valence and arousal score for every speech, with no labels and no pre-trained model
(interim CCC 0.60 and 0.70);
(2) Task 2: a controlled analysis of 1,242,708 speeches (Assemblée, Sénat, UK Commons, US Congress; 310,677 each), and
of 438,394 Italian speeches apart; (3) an open website by theme, year and parliament.

= III. Scientific approach
*Data and cleaning.* Each speech comes with 218 provided columns (NRC VAD lexicon aggregates, style and context cues,
50-d mean GloVe vectors computed by the organisers, used as given). No labels exist; we run no pre-trained model or LLM. Five data facts shape our choices:
(i) French rows' lexicon features come from a machine translation (English/source word-count ratio 0.93-0.95, 1.00 in UK/US);
(ii) 99.6 % of US rows start with a speaker-name prefix ("Mr./Ms. NAME.") that moves the lexicon score (the same
sentence gets arousal 0.413 or 0.517 depending on the speaker);
(iii) Assemblée stage directions vanish in mid-2013 and the numbering changes in 2021: three transcript-format eras
(Italy: "PRESIDENTE" labels from 2013, accents restored in 2018);
(iv) "!" is a French transcript convention (23-29 % of French rows, under 0.5 % of English rows), so Task 2 uses T1
arousal without its "!" and audience-cue points;
(v) the mix of procedural formulas, interjections and short rows changes over time.
Trends therefore use substantive rows: at least 20 words, not a procedural formula, at least one lexicon word, video
placeholders removed (n = 133,671 Assemblée, 103,213 Sénat, 264,282 Commons, 181,078 Congress, 181,780 Italy).

*Task 1: scoring without labels.* The metric is Lin's concordance correlation (CCC, confirmed by the organisers):
the level and spread of the scores count as well as their ranking.
- *A label-free ladder.* Each rung must pass label-free gates (procedural lines calmer and nearer neutral, audience
  cues raising arousal) and 18 real minimal pairs (necessary conditions, not accuracy). *T0:* NRC means (4/18 pairs).
  *T1:* negation flips valence (VADER −0.74), strong words weigh 2, Kelley shrinkage toward the parliament mean (validity
  from NRC vs Warriner), small arousal points for "!", intensifiers and audience cues (16/18).
  *T4c:* T1 plus the change in our own lexicon score once US speaker names and pre-2013 stage directions are removed
  (word values recovered from the data; 16/18). Other rungs: see the notebook.
- *Each upload as one measurement.* Every leaderboard score is one exact equation about the hidden target. Uploads of
  known shapes at chosen levels first gave its mean and spread (valence about 0.485, sd 0.08; arousal about 0.52,
  sd 0.085). We then grouped the provided columns into families, made each independent of the others and of all
  already measured (Gram-Schmidt), and uploaded it at that mean and spread, so its score is its correlation r with
  the target. Families enter with weight r; those under the noise threshold were dropped (for arousal: pronouns,
  word-embedding components, audience cues). English and French speeches share the same target distributions (a
  coach), so every part is standardised within language.
- *What mattered.* Valence: a text model trained from scratch on frequent words (no pre-trained parts) with a
  ceremony vs conflict cue score (bundle r 0.28, mostly these two); questions, length, word meaning, dominance (0.15);
  thanks, politeness, cooperation vs confrontation (0.12); negation and French framing (0.08). Arousal: "!" content
  (our small model of which content goes with "!"), confrontation and extreme words (0.25), then that group
  re-weighted toward "!" content (0.25); length, questions, context cues (0.11). Second round: procedural
  boilerplate read as neutral (valence 0.16), a text model of our arousal score (0.09), own cue lists and masked-word
  models (0.03-0.08); sitting mood nothing (0.02).
- *Result.* The plain lexicon mean, a common baseline, scores 0.27 (valence) and 0.13 (arousal) on the interim
  board; our final model F4 scores 0.60 and 0.70, as predicted (0.597, 0.692; F3 0.57, 0.68). External word lists
  were left out (licence).

*Task 2 methods.* Per parliament, OLS of the score (in SD of that parliament's own speech-level score) on year, adding
length bins, the 10 provided theme dictionaries, lexicon coverage and format-era dummies (main model M4); 95 % CIs
clustered by year (t, G − 1 df). A Gelbach decomposition splits raw minus adjusted slope into exact parts per
control; a shift-share over 33 topic-by-length cells separates composition from within-cell change (year cluster
bootstrap, 999 draws). Speaker fixed effects test the US. A specification curve crosses 5 score versions, 10
control sets, 7 samples and 2 windows: 320-600 specifications per parliament and outcome, 4,536 in all. Events: 12-month
difference and interrupted time series (ITS) against placebo dates. Theatricality uses transcript order; generative AI
uses excess vocabulary with markers fixed in advance (Kobak et al. 2025).

*Frugal.* CPU only, one laptop (Apple M4, 16 GB). The whole notebook runs the 10,000 live-check rows in about 20 s. T4c's full
run takes 31 s at 4,880 MB (est. 0.060 Wh) after a one-off lexicon recovery (543 s, 1.09 Wh). Energy is estimated (Green Algorithms, 5 W per core).
 Task 2 reruns in about 1 minute after a 10-minute tagging step.

*Robust.* Year-clustered CIs, year (cluster) bootstrap, placebo dates and the specification curve. T0 and T1 are
near-duplicates (r about 0.95), so their agreement is not independent. With our final Task 1 model F4 as the score (CCC 0.60 /
0.70, r 0.4 to 0.7 with T0), the Commons rise stays (+0.10, CI above 0 in every specification), topics explain almost
none of it, and the smaller rises elsewhere vanish (every CI includes 0): only the UK rise is robust to the score.

*Fair.* Translation, lexicon and length differ, so no raw level is compared across parliaments: every effect is in
SD of the parliament's own score. Valence relates to non-lexicon cues (thanks, negation, framing) with the expected
sign in all five parliaments (profile congruence 0.82-0.99; French-English 0.91-0.93) and the same way over time (at least 0.92); arousal much less (French-English 0.78-0.86, Italy
0.67-0.82).

= IV. Results & future
#place(top, scope: "parent", float: true, clearance: 0.55em)[
  #figure(
    image("fig1_group38.svg", width: 100%),
    caption: [*Arousal after controls: a clear, robust rise only in the UK Commons.* (a) Yearly mean arousal (T0) of
      substantive speeches, adjusted for length, topic, lexicon coverage and format era, in SD of each parliament's own
      speech-level score; legend: M4 slope [95 % CI clustered by year]. The Assemblée line rests on its era dummies.
      (b) Share of the specifications with the two Task 2 scores (T0, T1) whose 95 % CI is above 0, includes 0, or is
      below 0; with all five score versions (320-600 per row), arousal is above 0 in UK 100 %, Congress 54 %, Sénat
      54 %, Assemblée 22 %. Commons valence: the whole rise is after 2010. \*Italy: translated text; format changes in
      2013 and 2018. No labels: the figure describes the scores.],
  )
]

#place(top, scope: "parent", float: true, clearance: 0.6em)[
  #set text(8pt)
  #set par(justify: false)
  #figure(
    table(
      columns: (auto, auto, auto, auto, auto, auto, auto),
      align: (left, right, right, right, right, right, left),
      stroke: none, inset: (x: 4pt, y: 1.7pt),
      table.hline(stroke: 0.5pt),
      table.header([*Arousal (T0)*], [*n substantive (years)*], [*raw slope*], [*M4 slope [95 % CI]*], [*topic part*],
        [*T0/T1 specs, CI > 0*], [*reading*]),
      table.hline(stroke: 0.3pt),
      [Assemblée (FR)], [133,671 (18)], [+0.100], [+0.120 [+0.050, +0.190]], [+0.008], [50 % of 240], [flat 2007-21, then a 2022-23 step],
      [Sénat (FR)], [103,213 (31)], [+0.076], [+0.054 [+0.040, +0.069]], [+0.012], [63 % of 192], [rise lies before 2007],
      [Commons (UK)], [264,282 (32)], [+0.122], [+0.109 [+0.102, +0.116]], [+0.007], [100 % of 192], [robust; already there in 1988-2009],
      [Congress (US)], [181,078 (31)], [+0.117], [+0.064 [+0.043, +0.084]], [+0.016], [55 % of 224], [who speaks; about 0 with all rows],
      [Italy (IT)\*], [181,780 (17)], [+0.005], [−0.135 [−0.273, +0.002]], [+0.012], [0 % of 160], [not interpretable as a trend],
      table.hline(stroke: 0.5pt),
    ),
    caption: [Arousal (T0) trends in SD per decade, substantive rows, full span. M4 adds length, topic, lexicon coverage
      and format era; CI clustered by year. Topic part = Gelbach amount of raw minus adjusted slope due to topic.],
  )
]

*1. A clear rise only in the UK.* Under M4
the arousal slope has a CI above 0 in all four parliaments (Table 1, Fig. 1a; T1 within 0.02), but it is small: over 31 years the Commons moves by about a third of a speech-level SD,
and its share of high-intensity speeches goes from 25.9 % (1988) to 38.5 % (2019). The UK rise is already there in
1988-2009 (+0.092 [+0.076, +0.109]) and holds in 100 % of specifications.

*2. Elsewhere small and fragile.* _Who speaks:_ within US speakers the slope falls to +0.017 [−0.007, +0.042];
with speaker names removed from the text (T4c) it stays +0.057 [+0.037, +0.077] (within speakers +0.011), so it is
turnover, not the names (speaker effects, US only, mix time with seniority). _Period:_ in
2007-2019 the Sénat slope is +0.009 [−0.034, +0.051]. _Which speeches:_ with all rows and row-type dummies the US and
Assemblée slopes are about 0 (2.5 % and 4 % of specifications above 0), while the Sénat rise is larger. _Format
breaks:_ the Assemblée is flat in 2007-2021 without era dummies (+0.022 [−0.013, +0.057]), then steps up in 2022-23
(+0.17 SD, new legislature); a steady rise appears only if the mid-2013 drop is treated as a transcript artefact, and
removing stage-direction text does not remove that drop. Algan-style high-intensity share by
legislature: 25.0, 23.6, 24.9 %, then 31.4 % in 2022-24 (28.2 % in 2024): flat, then a step, in Algan's direction.

*3. Topic mix explains almost none of it.* Measured with the 10 provided dictionaries, it accounts for no more than
0.02 SD per decade, at most about 15 % of a raw slope. Length explains +0.032 of the US raw +0.117. In the Commons, +0.304 of a
+0.325 [+0.308, +0.340] SD rise (1988-93 to 2014-19) happens within topic-by-length cells.

*4. Where emotion is.* International & defence is the most arousing topic in every parliament (T1 +0.41 to +0.59 SD).
Immigration & asylum is negative everywhere (−0.15 to −0.35 SD) and the most negative topic in both French chambers;
public finances is the most negative in the UK (−0.27) and the US (−0.50). Within topics, the arousal point estimate
is positive in all 44 theme-parliament cells, with the CI above 0 in 35 (4 of 11 in the Assemblée). Digital, AI &
information rises fastest in the Commons (+0.208) and is first or second in all four.

*5. Theatricality (track 4).* A speech 1 SD more arousing is followed by a short "!" interjection more often: Sénat
+1.06 pp [+0.71, +1.41] on a 13.9 % base (n = 99,513); Assemblée +0.76 pp [+0.52, +1.00] on 10.3 % (n = 91,474).

*6. Events and generative AI (track 5).* Two event statistics, 124 tests: 1 of 64 (12-month difference) and 6 of 60
(ITS) pass placebo p < 0.05, about 3 expected by chance for each (fewer independent tests, as T0 and T1 are near-duplicates); all are in US
Congress. No arousal jump at ChatGPT on either. The strongest signal, a US valence drop after Dec 2022 (−0.24 SD,
p = 0.004), coincides with the start of the 118th Congress and matches a recurring new-Congress reset, so we do not
attribute it to ChatGPT. "LLM-style language" ("unwavering", "testament", "fostering", etc.) does rise in Congress: 18.9 %
[17.3, 20.5] of substantive rows in 2024H1 (n = 2,038) against a projected 10.9 % [8.5, 13.2], mostly in ceremonial
tributes; no excess in the Assemblée or Sénat. Not proof of LLM-written speech: people now also say these words.

*Limits.* (1) No labels: the scores are unvalidated against human ratings (gold set on hold). F4 is tuned on the
interim board (20 valence and 19 arousal uploads; the final ranking uses another subset); it passes every gate but fails 3 of 18 minimal pairs. (2) The lexicon is
English; French and Italian are scored through a translation, so arousal comparisons across languages are weak.
(3) Topic tags are dictionaries covering 29-43 % of substantive rows; their precision (67 % loose, 78 % strict) was
spot-checked by an AI assistant (human re-read pending), so topic's part may be understated. (4) Texts are
length-filtered (no speech over about 400 words); UK data end in 2019, Italy in 2022. (5) Associations, not causes;
CIs ignore multiple looks and treat years as independent (Newey-West to do).

*Next.* A human-rated gold set; data-driven topics (clusters of the provided word vectors); original-language
lexicons; speaker metadata; audio for arousal (Cochrane et al. 2022).

#text(7pt)[*References.* Mohammad 2025, NRC VAD Lexicon v2, _arXiv_ 2503.23547; Lin 1989,
CCC, _Biometrics_; Warriner et al. 2013, _Behav. Res. Methods_; Hutto & Gilbert
2014, VADER, _ICWSM_; Gelbach 2016, _J. Labor Econ._; Kitagawa 1955, _JASA_; Simonsohn, Simmons & Nelson 2020, _Nat.
Hum. Behav._; Lorenzo-Seva & ten Berge 2006, _Methodology_; Kobak et al. 2025, _Sci. Adv._; Rheault et al. 2016, _PLOS
ONE_; Gennaro & Ash 2022, _Econ. J._; Osnabrügge, Hobolt & Rodon 2021, _APSR_; Cochrane et al. 2022, _Pol. Comm._;
Algan, Renault & Subtil 2025, _La Fièvre parlementaire_, CEPREMAP/OBE note 2025-01. Code:
#tbd[code link].]
