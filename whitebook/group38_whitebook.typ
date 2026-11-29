// Hi!ckathon #7, Group 38: White Book (max 1 page, A4), section II, 28 Nov 2026.
// Every number is copied from our results (the tables in figures/data/ and the notebook outputs).
// Search for "TBD" before handing in.
#let tbd(x) = text(fill: rgb("#B3261E"), weight: "bold")[⟦TBD: #x⟧]
#set document(title: "White Book: is politics really getting more emotional? (Group 38, Hi!ckathon #7)", author: "Group 38")
#set page(paper: "a4", margin: (x: 1.7cm, top: 1.3cm, bottom: 1.2cm), footer: context [
  #set text(7.5pt, fill: luma(90))
  Hi!ckathon \#7 · Group 38 · White Book (section II) #h(1fr) 1 / 1
])
#set text(font: ("Libertinus Serif", "New Computer Modern"), size: 10.2pt, lang: "en")
#set par(justify: true, leading: 0.52em, spacing: 0.6em)
#set list(indent: 0.3em, body-indent: 0.4em, spacing: 0.45em)
#set enum(spacing: 0.5em)
#show heading.where(level: 2): it => block(above: 0.75em, below: 0.38em, text(size: 11pt, weight: "bold", fill: rgb("#0B3C6B"), it.body))

#align(center)[
  #text(15pt, weight: "bold")[II. White Book: is politics really getting more emotional?] \
  #v(1pt)
  #text(8.5pt)[Group 38 · Hi!ckathon \#7 · Ahzam Afaq, Georgi Atanasov, Charlélie Carer, Safaa Nidabdellah, Nurhan Adnan Sarper]
]
#line(length: 100%, stroke: 0.5pt)

== Problem and challenge
We are often told that politicians sound angrier than ever: in the French Assemblée, "emotional" speeches are said to
have gone from about 27 % to 40 % between the 2007 and the 2022 legislatures (Algan et al., with an AI classifier). But
emotion in text is measured by software, and software can be fooled. Speech lengths changed, the topics of the day
changed, the way transcripts are written changed, and the word lists that score emotion were built for English, so
French and Italian are read through a machine translation. Our challenge: score the emotion of 1.68 million
parliamentary speeches and interjections (France's Assemblée and Sénat, the UK Commons, the US Congress, and Italy) with no human labels
and without running any pre-trained AI model, then test whether the rise is still there once those other changes are taken out.

== Key findings, with evidence
+ *A clear rise only in the UK.* In the Commons, emotional intensity (arousal) rises by about 0.11 standard deviations
  (SD) per decade since 1988 [95 % CI +0.102, +0.116; 264,282 speeches]: the share of high-intensity speeches went from
  25.9 % (1988) to 38.5 % (2019). The rise is already there before 2010 and survives all 192 ways we re-ran the analysis.
+ *Elsewhere small and fragile.* In the US Congress the rise comes from who speaks (within the same speakers: +0.017 SD
  per decade, CI −0.007 to +0.042) and from longer speeches. In the French Sénat it happened before 2007. In the
  Assemblée the tone is flat from 2007 to 2021, then steps up with the 2022 legislature (high-intensity share from 24.9 % to
  31.4 %). Counting every transcript row, not only speeches of 20+ words, the US and Assemblée rises vanish. Italy
  shows no interpretable trend.
+ *Topics explain almost none of it.* Changes in what parliaments talk about explain at most 0.02 SD per decade. Defence is the
  most intense topic in every parliament (+0.41 to +0.59 SD); immigration is negative in tone everywhere (−0.15 to
  −0.35 SD) and the most negative topic in France, while public finances is the most negative in the UK and the US.
+ *AI-style words in the US Congress, but no ChatGPT jump in emotion.* Words often linked to AI writing ("delve",
  "underscore", "showcase") appear in 18.9 % of US speeches in early 2024 against 10.8 % expected, mostly in ceremonial
  tributes; not in the French chambers. This is "LLM-style language", not proof that an AI wrote the speeches.
  Emotional intensity shows no jump after ChatGPT's release; a US dip in positive tone in 2023 matches the start of a
  new Congress.

#align(center, image("fig_wb_group38.svg", width: 84%))
#v(-0.35em)
#align(center, text(7.8pt)[Arousal trend per parliament, raw and after controls, in SD of the parliament's own speeches
  (speeches of 20+ words, full data). "Analyses" = the specification curve with our two Task 2 scores. The Assemblée's
  controlled bar relies on correcting the 2013 and 2021 transcript-format changes; without them, it is flat from 2007 to 2021.])

== Societal value
- Checking a headline before it spreads: we separate a real change in tone from changes in topic, length and
  transcription, and show how much of a rise is left after each one.
- Fair across countries: every parliament is compared with its own past, never with another country's level, and we
  report where the measure travels across languages (valence) and where it travels less well (arousal).
- Open and frugal: no pre-trained model and no GPU; 10,000 speeches rated in about 20 seconds on one laptop. With
  no labels, tuned on leaderboard feedback only, it reaches a concordance of 0.60 (valence) and 0.70 (arousal) with the
  organisers' hidden scores (interim board), against many teams' early 0.27 and 0.13 (likely the plain word list).
- Honest about its limits: we have no human ratings of these speeches, so the scores describe emotional word use and are
  unvalidated against human judgement. Our website says so.

== Real-world use case
A journalist is about to write "Parliament is angrier than ever". On our website she picks a topic, say immigration,
drags the year slider and reads each parliament's trend within that topic with its 95 % CI, then checks the
robustness badge of her parliament. She quotes the controlled number and its uncertainty instead of the raw one.
- Researchers: one reproducible measure for five parliaments, every number with its sample size and confidence
  interval, and a specification curve that shows which analysis choices matter.
- Institutions (parliament services, civic-tech bodies): monitor the tone of debate by theme, and track "LLM-style
  language" in transcripts as a transparency indicator.
- Citizens: compare their parliament with others on our website, #link("https://ahzamafaq.github.io/hickathon7-group38-emotion/")[ahzamafaq.github.io/hickathon7-group38-emotion].

== Key takeaway
*Emotional intensity rises clearly only in the UK Commons; elsewhere the rise is small and fragile, and topics explain
almost none of it.* Before repeating that "politics has never been so emotional", compare each parliament with its own
past, once topic, length and transcript changes are taken out.
