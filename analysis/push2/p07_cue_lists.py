"""Cue v2: hand-written cue lists (own regex, FR + EN), each with a sign from its meaning and a one-line reason.
Writes shared/artifacts/push2/cue_v2/cue_v2_lists.json. Families combine lists into a high side and a low side; a
side's density = matches / words; x0 = z(log1p(high / q)) - z(log1p(low / q)) per language (the C transform).
No list or sign was tuned on leaderboard scores or on our scores of specific texts."""
import json, os
HK = os.environ.get("HK_WORK", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
E = r"(?![^\W\d_])"   # word end (for short words)
LISTS = {
 # ---- valence: mourning (tribute words inside a mourning text read sad, not proud)
 "mourn": dict(reason="condolence, memory, silence, sympathy, loss: a reader model reads these texts as sad",
   en=r"condolence\w*|sympath\w*|passed away|the late" + E + r"|in memory|memory of|memorial\w*|minute's silence|moment of silence|moment's silence|thoughts and prayers|thoughts are with|prayers are with|rest in peace|bereave\w*|mourn\w*|sorrow\w*|sadness|saddened|sad" + E + r"|sadly|griev\w*|grief|tragic\w*|traged\w*|loss of life|lost (?:his|her|their) li(?:fe|ves)|heartbreak\w*|heartfelt|deepest sympathy|funeral\w*|obituar\w*|eulog\w*|remembrance|in loving",
   fr=r"condoléances|sympathie|à la mémoire|la mémoire d|mémoire des|minute de silence|recueillement|nous a quitt\w*|nous ont quitt\w*|disparu\w*|disparition\w*|regretté\w*|nos pensées|mes pensées|pensées vont|tristesse|triste\w*|deuil\w*|endeuill\w*|douleur\w*|chagrin|drame\w*|tragédie\w*|tragique\w*|obsèques|funérailles|décès|décéd\w*|perte\w* humaine\w*|émotion\w*"),
 "praise_in_mourning": dict(reason="tribute / honour / courage words count as mourning when the text has a mourning cue (a eulogy)",
   en=r"tribute\w*|hono[u]?r(?:ed|s|ing)?|courage\w*|dedicat\w*|distinguished|hero\w*|legacy|commemorat\w*|salute\w*|devot\w*|service to|served",
   fr=r"hommage\w*|honneur|honor\w+|courage\w*|dévouement|dévoué\w*|engagement|salu(?:e|er|ons|ant)|mémoire|servi\w*|exemplaire\w*|fidélité"),
 # ---- valence: verdicts and short replies (used only in texts of at most 12 words)
 "verdict_pos": dict(reason="approval replies and positive verdicts in debate (agreement, adoption, assent)",
   en=r"yes" + E + r"|agreed|i agree|hear, hear|indeed|absolutely|quite right|exactly|well said|excellent|certainly|of course|aye" + E + r"|correct" + E + r"|that is right|i welcome|good" + E + r"|thank\w*|very good|so ordered|without objection",
   fr=r"oui" + E + r"|exactement|absolument|tout à fait|évidemment|très juste|parfait\w*|excellent\w*|bien sûr|certainement|adopté\w*|favorable|d'accord|bravo|très bien|merci|bonne idée|c'est vrai|voilà|juste" + E + r"|sagesse|accepté\w*"),
 "verdict_neg": dict(reason="refusal replies and negative verdicts / heckles (rejection, denial, protest)",
   en=r"no" + E + r"|nay" + E + r"|rubbish|nonsense|shame\w*|disgrace\w*|resign\w*|withdraw|not true|never" + E + r"|wrong|ridiculous|answer" + E + r"|object\w*|out of order|liar\w*|lie" + E + r"|misleading|scandal\w*|outrag\w*|oh" + E,
   fr=r"non" + E + r"|défavorable|rejeté\w*|jamais|zéro|faux|fausse|n'importe quoi|honte|scandal\w*|menteu\w*|démission|retir\w*|retrait|irrecevable|pas du tout|pas vrai|et alors|ridicule\w*|incroyable|lamentable|minable|inadmissible|caricatur\w*|démagog\w*|scandaleu\w*|hors sujet|ça suffit"),
 # ---- arousal: conflict intensity (high) vs procedure and ceremony (low)
 "conflict_hi": dict(reason="attack, accusation, protest and heckling: high arousal",
   en=r"shame\w*|disgrace\w*|scandal\w*|outrag\w*|appalling|unacceptable|hypocri\w*|lie[sd]?" + E + r"|lying|liar\w*|mislead\w*|misled|dishonest\w*|betray\w*|incompeten\w*|chaos|shambles|fiasco|absurd\w*|ridiculous|nonsense|rubbish|contempt\w*|disgust\w*|pathetic|insult\w*|how dare|resign\w*|withdraw|order, order|order!|answer the question|accus\w*|blame\w*|condemn\w*|denounc\w*|attack\w*|fight\w*|furious|anger|angry|outcry|reckless\w*|arrogan\w*|cover-up|sleaze|corrupt\w*",
   fr=r"honte\w*|scandal\w*|inacceptable\w*|inadmissible\w*|intolérable\w*|mensong\w*|menteu\w*|mentez|mentir|hypocri\w*|trahi\w*|incompéten\w*|chaos|fiasco|absurd\w*|ridicule\w*|n'importe quoi|mépris\w*|arrogan\w*|irresponsab\w*|démagog\w*|provocation\w*|indigne\w*|lamentable\w*|insult\w*|grotesque\w*|mascarade|imposture|malhonnêt\w*|insupportable\w*|démission|taisez|ça suffit|arrêtez|calmez|laissez-le parler|accus\w*|condamn\w*|dénon\w*|colère|furieu\w*|attaqu\w*|combat\w*|exclamations|protestations|huées|brouhaha|claquements"),
 "procedure_lo": dict(reason="procedure and boilerplate (giving the floor, putting to the vote, yielding time, formal questions): low arousal",
   en=r"i yield|yields? (?:back|the balance|myself|to)|unanimous consent|without objection|so ordered|the clerk will|the question is|beg to move|to ask the|if he will|if she will|what steps|what plans|second reading|third reading|amendment no|clause \d|subsection|pursuant|in the name of|reserves? the balance|the gentleman from|the gentlewoman from|the senator from|the chair recognizes|the yeas and nays|quorum|be printed in the record|i ask that|i move" + E + r"|i rise",
   fr=r"la parole est|mets aux voix|amendement\w* n°|sous-amendement\w*|alinéa\w*|défendu|rédactionnel\w*|de coordination|de précision|avis de la commission|avis du gouvernement|même avis|je le retire|scrutin|ordre du jour|la séance est|suspendue|est adopté|n'est pas adopté|sont adoptés|pour soutenir|pour un rappel au règlement|je suis saisi|saisi d'un|il est procédé|l'article \d|article \d|rapporteur\w*"),
 "ceremony_lo": dict(reason="thanks and formal courtesy: calm, low arousal",
   en=r"thank\w*|grateful\w*|gratitude|appreciat\w*|congratulat\w*|commend\w*|i welcome|best wishes|pleasure|pleased",
   fr=r"merci|remerci\w*|gratitude|reconnaissant\w*|félicit\w*|bienvenue|plaisir|je salue|nous saluons"),
}
FAMILIES = {
 "V_mourn": dict(target="V", high=[], low=["mourn", "praise_in_mourning"], gate={"praise_in_mourning": "mourn"},
                 reason="eulogies and condolences read sad (negative valence) although the lexicon and C see honour / tribute as positive"),
 "V_verdict": dict(target="V", high=["verdict_pos"], low=["verdict_neg"], max_words=12,
                   reason="short replies and verdicts (oui / non, favorable / défavorable, agreed / rubbish): polarity the word average misses on 1-12 word texts"),
 "A_conflict": dict(target="A", high=["conflict_hi"], low=["procedure_lo", "ceremony_lo"],
                    reason="attack and heckling up, procedure and ceremony down"),
 "A_proc": dict(target="A", high=[], low=["procedure_lo"], reason="procedural boilerplate alone: low arousal"),
}
if __name__ == "__main__":
    json.dump(dict(lists={k: dict(regex_en=v["en"], regex_fr=v["fr"], reason=v["reason"]) for k, v in LISTS.items()},
                   families=FAMILIES, match="regex preceded by a non-letter (word-initial), on lower-cased clean_text; "
                   "density = matches / letter-run words; a gated list counts only in texts where its gate list matched"),
              open(f"{HK}/shared/artifacts/push2/cue_v2/cue_v2_lists.json", "w"), indent=1, ensure_ascii=False)
    print("written", list(FAMILIES))
