"""V_shrink2 lists: boilerplate patterns (own regex, FR + EN, meaning only, never tuned on scores). Writes
shared/artifacts/push2/params/shrink2.json (lists + rule; the zK constants are V_shrink's, from cue_v2.json)."""
import json, os
HK = os.environ.get("HK_WORK", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
E = r"(?![^\W\d_])"
BOIL = dict(
 reason="procedural boilerplate: floor, time, votes and tallies, agenda, sitting open / suspended / closed, written "
        "questions, bill titles, reading of legal text (amended by, inserting, alinéa, est ainsi rédigé)",
 en=r"i yield|yields? (?:back|the balance|myself|to)|such time as (?:he|she|i|they) may consume|unanimous consent|without objection|so ordered|"
    r"the (?:legislative|assistant legislative|bill|reading) clerk|the clerk will (?:call|report|read|designate)|the yeas and nays|yeas" + E + r"|nays" + E + r"|"
    r"ayes" + E + r"|noes" + E + r"|the (?:ayes|noes) have it|the house divided|question put|the question is(?: on)?|motion to reconsider|laid (?:up)?on the table|"
    r"(?:was|is|be) agreed to|read (?:a|the) (?:first|second|third) time|second reading|third reading|ordered to be printed|printed in the record|"
    r"proceed to the (?:immediate )?consideration|calendar no|[sh]\. ?(?:res|con\. res|j\. res)\.|h\.r\. ?\d|s\. \d|a bill to|an act to|be it enacted|resolved, that|"
    r"section \d|sec\. \d|subsection|paragraph \(|clause \d|schedule \d|page \d+, line|line \d|is amended|by striking|by inserting|strike out|insert the following|"
    r"the amendment (?:was|is) (?:agreed|adopted|rejected|withdrawn)|amendment no|the chair (?:recognizes|lays before)|pursuant to|"
    r"(?:the|his|her) time (?:of the \w+ )?has expired|quorum|absence of a quorum|reserves? the balance|to ask the (?:secretary|minister|prime minister|chancellor|attorney|solicitor|president|leader|lord)|"
    r"if (?:he|she) will make a statement|what (?:recent )?(?:assessment|estimate|representations|discussions) |beg to move|i move" + E + r"|the motion",
 fr=r"la séance est (?:ouverte|suspendue|reprise|levée)|l'ordre du jour appelle|ordre du jour|mets aux voix|il est procédé au scrutin|résultat du scrutin|"
    r"nombre de votants|suffrages exprimés|majorité absolue|pour l'adoption|scrutin public|vote solennel|explications? de vote|"
    r"(?:est|sont|n'est pas|ne sont pas) adopté|est ainsi (?:modifié|rédigé)|(?:est|sont) remplacés? par|est complété|(?:est|sont) insérés?|après (?:le mot|les mots|l'alinéa|la référence)|"
    r"les mots|alinéa\w*|l'article \d|article \d|articles? (?:premier|additionnel)|chapitre \w+|du code (?:de|du|des|général)|projet de loi|proposition de loi|"
    r"(?:première|deuxième|nouvelle) lecture|lecture définitive|commission mixte paritaire|la parole est|pour soutenir|pour donner l'avis|quel est l'avis|même avis|"
    r"je suis saisi|saisi d'un|sur le fondement de l'article|en application de l'article|rappel au règlement|la discussion générale est close|j'appelle|nous en venons|"
    r"nous abordons|conférence des présidents|amendements? (?:n°|identiques)|sous-amendement\w*|n° \d|rédactionnel\w*|de coordination|de précision|défendu|"
    r"je le retire|retiré" + E + r"|la commission|le gouvernement a déposé|rapporteur\w*")
RULE = dict(max_words_short=40, how="texts of at most 40 words: p = 1 when a boilerplate cue matches and V_shrink's procedure list does not "
            "(V_shrink already covers the others); longer texts: p = min(1, cue matches / sentences), sentences = runs of [.!?;] + 1; "
            "x = -p * zK (zK = V_shrink's lexicon blend, constants in cue_v2.json)")
if __name__ == "__main__":
    json.dump(dict(boiler=BOIL, rule=RULE), open(f"{HK}/shared/artifacts/push2/params/shrink2.json", "w"), indent=1, ensure_ascii=False)
    print("written shrink2.json")
