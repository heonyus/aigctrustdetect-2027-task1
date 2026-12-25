"""Rule-based language tag for one text. The three trained models never see it. The reader uses it: which texts it reads, and the languages of its examples.

Script ranges decide Arabic, Chinese, Russian; Latin languages are decided by counts of frequent function words.
"""
import re
from collections import Counter
from common import PATTERNS

FW = {
    'en': 'the of and to in is that for was with as are on by this from which be it at not have an',
    'fr': 'le la les des et du dans une est pour que qui par sur au plus avec sont ce il ne pas aux cette',
    'de': 'der die und das den von zu mit ist im für auf dem nicht eine als auch es sich ein wird des wurde bei',
    'es': 'el la los las de y en que del una por con para es se al como más su lo pero este fue son',
    'pt': 'o a os as de e em que do da dos das uma por com para é se ao não como mais no na um foi são pelo',
    'it': 'il lo la gli le di e che del della un una per con non è si sono come più nel anche alla dei',
}
FW = {k: frozenset(v.split()) for k, v in FW.items()}
WORD = re.compile(r"[^\W\d_]+")
LANGS = ('ar', 'zh', 'ru', 'en', 'fr', 'de', 'es', 'pt', 'it', 'other')


def lang_of(text):
    lat, ara, cyr, han = (len(p.findall(text)) for p in PATTERNS)
    # One Han character carries about as much text as three letters.
    score = {'latin': lat, 'ar': ara, 'ru': cyr, 'zh': 3 * han}
    k = max(score, key=score.get)
    if score[k] == 0:
        return 'other'
    if k != 'latin':
        return k
    c = Counter(w.lower() for w in WORD.findall(text))
    s = {l: sum(c[w] for w in ws) for l, ws in FW.items()}
    b = max(s, key=s.get)
    return b if s[b] >= 3 else 'other'
