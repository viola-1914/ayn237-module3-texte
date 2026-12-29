"""
Normalisation des requêtes et des textes du catalogue.

Les textes de buildforlong.com sont courts, bilingues et pleins d'unités : « 60 X 60 », « 2,5mm² »,
« sac de 50kgs ». On ramène chaque écriture à une forme unique, pour que la requête et le produit
se ressemblent, puis on corrige les fautes de frappe avec le vocabulaire du catalogue.

    >>> normaliser("Carreau 60 X 60cm").texte
    'carreau 60x60 cm'
    >>> normaliser("cable 2,5mm²").texte
    'cable 2.5 mm2'
"""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

# --- unités : toutes les écritures rencontrées → une forme canonique
UNITES = {
    "mm2": ["mm2", "mm²", "mmcarre", "mmcarré", "mm carre", "mm carré", "sqmm"],
    "mm": ["mm", "millimetre", "millimètre", "millimetres", "millimètres", "millimeter", "millimeters"],
    "cm": ["cm", "centimetre", "centimètre", "centimetres", "centimètres", "centimeter", "centimeters"],
    "m": ["m", "mtr", "mtrs", "metre", "mètre", "metres", "mètres", "meter", "meters", "ml"],
    "kg": ["kg", "kgs", "kilo", "kilos", "kilogramme", "kilogrammes", "kilogram", "kilograms"],
    "g": ["g", "gr", "grs", "gramme", "grammes", "gram", "grams"],
    "l": ["l", "lt", "ltr", "ltrs", "litre", "litres", "liter", "liters"],
    "w": ["w", "watt", "watts"],
    "kw": ["kw", "kilowatt", "kilowatts"],
    "v": ["v", "volt", "volts"],
    "a": ["a", "amp", "amps", "ampere", "ampère", "amperes", "ampères"],
    "pouce": ["pouce", "pouces", "inch", "inches", "''", '"', "po"],
    "btu": ["btu"],
    "cv": ["cv", "hp"],
}
# NB : « ml » est ici le mètre linéaire (vendu au mètre), courant en quincaillerie.
_UNITE_DE = {v: k for k, vs in UNITES.items() for v in vs}
_ALTERNATIVES = sorted(_UNITE_DE, key=len, reverse=True)
_NOMBRE = r"\d+(?:\.\d+)?(?:/\d+)?"
_RE_UNITE = re.compile(
    r"(?<![\w.])(" + _NOMBRE + r")\s*(" + "|".join(re.escape(u) for u in _ALTERNATIVES) + r")(?![\w²])",
    re.IGNORECASE)
_RE_DIMENSION = re.compile(r"(?<![\w.])(" + _NOMBRE + r")(?:\s*(?:x|\*|×|par|sur)\s*(" + _NOMBRE + r")){1,2}",
                           re.IGNORECASE)
_RE_MOT = re.compile(r"[a-zà-öø-ÿœæ]+", re.IGNORECASE)


def sans_accents(texte: str) -> str:
    texte = unicodedata.normalize("NFKD", texte)
    return "".join(c for c in texte if not unicodedata.combining(c))


def mots(texte: str) -> list:
    """Mots simples pour l'indexation lexicale : minuscules, sans accents."""
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", sans_accents(texte.lower().replace("œ", "oe")))


@dataclass
class Correction:
    avant: str
    apres: str
    type: str          # 'unite', 'dimension', 'orthographe', 'forme'


@dataclass
class Resultat:
    texte_original: str
    texte: str
    corrections: list = field(default_factory=list)


def _dimension(m: re.Match) -> str:
    nombres = re.findall(_NOMBRE, m.group(0))
    return "x".join(nombres)


def normaliser(texte: str, correcteur: "Correcteur | None" = None) -> Resultat:
    """Ramène un texte à sa forme canonique. Avec un correcteur, corrige aussi l'orthographe."""
    original = texte
    corrections = []
    t = unicodedata.normalize("NFKC", texte or "")
    t = t.replace("’", "'").replace("″", '"').replace("“", '"').replace("”", '"')
    t = t.replace("²", "2").replace("³", "3").replace("×", "x")
    t = t.lower()
    t = re.sub(r"(\d),(\d)", r"\1.\2", t)                     # 2,5 → 2.5
    if t != (texte or "").lower():
        corrections.append(Correction((texte or "").lower(), t, "forme"))

    def dim(m):
        nouveau = _dimension(m)
        if nouveau != m.group(0):
            corrections.append(Correction(m.group(0), nouveau, "dimension"))
        return nouveau
    t = _RE_DIMENSION.sub(dim, t)

    def unite(m):
        u = _UNITE_DE.get(m.group(2).lower().replace("²", "2"))
        nouveau = f"{m.group(1)} {u}"
        if nouveau != m.group(0):
            corrections.append(Correction(m.group(0), nouveau, "unite"))
        return nouveau
    t = _RE_UNITE.sub(unite, t)
    # unité collée à une dimension : 60x60cm → 60x60 cm
    t = re.sub(r"(\d)(x\d+(?:\.\d+)?)(mm2|mm|cm|m)\b", r"\1\2 \3", t)
    t = re.sub(r"\s+", " ", t).strip()

    if correcteur is not None:
        sortie = []
        for morceau in re.split(r"(\s+)", t):
            if _RE_MOT.fullmatch(morceau or "-"):
                c = correcteur.corriger(morceau)
                if c != morceau:
                    corrections.append(Correction(morceau, c, "orthographe"))
                    morceau = c
            sortie.append(morceau)
        t = "".join(sortie)
    return Resultat(original, t, corrections)


def distance(a: str, b: str, limite: int = 2) -> int:
    """Distance de Damerau-Levenshtein (inversion de 2 lettres = 1 faute), arrêtée au-delà de « limite »."""
    if abs(len(a) - len(b)) > limite:
        return limite + 1
    precedente2, precedente = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        courante = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cout = 0 if a[i - 1] == b[j - 1] else 1
            courante[j] = min(precedente[j] + 1, courante[j - 1] + 1, precedente[j - 1] + cout)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                courante[j] = min(courante[j], precedente2[j - 2] + 1)
        if min(courante) > limite:
            return limite + 1
        precedente2, precedente = precedente, courante
    return precedente[-1]


class Correcteur:
    """
    Corrige les fautes de frappe avec le vocabulaire du catalogue (style SymSpell simplifié).
    Un mot connu (aux accents près) n'est jamais changé. Sinon on prend le mot du vocabulaire le plus
    fréquent à 1 faute (mots de 4 à 7 lettres) ou 2 fautes (8 lettres et plus).
    """

    def __init__(self, textes):
        compte = Counter()
        for t in textes:
            for m in _RE_MOT.findall(normaliser(t).texte):
                if len(m) >= 3:
                    compte[m] += 1
        self.frequence = compte
        self.connus = {sans_accents(m) for m in compte}
        self.par_longueur = {}
        for m in compte:
            self.par_longueur.setdefault(len(m), []).append(m)

    def corriger(self, mot: str) -> str:
        if len(mot) < 4 or sans_accents(mot) in self.connus:
            return mot
        limite = 1 if len(mot) < 8 else 2
        cle = sans_accents(mot)
        meilleur, meilleur_score = mot, None
        for longueur in range(len(mot) - limite, len(mot) + limite + 1):
            for candidat in self.par_longueur.get(longueur, []):
                d = distance(cle, sans_accents(candidat), limite)
                if d <= limite:
                    score = (d, -self.frequence[candidat])
                    if meilleur_score is None or score < meilleur_score:
                        meilleur, meilleur_score = candidat, score
        return meilleur
