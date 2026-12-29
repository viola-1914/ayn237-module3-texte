"""
Fabrication de requêtes d'utilisateurs à partir des noms de produits, pour évaluer la recherche.

Un client ne tape pas le nom exact : il tape 2 à 4 mots, souvent sans accents, parfois avec une faute
ou une autre écriture des unités. On imite cela de façon reproductible (graine fixe).
Ces requêtes sont fabriquées : il faudra les remplacer par de vraies requêtes quand l'appli tournera.
"""

import random
import re

from .normalisation import normaliser, sans_accents

MOTS_OUTILS = {"de", "du", "des", "la", "le", "les", "a", "à", "en", "et", "pour", "avec", "sans", "l", "d", "un",
               "une", "the", "of", "for", "with", "and", "in"}
RE_REFERENCE = re.compile(r"^(?=.*[a-z])(?=.*\d)[a-z0-9\-]{3,}$")     # ex. jd2045, gm464


def _faute(mot, rng):
    if len(mot) < 5:
        return mot
    i = rng.randrange(1, len(mot) - 1)
    choix = rng.random()
    if choix < 0.3:
        return mot[:i] + mot[i + 1:]                                   # lettre oubliée
    if choix < 0.55:
        return mot[:i] + mot[i + 1] + mot[i] + mot[i + 2:]            # deux lettres inversées
    if choix < 0.8:
        return mot[:i] + mot[i] + mot[i:]                              # lettre doublée
    return mot[:i] + rng.choice("aeinorstu") + mot[i + 1:]             # lettre remplacée


def _ecriture_unites(texte, rng):
    """Une autre écriture des unités et dimensions, comme un client pourrait la taper."""
    t = re.sub(r"(\d+)\.(\d+)", lambda m: f"{m.group(1)},{m.group(2)}" if rng.random() < 0.7 else m.group(0), texte)
    t = re.sub(r"(\d+(?:[.,]\d+)?) mm2", lambda m: m.group(1) + rng.choice(["mm²", " mm²", "mm2", " mm carré"]), t)
    t = re.sub(r"(\d+(?:[.,]\d+)?) kg", lambda m: m.group(1) + rng.choice(["kg", "kgs", " kilos"]), t)
    t = re.sub(r"(\d+)x(\d+)", lambda m: m.group(1) + rng.choice([" x ", "X", "*", " par "]) + m.group(2), t)
    t = re.sub(r"(\d+(?:[.,]\d+)?) (cm|mm|w|v|l|m)\b", lambda m: m.group(1) + rng.choice(["", " "]) + m.group(2), t)
    return t


def requete(nom, rng, bruit=False):
    mots = normaliser(nom).texte.split()
    utiles = [m for m in mots if m not in MOTS_OUTILS and not RE_REFERENCE.match(sans_accents(m))]
    if not utiles:
        utiles = mots
    tete, reste = utiles[0], utiles[1:]
    n = min(len(reste), rng.choice([1, 1, 2, 2, 3]))
    garde = sorted(rng.sample(range(len(reste)), n)) if n else []
    q = " ".join([tete] + [reste[i] for i in garde])
    if rng.random() < 0.5:
        q = sans_accents(q)
    if bruit:
        q = _ecriture_unites(q, rng)
        mots_q = q.split()
        candidats = [i for i, m in enumerate(mots_q) if len(m) >= 5 and m.isalpha()]
        if candidats:
            i = rng.choice(candidats)
            mots_q[i] = _faute(mots_q[i], rng)
        q = " ".join(mots_q)
    return q


def fabriquer_requetes(produits, graine=0, bruit=False):
    """Une requête par produit : [(texte, indice du produit)]."""
    rng = random.Random(graine)
    return [(requete(p["nom_fr"], rng, bruit), i) for i, p in enumerate(produits)]
