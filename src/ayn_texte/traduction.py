"""
Traduction automatique FR → EN des noms de produits, pour la tâche bilingue, en attendant le catalogue
officiel du groupe 1 (qui aura les noms anglais).

Pourquoi pas `pipeline("translation")` : transformers 5 a supprimé cette tâche. On charge donc directement
le modèle MarianMT (Helsinki-NLP/opus-mt-fr-en, un Transformer encodeur-décodeur entraîné sur des corpus
parallèles OPUS) avec AutoTokenizer + AutoModelForSeq2SeqLM et on appelle `generate` (recherche en faisceau).
Cette voie marche avec transformers 4 et 5.

La traduction est contrôlée : un petit lexique de termes du métier (robinet → tap/faucet, disjoncteur →
breaker…) dit, pour les noms qui contiennent ce terme, si la traduction contient bien un équivalent anglais.
"""

import re
import time

from .normalisation import sans_accents

MODELE_PAR_DEFAUT = "Helsinki-NLP/opus-mt-fr-en"

# terme français (sans accents) → équivalents anglais acceptés
LEXIQUE_CONTROLE = {
    "robinet": ["tap", "faucet", "valve", "cock"],
    "disjoncteur": ["breaker", "circuit"],
    "interrupteur": ["switch"],
    "prise": ["socket", "outlet", "plug"],
    "cable": ["cable", "wire"],
    "ampoule": ["bulb", "lamp"],
    "tuyau": ["pipe", "hose", "tube"],
    "coude": ["elbow", "bend"],
    "lavabo": ["basin", "sink", "washbasin"],
    "evier": ["sink"],
    "peinture": ["paint"],
    "carreau": ["tile"],
    "ciment": ["cement"],
    "vis": ["screw"],
    "collier": ["collar", "clamp", "clip"],
    "douche": ["shower"],
    "lustre": ["chandelier", "light", "lamp"],
    "refrigerateur": ["fridge", "refrigerator"],
    "congelateur": ["freezer"],
    "tole": ["sheet", "plate"],
}


def charger_traducteur(modele=MODELE_PAR_DEFAUT, appareil=None, lot=32, faisceaux=4, longueur_max=64):
    """Rend une fonction liste de textes → liste de traductions. appareil : None/'cpu', 'cuda' ou 0."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(modele)
    m = AutoModelForSeq2SeqLM.from_pretrained(modele)
    dev = "cuda" if appareil in ("cuda", 0) and torch.cuda.is_available() else "cpu"
    m.to(dev).eval()

    def traduire(textes):
        sortie = []
        for i in range(0, len(textes), lot):
            enc = tok(list(textes[i:i + lot]), return_tensors="pt", padding=True, truncation=True, max_length=128)
            enc = {k: v.to(dev) for k, v in enc.items()}
            with torch.no_grad():
                gen = m.generate(**enc, num_beams=faisceaux, max_new_tokens=longueur_max)
            sortie += [t.strip() for t in tok.batch_decode(gen, skip_special_tokens=True)]
        return sortie

    return traduire


def traduire_noms(noms, traduire):
    """Traduit chaque nom différent une seule fois (beaucoup de noms se répètent), en gardant l'ordre."""
    uniques = list(dict.fromkeys(noms))
    debut = time.time()
    trad = dict(zip(uniques, traduire(uniques)))
    return [trad[n] for n in noms], {"noms_uniques": len(uniques), "secondes": round(time.time() - debut, 1)}


def controler(noms_fr, noms_en):
    """Pour chaque terme du lexique présent dans un nom français : la traduction contient-elle un équivalent ?"""
    par_terme, ok, n = {}, 0, 0
    for fr, en in zip(noms_fr, noms_en):
        f = sans_accents(fr.lower())
        e = en.lower()
        for terme, equivalents in LEXIQUE_CONTROLE.items():
            if re.search(rf"\b{terme}s?\b", f):
                bon = any(eq in e for eq in equivalents)
                t = par_terme.setdefault(terme, [0, 0])
                t[0] += bon
                t[1] += 1
                ok, n = ok + bon, n + 1
    vides = sum(1 for e in noms_en if not e.strip())
    copies = sum(1 for f, e in zip(noms_fr, noms_en) if f.strip().lower() == e.strip().lower())
    return {"termes_controles": n, "taux_termes_bien_traduits": ok / n if n else None,
            "par_terme": {t: {"bien_traduits": a, "noms": b} for t, (a, b) in sorted(par_terme.items())},
            "traductions_vides": vides, "traductions_identiques_au_francais": copies}
