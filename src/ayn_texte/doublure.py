"""
La doublure du service texte (jour 3) : elle respecte le contrat C3 mais fabrique ses réponses.
- Empreintes : un vecteur pseudo-aléatoire tiré du texte normalisé (même texte → même vecteur),
  donc deux requêtes identiques se « ressemblent », et rien d'autre.
- Catégories : quelques mots-clés évidents (robinet → Plomberie…), sinon Divers.
- Suggestions : un petit vocabulaire fixe, par préfixe.
La normalisation, elle, est la vraie (elle ne coûte rien).
"""

import hashlib

import numpy as np

from .normalisation import normaliser, sans_accents

CATEGORIES = ["Appareillage", "Plomberie", "Électricité", "Sanitaire", "Électroménagers", "Peinture et enduits",
              "Divers", "Étanchéité", "Carreaux", "Ameublements", "Matériaux de construction",
              "Luminaires et lustres", "Décoration", "Visserie et fixations", "Tôles et accessoires"]
MOTS_CLES = {"robinet": "Sanitaire", "lavabo": "Sanitaire", "wc": "Sanitaire", "douche": "Sanitaire",
             "tuyau": "Plomberie", "pvc": "Plomberie", "coude": "Plomberie", "vanne": "Plomberie",
             "cable": "Électricité", "fil": "Électricité", "disjoncteur": "Appareillage", "prise": "Appareillage",
             "interrupteur": "Appareillage", "ampoule": "Luminaires et lustres", "lampe": "Luminaires et lustres",
             "peinture": "Peinture et enduits", "enduit": "Peinture et enduits", "carreau": "Carreaux",
             "ciment": "Matériaux de construction", "tole": "Tôles et accessoires", "vis": "Visserie et fixations",
             "refrigerateur": "Électroménagers", "congelateur": "Électroménagers", "armoire": "Ameublements",
             "etancheite": "Étanchéité"}
VOCABULAIRE = ["robinet de lavabo", "robinet mitigeur", "tuyau pvc 110", "tuyau pvc 32", "coude pvc 90",
               "câble électrique 2.5 mm2", "câble électrique 1.5 mm2", "disjoncteur 32 a", "disjoncteur différentiel",
               "prise murale double", "interrupteur va-et-vient", "ampoule led 9 w", "peinture à eau blanche",
               "peinture glycéro", "carreau 60x60", "carreau 45x45", "ciment sac de 50 kg", "tôle bac alu",
               "vis à bois", "réfrigérateur", "congélateur coffre", "lavabo sur colonne", "wc complet",
               "douchette", "siphon de lavabo", "vanne d'arrêt", "colle pvc", "enduit de lissage"]


class MoteurDoublure:
    doublure = True
    pret = True
    etat = "doublure"
    nom_modele = "doublure-hachage"
    nom_classifieur = "doublure-mots-cles"

    def __init__(self, dimension=768):
        self.dimension = dimension

    def normaliser(self, texte):
        return normaliser(texte)

    def empreintes(self, textes, role="requete", normaliser=True):
        sortie = np.empty((len(textes), self.dimension), dtype="float32")
        for i, t in enumerate(textes):
            cle = (self.normaliser(t).texte if normaliser else t).encode("utf-8")
            graine = int.from_bytes(hashlib.sha256(cle).digest()[:8], "little")
            v = np.random.default_rng(graine).standard_normal(self.dimension)
            sortie[i] = v / np.linalg.norm(v)
        return sortie

    def liste_categories(self):
        return list(CATEGORIES)

    def categories(self, texte, k=3):
        mots = sans_accents(self.normaliser(texte).texte).split()
        principale = next((MOTS_CLES[m.rstrip("sx")] for m in mots if m.rstrip("sx") in MOTS_CLES), "Divers")
        autres = [c for c in CATEGORIES if c != principale]
        proba = [0.7] + [0.3 / (len(CATEGORIES) - 1)] * (len(CATEGORIES) - 1)
        return [{"categorie": c, "probabilite": round(p, 4)} for c, p in zip([principale] + autres, proba)][:k]

    def suggestions(self, prefixe, k=5):
        p = sans_accents(prefixe.lower()).strip()
        trouves = [v for v in VOCABULAIRE if sans_accents(v).startswith(p)]
        return [{"texte": v, "score": round(1 / (i + 1), 4), "source": "doublure"} for i, v in enumerate(trouves[:k])]
