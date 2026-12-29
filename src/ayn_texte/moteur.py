"""
Le vrai moteur du service texte : il charge les artefacts produits par le banc d'essai
(dossier AYN_ARTEFACTS, voir experiences.exporter_service) et le modèle d'empreintes retenu.
"""

import json
import os
from pathlib import Path

import numpy as np

from .encodeurs import EncodeurHachage, EncodeurPhrases, preparer
from .normalisation import Correcteur, normaliser
from .suggestions import Prefixe, SuggesteurLSTM, decouper_contexte, en_probabilites


def trouver_config(dossier):
    dossier = Path(dossier)
    for c in (dossier / "config_service.json", dossier / "service" / "config_service.json"):
        if c.exists():
            return c
    raise FileNotFoundError(f"config_service.json introuvable dans {dossier}")


class MoteurReel:
    doublure = False

    def __init__(self, dossier, appareil="cpu", faux_encodeur=False):
        fichier = trouver_config(dossier)
        d = fichier.parent
        cfg = json.loads(fichier.read_text(encoding="utf-8"))
        self.config = cfg
        self.nom_modele, self.dimension = cfg["modele"], int(cfg["dimension"])
        self.etat = "chargement"
        self.pret = False
        if faux_encodeur:
            self.encodeur = EncodeurHachage(self.dimension)
            self.nom_modele = "hachage (test)"
        else:
            self.encodeur = EncodeurPhrases(cfg["modele"], cfg.get("prefixe_requete", ""),
                                            cfg.get("prefixe_document", ""), appareil)
        self.correcteur = Correcteur(json.loads((d / "vocabulaire.json").read_text(encoding="utf-8")))
        self._charger_classifieur(d / cfg["classifieur"], cfg["classifieur_type"])
        corpus = json.loads((d / "suggestions_corpus.json").read_text(encoding="utf-8"))
        self.prefixe = Prefixe(corpus, bigramme=True)
        self.methode = cfg.get("suggestions", "prefixe + bigramme")
        self.lstm = SuggesteurLSTM.charger(d / "suggestions_lstm.pt") if "lstm" in self.methode else None
        self.pret, self.etat = True, "prêt"

    def _charger_classifieur(self, chemin, type_):
        self.nom_classifieur = f"{type_} sur {self.nom_modele}"
        if type_ == "mlp":
            import torch
            from .classifieur import ClassifieurMLP
            paquet = torch.load(chemin, map_location="cpu", weights_only=False)
            clf = ClassifieurMLP(**paquet["reglages"])
            clf.classes = paquet["classes"]
            clf.reseau = clf._reseau(self.dimension, len(clf.classes))
            clf.reseau.load_state_dict(paquet["poids"])
            clf.reseau.eval()
        else:
            import joblib
            from .classifieur import ClassifieurLogistique
            paquet = joblib.load(chemin)
            clf = ClassifieurLogistique.__new__(ClassifieurLogistique)
            clf.m, clf.classes = paquet["modele"], paquet["classes"]
        self.classifieur = clf

    @classmethod
    def depuis_env(cls):
        return cls(os.environ.get("AYN_ARTEFACTS", "artefacts"), os.environ.get("AYN_APPAREIL", "cpu"),
                   os.environ.get("AYN_FAUX_ENCODEUR") == "1")

    # --- l'interface du service (voir api.py)
    def normaliser(self, texte):
        return normaliser(texte, self.correcteur)

    def empreintes(self, textes, role="requete", normaliser=True):
        if normaliser:
            textes = [self.normaliser(t).texte for t in textes]
        return np.asarray(self.encodeur.encoder(textes, role), dtype="float32")

    def liste_categories(self):
        return list(self.config.get("categories") or self.classifieur.classes)

    def categories(self, texte, k=3):
        v = self.empreintes([texte], role="requete")
        proba = self.classifieur.probabilites(v)[0]
        ordre = np.argsort(-proba)[:k]
        return [{"categorie": str(self.classifieur.classes[i]), "probabilite": round(float(proba[i]), 4)} for i in ordre]

    def suggestions(self, prefixe, k=5):
        avant, mot = decouper_contexte(prefixe)
        if self.methode == "lstm + vocabulaire":
            liste = self.lstm.reclasser(prefixe, self.prefixe.candidats(avant, mot, 30), k)
            source = "lstm"
        elif self.methode == "lstm":
            liste, source = self.lstm.generer(prefixe, k), "lstm"
        else:
            liste = [(w, s) for w, s in self.prefixe.candidats(avant, mot, k)]
            source = "prefixe"
        debut = (avant + " ") if avant else ""
        return [{"texte": debut + w, "score": round(p, 4), "source": source} for w, p in en_probabilites(liste)]
