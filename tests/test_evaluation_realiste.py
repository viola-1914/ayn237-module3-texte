"""Tests de la v0.3 : requêtes réalistes, mesures à plusieurs bonnes réponses, contrôle de la traduction."""

import numpy as np

from ayn_texte.evaluation import mesures_ensembles, moyenne_mesures
from ayn_texte.normalisation import normaliser
from ayn_texte.requetes_realistes import REQUETES, juger, recouvrement
from ayn_texte.traduction import controler, traduire_noms


def _p(nom, cat):
    return {"nom_fr": nom, "categorie": cat}


CATALOGUE = [_p("ROBINET LAVABO CHROME", "Sanitaire"), _p("DISJONCTEUR DIFFERENTIEL C20 LEGRAND", "Électricité"),
             _p("AMPOULE LED 12W", "Électricité"), _p("TUYAU PVC EVACUATION 100", "Plomberie"),
             _p("Câble rigide 2,5 mm² 100m", "Électricité"), _p("CARREAU 60X60 BLANC", "Carreaux")]


def test_jugement_des_requetes_realistes():
    gardees, ecartees = juger(CATALOGUE)
    par_texte = {r["texte"]: r for r in gardees}
    assert par_texte["water tap"]["pertinents"] == {0}
    assert par_texte["circuit breaker"]["pertinents"] == {1}
    assert par_texte["câble 2,5 mm²"]["pertinents"] == {4}
    assert par_texte["carreau 60 sur 60"]["pertinents"] == {5}
    assert "wardrobe" in ecartees                      # pas d'armoire dans ce catalogue : requête écartée
    assert len(gardees) + len(ecartees) == len(REQUETES)


def test_recouvrement_lexical():
    assert recouvrement("robinet lavabo", {0}, CATALOGUE) == 1.0
    assert recouvrement("water tap", {0}, CATALOGUE) == 0.0


def test_mesures_ensembles():
    S = np.array([[0.9, 0.8, 0.1, 0.0], [0.1, 0.2, 0.3, 0.9]])
    m = mesures_ensembles(S, [{0, 1}, {0}], k_max=4)
    assert m[0]["ndcg@10"] == 1.0 and m[0]["mrr@10"] == 1.0 and m[0]["succes@5"] == 1.0
    assert m[1]["mrr@10"] == 0.25 and 0 < m[1]["ndcg@10"] < 1
    assert abs(moyenne_mesures(m)["mrr@10"] - 0.625) < 1e-9


def test_dimension_ecrite_avec_sur():
    assert normaliser("carreau 60 sur 60").texte == "carreau 60x60"
    assert normaliser("pose sur 2 murs").texte == "pose sur 2 murs"


def test_traduction_controlee_et_dedoublonnee():
    appels = []

    def faux(textes):
        appels.append(list(textes))
        return [{"ROBINET LAVABO": "washbasin tap", "DISJONCTEUR C20": "C20 switch"}[t] for t in textes]

    en, infos = traduire_noms(["ROBINET LAVABO", "DISJONCTEUR C20", "ROBINET LAVABO"], faux)
    assert en == ["washbasin tap", "C20 switch", "washbasin tap"] and appels == [["ROBINET LAVABO", "DISJONCTEUR C20"]]
    c = controler(["ROBINET LAVABO", "DISJONCTEUR C20"], ["washbasin tap", "C20 switch"])
    assert c["par_terme"]["robinet"]["bien_traduits"] == 1 and c["par_terme"]["disjoncteur"]["bien_traduits"] == 0
    assert c["taux_termes_bien_traduits"] == 2 / 3          # robinet, lavabo justes ; disjoncteur faux
