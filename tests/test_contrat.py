"""
Tests de contrat : chaque réponse du service doit respecter contrats/C3_texte.openapi.yaml.
Ils tournent sur la doublure, et sur le vrai moteur quand ses artefacts sont présents
(AYN_ARTEFACTS=... ; sinon ce cas est sauté).
"""

import os
from pathlib import Path

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from ayn_texte.api import creer_app
from ayn_texte.doublure import MoteurDoublure

RACINE = Path(__file__).resolve().parents[1]
CONTRAT = yaml.safe_load((RACINE / "contrats" / "C3_texte.openapi.yaml").read_text(encoding="utf-8"))


def valider(reponse, nom_schema):
    schema = {"$ref": f"#/components/schemas/{nom_schema}", "components": CONTRAT["components"]}
    erreurs = list(Draft202012Validator(schema).iter_errors(reponse.json()))
    assert not erreurs, [e.message for e in erreurs]


def moteurs():
    yield pytest.param(MoteurDoublure(dimension=768), id="doublure")
    if os.environ.get("AYN_ARTEFACTS"):
        from ayn_texte.moteur import MoteurReel
        yield pytest.param(MoteurReel.depuis_env(), id="reel")


@pytest.fixture(params=list(moteurs()))
def client(request):
    return TestClient(creer_app(request.param))


def test_toutes_les_routes_du_contrat_existent(client):
    routes = {(r.path, m.lower()) for r in client.app.routes for m in getattr(r, "methods", [])}
    for chemin, operations in CONTRAT["paths"].items():
        for methode in operations:
            assert (chemin, methode) in routes, f"{methode.upper()} {chemin} manque"


def test_sante(client):
    r = client.get("/sante")
    assert r.status_code == 200
    valider(r, "Sante")


def test_empreintes(client):
    r = client.post("/v1/empreintes", json={"textes": ["robinet lavabo chromé", "cable 2,5mm²"], "role": "requete"})
    assert r.status_code == 200
    valider(r, "ReponseEmpreintes")
    d = r.json()
    v = np.array(d["empreintes"])
    assert v.shape == (2, d["dimension"])
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-4)


def test_empreintes_meme_texte_meme_vecteur(client):
    a = client.post("/v1/empreintes", json={"textes": ["Carreau 60 X 60"]}).json()["empreintes"][0]
    b = client.post("/v1/empreintes", json={"textes": ["carreau 60x60"]}).json()["empreintes"][0]
    assert np.allclose(a, b, atol=1e-5)          # la normalisation rend ces deux écritures identiques


@pytest.mark.parametrize("corps", [{"textes": []}, {"textes": ["x" * 501]}, {"textes": ["ok"], "role": "autre"},
                                   {"textes": ["ok"], "inconnu": 1}, {}])
def test_empreintes_invalides(client, corps):
    assert client.post("/v1/empreintes", json=corps).status_code == 422


def test_categories(client):
    r = client.post("/v1/categories", json={"texte": "disjoncteur 32A", "k": 3})
    assert r.status_code == 200
    valider(r, "ReponseCategories")
    cats = r.json()["categories"]
    assert len(cats) == 3
    assert cats == sorted(cats, key=lambda c: -c["probabilite"])
    liste = client.get("/v1/categories")
    valider(liste, "ListeCategories")
    assert all(c["categorie"] in liste.json()["categories"] for c in cats)


def test_normalisation(client):
    r = client.post("/v1/normalisation", json={"texte": "Carreau 60 X 60cm"})
    assert r.status_code == 200
    valider(r, "ReponseNormalisation")
    assert r.json()["texte_normalise"].startswith("carreau 60x60")


def test_suggestions(client):
    r = client.get("/v1/suggestions", params={"prefixe": "rob", "k": 3})
    assert r.status_code == 200
    valider(r, "ReponseSuggestions")
    assert len(r.json()["suggestions"]) <= 3
    assert client.get("/v1/suggestions", params={"prefixe": ""}).status_code == 422
    assert client.get("/v1/suggestions", params={"prefixe": "a", "k": 11}).status_code == 422


def test_analyse(client):
    r = client.post("/v1/analyse", json={"texte": "robinet lavabo chrome", "k": 2})
    assert r.status_code == 200
    valider(r, "ReponseAnalyse")
    d = r.json()
    assert len(d["empreinte"]) == d["dimension"] and len(d["categories"]) == 2
