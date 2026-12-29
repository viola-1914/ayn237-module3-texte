"""
Le service texte (contrat C3). La même application sert la doublure et le vrai service :
seul le « moteur » branché derrière change (variable d'environnement AYN_MODE).

    AYN_MODE=doublure  uvicorn ayn_texte.api:app --port 8003     (réponses fabriquées, jour 3)
    AYN_MODE=reel      uvicorn ayn_texte.api:app --port 8003     (vrais modèles, semaines 2-3)
"""

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from . import __version__
from .schemas import (DemandeCategories, DemandeEmpreintes, DemandeTexte, ListeCategories, ReponseAnalyse,
                      ReponseCategories, ReponseEmpreintes, ReponseNormalisation, ReponseSuggestions, Sante)

CONTRAT = Path(__file__).resolve().parents[2] / "contrats" / "C3_texte.openapi.yaml"


def creer_app(moteur) -> FastAPI:
    app = FastAPI(title="AllYouNeed 237 – C3 : service texte", version=__version__,
                  description="Module 3 (groupe 3) : empreintes de textes, catégorie, normalisation, suggestions. "
                              "Contrat de référence : /contrat")

    def pret():
        if not moteur.pret:
            raise HTTPException(503, moteur.etat)

    @app.get("/sante", response_model=Sante)
    def sante():
        return Sante(statut="ok" if moteur.pret else "degrade", version=__version__, modele=moteur.nom_modele,
                     dimension=moteur.dimension, doublure=moteur.doublure)

    @app.get("/contrat", include_in_schema=False)
    def contrat():
        return FileResponse(CONTRAT, media_type="application/yaml")

    @app.post("/v1/empreintes", response_model=ReponseEmpreintes)
    def empreintes(d: DemandeEmpreintes):
        pret()
        for t in d.textes:
            if not t or len(t) > 500:
                raise HTTPException(422, "Chaque texte doit faire de 1 à 500 caractères.")
        v = moteur.empreintes(d.textes, role=d.role, normaliser=d.normaliser)
        return ReponseEmpreintes(modele=moteur.nom_modele, dimension=moteur.dimension, empreintes=v.tolist())

    @app.get("/v1/categories", response_model=ListeCategories)
    def liste_categories():
        return ListeCategories(categories=moteur.liste_categories())

    @app.post("/v1/categories", response_model=ReponseCategories)
    def categories(d: DemandeCategories):
        pret()
        return ReponseCategories(modele=moteur.nom_classifieur, categories=moteur.categories(d.texte, d.k))

    @app.post("/v1/normalisation", response_model=ReponseNormalisation)
    def normalisation(d: DemandeTexte):
        r = moteur.normaliser(d.texte)
        return ReponseNormalisation(texte=d.texte, texte_normalise=r.texte,
                                    corrections=[c.__dict__ for c in r.corrections])

    @app.get("/v1/suggestions", response_model=ReponseSuggestions)
    def suggestions(prefixe: str = Query(min_length=1, max_length=100), k: int = Query(5, ge=1, le=10)):
        return ReponseSuggestions(prefixe=prefixe, suggestions=moteur.suggestions(prefixe, k))

    @app.post("/v1/analyse", response_model=ReponseAnalyse)
    def analyse(d: DemandeCategories):
        pret()
        r = moteur.normaliser(d.texte)
        v = moteur.empreintes([r.texte], role="requete", normaliser=False)[0]
        return ReponseAnalyse(texte=d.texte, texte_normalise=r.texte, corrections=[c.__dict__ for c in r.corrections],
                              modele=moteur.nom_modele, dimension=moteur.dimension, empreinte=v.tolist(),
                              categories=moteur.categories(r.texte, d.k))

    return app


def _moteur_depuis_env():
    mode = os.environ.get("AYN_MODE", "doublure").lower()
    if mode == "doublure":
        from .doublure import MoteurDoublure
        return MoteurDoublure(dimension=int(os.environ.get("AYN_DIMENSION", "768")))
    from .moteur import MoteurReel
    return MoteurReel.depuis_env()


app = creer_app(_moteur_depuis_env()) if os.environ.get("AYN_PAS_D_APP") != "1" else None
