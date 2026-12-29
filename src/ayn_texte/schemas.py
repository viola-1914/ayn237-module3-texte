"""Les formats du contrat C3 (contrats/C3_texte.openapi.yaml), en Pydantic pour FastAPI."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Texte = Field(min_length=1, max_length=500)


class Sante(BaseModel):
    statut: Literal["ok", "degrade"]
    service: Literal["texte"] = "texte"
    version: str
    modele: str
    dimension: int = Field(ge=1)
    doublure: bool


class DemandeTexte(BaseModel):
    model_config = ConfigDict(extra="forbid")
    texte: str = Texte


class DemandeEmpreintes(BaseModel):
    model_config = ConfigDict(extra="forbid")
    textes: list[str] = Field(min_length=1, max_length=64)
    role: Literal["requete", "document"] = "requete"
    normaliser: bool = True


class ReponseEmpreintes(BaseModel):
    modele: str
    dimension: int = Field(ge=1)
    empreintes: list[list[float]]


class DemandeCategories(BaseModel):
    model_config = ConfigDict(extra="forbid")
    texte: str = Texte
    k: int = Field(3, ge=1, le=20)


class Categorie(BaseModel):
    categorie: str
    probabilite: float = Field(ge=0, le=1)


class ReponseCategories(BaseModel):
    modele: str
    categories: list[Categorie]


class ListeCategories(BaseModel):
    categories: list[str]


class Changement(BaseModel):
    avant: str
    apres: str
    type: Literal["forme", "dimension", "unite", "orthographe"]


class ReponseNormalisation(BaseModel):
    texte: str
    texte_normalise: str
    corrections: list[Changement]


class Suggestion(BaseModel):
    texte: str
    score: float = Field(ge=0, le=1)
    source: Literal["lstm", "prefixe", "doublure"]


class ReponseSuggestions(BaseModel):
    prefixe: str
    suggestions: list[Suggestion]


class ReponseAnalyse(BaseModel):
    texte: str
    texte_normalise: str
    corrections: list[Changement]
    modele: str
    dimension: int = Field(ge=1)
    empreinte: list[float]
    categories: list[Categorie]
