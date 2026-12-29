"""
Chargement du catalogue, quelle que soit sa source :
- le catalogue officiel du groupe 1 (contrat C1) en JSON ou CSV, avec les textes en français et en anglais ;
- en attendant, la base SQLite du groupe 3 (produits.db, textes en français seulement).

Chaque produit devient un dictionnaire : id, nom_fr, nom_en, desc_fr, desc_en, categorie, split.
nom_en / desc_en valent None quand la source n'a pas d'anglais.
"""

import csv
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from .normalisation import normaliser, sans_accents

# Noms de colonnes possibles dans le catalogue du groupe 1 (le contrat C1 n'est pas encore figé)
CHAMPS = {
    "id": ["id", "product_id", "produit_id", "identifiant", "_id", "uuid"],
    "nom_fr": ["nom_fr", "name_fr", "title_fr", "titre_fr", "nom", "name", "title"],
    "nom_en": ["nom_en", "name_en", "title_en", "titre_en"],
    "desc_fr": ["desc_fr", "description_fr", "short_description_fr", "description"],
    "desc_en": ["desc_en", "description_en", "short_description_en"],
    "categorie": ["categorie_propre", "category_clean", "categorie", "category", "categorie_nom", "category_name"],
    "split": ["split", "decoupage", "partition", "ensemble"],
}


def _valeur(ligne, cles, langue="fr"):
    """La première valeur non vide parmi « cles » ; un dictionnaire {"fr": …, "en": …} donne la langue voulue."""
    for c in cles:
        v = ligne.get(c)
        if isinstance(v, dict):
            v = v.get(langue)
        if v not in (None, ""):
            return v
    return None


def _depuis_lignes(lignes):
    produits = []
    for i, l in enumerate(lignes):
        p = {
            "id": _valeur(l, CHAMPS["id"]) or i + 1,
            "nom_fr": _valeur(l, CHAMPS["nom_fr"], "fr"),
            "nom_en": _valeur(l, CHAMPS["nom_en"], "en") or _valeur(l, ["nom", "name", "title"], "en"),
            "desc_fr": _valeur(l, CHAMPS["desc_fr"], "fr"),
            "desc_en": _valeur(l, CHAMPS["desc_en"], "en") or _valeur(l, ["description"], "en"),
            "categorie": _valeur(l, CHAMPS["categorie"], "fr"),
            "split": _valeur(l, CHAMPS["split"]),
        }
        if isinstance(p["categorie"], dict):
            p["categorie"] = p["categorie"].get("nom") or p["categorie"].get("name")
        if isinstance(p["nom_en"], str) and isinstance(p["nom_fr"], str) and p["nom_en"] == p["nom_fr"] \
                and not any(k in l for k in CHAMPS["nom_en"]):
            p["nom_en"] = None                         # « name » simple n'est pas une traduction
        if p["nom_fr"]:
            produits.append(p)
    return produits


def charger_sqlite(chemin):
    with sqlite3.connect(str(chemin)) as c:
        lignes = c.execute("""SELECT p.id, p.nom, p.description, c.nom, p.split FROM produits p
                              JOIN categories c ON c.id = p.categorie_id
                              WHERE p.garde = 1 ORDER BY p.id""").fetchall()
    return [{"id": i, "nom_fr": n, "nom_en": None, "desc_fr": d, "desc_en": None, "categorie": cat, "split": s}
            for i, n, d, cat, s in lignes]


def charger_catalogue(chemin, source="auto"):
    """Lit le catalogue. chemin : un fichier, ou un dossier où chercher (récursivement)."""
    chemin = Path(chemin)
    if chemin.is_dir():
        candidats = [p for motif in ("catalogue*.json", "produits*.json", "catalogue*.csv", "produits.db")
                     for p in sorted(chemin.rglob(motif))]
        if not candidats:
            raise FileNotFoundError(f"Aucun catalogue trouvé dans {chemin}")
        chemin = candidats[0]
    if source == "sqlite" or (source == "auto" and chemin.suffix == ".db"):
        produits = charger_sqlite(chemin)
    elif chemin.suffix == ".json":
        donnees = json.loads(chemin.read_text(encoding="utf-8"))
        if isinstance(donnees, dict):                     # {"produits": [...]} ou {"products": [...]}
            donnees = next(v for v in donnees.values() if isinstance(v, list))
        produits = _depuis_lignes(donnees)
    else:
        with open(chemin, encoding="utf-8", newline="") as f:
            produits = _depuis_lignes(list(csv.DictReader(f)))
    for p in produits:
        p["categorie"] = (p["categorie"] or "Divers").strip()
    return produits, str(chemin)


def fusionner_petites_categories(produits, minimum=5, cible="Divers"):
    """Une catégorie de moins de « minimum » produits ne peut pas s'apprendre : on la range dans Divers."""
    compte = Counter(p["categorie"] for p in produits)
    fusionnees = sorted(c for c, n in compte.items() if n < minimum and c != cible)
    for p in produits:
        if p["categorie"] in fusionnees:
            p["categorie"] = cible
    return fusionnees


def cle_jumeau(p):
    """Deux produits au nom identique (après normalisation) sont des « jumeaux »."""
    return sans_accents(normaliser(p["nom_fr"]).texte)


def decouper(produits, graine=0, parts=(0.7, 0.15, 0.15)):
    """
    Découpage entraînement / validation / test qui ne sépare jamais deux jumeaux.
    Si le catalogue a déjà un découpage (groupe 1), on le garde et on rattache seulement les jumeaux
    séparés au découpage du premier d'entre eux. Renvoie le nombre de produits déplacés.
    """
    groupes = defaultdict(list)
    for p in produits:
        groupes[cle_jumeau(p)].append(p)
    deplaces = 0
    if all(p.get("split") in ("train", "val", "test") for p in produits):
        for membres in groupes.values():
            s = membres[0]["split"]
            for m in membres[1:]:
                if m["split"] != s:
                    m["split"], deplaces = s, deplaces + 1
        return deplaces
    # Pas de découpage : par catégorie, groupe par groupe, de façon reproductible (hachage du nom)
    par_categorie = defaultdict(list)
    for cle, membres in groupes.items():
        par_categorie[membres[0]["categorie"]].append((hashlib.md5(f"{graine}{cle}".encode()).hexdigest(), membres))
    for liste in par_categorie.values():
        liste.sort()
        total = sum(len(m) for _, m in liste)
        cumul = 0
        for _, membres in liste:
            f = cumul / max(total, 1)
            s = "train" if f < parts[0] else ("val" if f < parts[0] + parts[1] else "test")
            for m in membres:
                m["split"] = s
            cumul += len(membres)
    return deplaces


def texte_document(p, langues=("fr", "en"), longueur=300):
    """Le texte d'une fiche produit pour les empreintes : nom(s) puis description(s), coupés."""
    morceaux = []
    for lg in langues:
        if p.get(f"nom_{lg}"):
            morceaux.append(p[f"nom_{lg}"])
    for lg in langues:
        if p.get(f"desc_{lg}"):
            morceaux.append(p[f"desc_{lg}"])
    texte = ". ".join(m.strip().rstrip(".") for m in morceaux if m)
    return texte[:longueur]
