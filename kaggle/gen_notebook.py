"""
Génère kaggle/module3_experiences.ipynb : le banc d'essai complet du module 3 sur le GPU de Kaggle.
Le code du dépôt (src/, pipeline/, config/, contrats/) est embarqué dans le notebook (zip en base64) :
pas besoin de rendre le dépôt public. Relancer ce script après chaque modification du code.

    python kaggle/gen_notebook.py
"""

import base64
import io
import json
import zipfile
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
cellules = []


def md(t):
    cellules.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n")})


def code(t):
    cellules.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n")})


def code_embarque():
    tampon = io.BytesIO()
    with zipfile.ZipFile(tampon, "w", zipfile.ZIP_DEFLATED) as z:
        for dossier in ("src", "pipeline", "config", "contrats"):
            for f in sorted((RACINE / dossier).rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts:
                    z.write(f, f.relative_to(RACINE).as_posix())
        z.write(RACINE / "README.md", "README.md")
    return base64.b64encode(tampon.getvalue()).decode()


md(r"""
# AllYouNeed 237 – module 3 (groupe 3) : le banc d'essai du langage

Ce notebook fait, sur le GPU de Kaggle, toutes les mesures du module 3, chacune suivie dans **MLflow** :

1. **Comparaison de 9 encodeurs de texte** : deux bases TF-IDF (mots, caractères), le CLIP multilingue déjà
   utilisé, paraphrase-multilingual (MiniLM, mpnet), LaBSE, multilingual-e5 (small, base, large).
   Cinq tâches : recherche en français (requêtes fabriquées propres et bruitées), effet de la normalisation,
   **requêtes réalistes** écrites comme un client (synonymes, besoin, métier, anglais, fautes), recherche
   bilingue FR ↔ EN, catégorie à partir du texte ; plus la latence sur processeur.
2. **Choix du modèle** du service (règle écrite dans le rapport) et fusion avec le TF-IDF.
3. **Classifieur de catégorie** : régression logistique et petit réseau PyTorch, F1 par catégorie, matrice de confusion.
4. **Suggestions de fin de requête** : LSTM par caractères (PyTorch, arrêt anticipé : on garde la meilleure
   époque de validation) contre recherche par préfixe.
5. **Empreintes de tous les produits** (l'étape du pipeline) pour le groupe 4.
6. **Rapport** régénéré, et un seul zip à télécharger : `resultats_module3.zip`.

**Réglages (Settings, à droite)** : Accelerator = **GPU T4 x2**, Internet = **On**.
**Données** : avec **Add Input**, le dataset `bfl-catalogue-propre` (ou, dès qu'il existe, le catalogue
officiel du groupe 1 : un fichier `catalogue*.json` ou `catalogue*.csv`). Durée : 30 à 45 minutes,
surtout pour télécharger les modèles.
""")

code(r"""
!pip install -q mlflow sentence-transformers sentencepiece sacremoses
""")

code(r"""
# Le code du dépôt du groupe 3, embarqué dans ce notebook
import base64, io, os, sys, zipfile, glob, json, time, subprocess, urllib.request
from pathlib import Path
TRAVAIL = Path("/kaggle/working")
CODE = TRAVAIL / "ayn237-module3-texte"
SORTIE = TRAVAIL / "resultats_module3"
CODE_ZIP = "@@CODE@@"
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE_ZIP))).extractall(CODE)
sys.path.insert(0, str(CODE / "src"))
SORTIE.mkdir(exist_ok=True)

import numpy as np, pandas as pd, torch
from ayn_texte import experiences as X, __version__
from ayn_texte.rapport import ecrire_rapport
APPAREIL = "cuda" if torch.cuda.is_available() else "cpu"
print("module 3, version", __version__, "· appareil :", APPAREIL,
      torch.cuda.get_device_name(0) if APPAREIL == "cuda" else "(pas de GPU : vérifie Settings > Accelerator)")
""")

code(r"""
# Le catalogue : celui du groupe 1 s'il est là, sinon la base du groupe 3
candidats = []
for motif in ("catalogue*.json", "catalogue*.csv", "produits.db"):
    candidats += sorted(glob.glob(f"/kaggle/input/**/{motif}", recursive=True))
assert candidats, "Aucun catalogue : ajoute le dataset au notebook avec « Add Input »."
CATALOGUE = candidats[0]
print("Catalogue :", CATALOGUE)
""")

md("## 1. Suivi MLflow")

code(r"""
import mlflow
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
SUIVI = SORTIE / "suivi_mlflow"
SUIVI.mkdir(exist_ok=True)
os.chdir(SUIVI)
serveur = subprocess.Popen(["mlflow", "server", "--host", "127.0.0.1", "--port", "5000",
                            "--backend-store-uri", "sqlite:///mlflow.db", "--artifacts-destination", "./mlartifacts"],
                           stdout=open(SUIVI / "serveur.log", "w"), stderr=subprocess.STDOUT)
os.chdir(TRAVAIL)
for _ in range(90):
    try:
        urllib.request.urlopen("http://127.0.0.1:5000/health", timeout=2)
        break
    except Exception:
        time.sleep(2)
else:
    raise RuntimeError("Le serveur MLflow n'a pas démarré : regarde suivi_mlflow/serveur.log")
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("ayn237-module3-texte")
print("MLflow prêt")
""")

md(r"""
## 2. Les données

Catégories de moins de 5 produits rangées dans Divers ; découpage entraînement / validation / test qui ne
sépare jamais deux produits au nom identique ; une requête propre et une requête bruitée fabriquées par produit.
""")

code(r"""
ctx = X.preparer_donnees(CATALOGUE)
d = ctx.resultats["donnees"]
print(f"{d['produits']} produits, {d['avec_anglais']} avec un nom anglais, découpage {d['decoupage']}")
print("Catégories :", d["categories"])
print("Exemples de requêtes :", [q for q, _ in ctx.requetes_propres[:5]], [q for q, _ in ctx.requetes_bruitees[:5]])
with mlflow.start_run(run_name="donnees"):
    mlflow.log_params({"catalogue": Path(CATALOGUE).name, "produits": d["produits"], "avec_anglais": d["avec_anglais"]})
    mlflow.log_dict(d, "donnees.json")
""")

md(r"""
## 3. L'anglais pour la tâche bilingue

Si le catalogue n'a pas de noms anglais (cas du catalogue du groupe 3), on les obtient par traduction
automatique (MarianMT `Helsinki-NLP/opus-mt-fr-en`) en attendant le catalogue officiel. C'est écrit dans le rapport.
transformers 5 a supprimé `pipeline("translation")` : le modèle est chargé directement
(`AutoModelForSeq2SeqLM` + `generate`), et la traduction est contrôlée avec un lexique de termes du métier.
""")

code(r"""
import transformers
print("transformers", transformers.__version__)
MODELES_TRADUCTION = [os.environ.get("AYN_MODELE_TRADUCTION", "Helsinki-NLP/opus-mt-fr-en"), "Helsinki-NLP/opus-mt-tc-big-fr-en"]
for modele_trad in MODELES_TRADUCTION:
    try:
        tr = X.traduire_si_besoin(ctx, modele=modele_trad, appareil=APPAREIL)
        break
    except Exception as e:
        print(f"⚠ traduction impossible avec {modele_trad} : {e}")
else:
    raise RuntimeError("Aucune traduction possible : la tâche bilingue ne peut pas être mesurée. Regarde l'erreur ci-dessus.")
print("Anglais :", ctx.anglais)
if tr:
    c = tr["controle"]
    print(f"{tr['noms_uniques']} noms traduits en {tr['secondes']} s ; termes du métier bien traduits : "
          f"{c['taux_termes_bien_traduits']:.2f} ({c['termes_controles']} occurrences)")
    if (c["taux_termes_bien_traduits"] or 0) < 0.6:
        print("⚠ traduction de qualité faible : les chiffres bilingues seront à lire avec prudence")
    display(pd.DataFrame(c["par_terme"]).T)
    display(pd.DataFrame(tr["exemples"][:12], columns=["français", "anglais (traduction automatique)"]))
""")

md(r"""
## 4. Comparaison des 9 encodeurs

Pour chacun : recherche en français (propre ; bruitée sans normalisation, normalisée, corrigée), requêtes
réalistes, bilingue, catégorie (régression logistique), latence d'une requête sur processeur. Un essai MLflow par modèle.
""")

code(r"""
MODELES = ["tfidf-mots", "tfidf-caracteres", "clip-multilingue", "paraphrase-minilm", "paraphrase-mpnet",
           "labse", "e5-small", "e5-base", "e5-large"]
debut = time.time()
X.comparer_modeles(ctx, MODELES, appareil=APPAREIL)
print(f"\nTerminé en {(time.time() - debut) / 60:.1f} min")
""")

code(r"""
lignes = []
for cle, r in ctx.resultats["comparaison"].items():
    if "erreur" in r:
        continue
    bi = r.get("bilingue", {})
    lignes.append({"modèle": cle, "dim": r["dimension"], "FR R@1": r["propre"]["rappel@1"], "FR R@5": r["propre"]["rappel@5"],
                   "FR MRR": r["propre"]["mrr@10"], "bruitée brute R@5": r["bruitee_sans_normalisation"]["rappel@5"],
                   "bruitée normalisée R@5": r["bruitee_normalisee"]["rappel@5"],
                   "bruitée corrigée R@5": r["bruitee_normalisee_corrigee"]["rappel@5"],
                   "réalistes nDCG@10": r.get("realiste", {}).get("ndcg@10"),
                   "réalistes P@5": r.get("realiste", {}).get("precision@5"),
                   "FR→EN R@1": bi.get("fr_vers_en", {}).get("rappel@1"), "EN→FR R@1": bi.get("en_vers_fr", {}).get("rappel@1"),
                   "catégorie F1": r["categorie"]["f1_macro"], "latence CPU ms": r.get("latence_cpu_ms")})
bilan = pd.DataFrame(lignes).set_index("modèle")
bilan.round(3)
""")

md(r"""
## 4 bis. Requêtes réalistes : la comparaison honnête

Les requêtes fabriquées reprennent les mots du nom du produit : cela avantage le TF-IDF. Ici, des requêtes écrites
comme un client (synonymes, besoin, métier, anglais, fautes), chacune avec tous ses produits pertinents.
""")

code(r"""
rr = ctx.resultats["requetes_realistes"]
print(f"{rr['gardees']} requêtes réalistes ; écartées faute de produit : {rr['ecartees_sans_produit']}")
print(f"Recouvrement lexical (part des mots de la requête présents dans un bon produit) : "
      f"fabriquées {rr['recouvrement_lexical_requetes_fabriquees']:.2f}, réalistes {rr['recouvrement_lexical_requetes_realistes']:.2f}")
lignes = {}
for cle, r in ctx.resultats["comparaison"].items():
    if "realiste" not in r:
        continue
    ligne = {"fabriquées MRR@10": r["propre"]["mrr@10"], "réalistes nDCG@10": r["realiste"]["ndcg@10"],
             "réalistes P@5": r["realiste"]["precision@5"], "mots peu partagés nDCG": r["realiste"]["recouvrement_faible"].get("ndcg@10")}
    ligne.update({f"{g} nDCG": v["ndcg@10"] for g, v in r["realiste"]["par_genre"].items()})
    lignes[cle] = ligne
pd.DataFrame(lignes).T.round(3)
""")

md("## 5. Le modèle retenu pour le service")

code(r"""
choix = X.choisir_modele(ctx, latence_max_ms=150)
fusion = X.fusion_lexicale(ctx, choix)
print("Fusion RRF avec le TF-IDF :", {k: round(v["rappel@5"], 3) for k, v in (fusion or {}).items() if k != "realiste"})
if fusion and "realiste" in fusion:
    print("Requêtes réalistes nDCG@10 :", {k: round(v["ndcg@10"], 3) for k, v in fusion["realiste"].items()})
pd.DataFrame(ctx.resultats["choix"]["tableau"]).T.sort_values("score_global", ascending=False)
""")

md(r"""
## 6. Classifieur de catégorie (texte seul)

Régression logistique (force choisie sur la validation) et perceptron PyTorch (arrêt anticipé sur le F1 macro),
entraînés sur les fiches et des requêtes fabriquées des produits d'entraînement.
""")

code(r"""
res_clf = X.entrainer_classifieur(ctx)
m = res_clf[res_clf["retenu"]]
pd.DataFrame(m["par_categorie"]).T.round(3)
""")

md(r"""
## 7. Suggestions de fin de requête : LSTM par caractères contre préfixe
""")

code(r"""
res_sug = X.entrainer_suggestions(ctx, appareil=APPAREIL, epoques=30)
print(f"Poids gardés : époque {res_sug['meilleure_epoque']} sur {res_sug['epoques_faites']} "
      f"(validation {res_sug['bits_par_caractere_val']:.3f} bits/caractère)")
display(pd.DataFrame(res_sug["methodes"]).T[["exactitude@1", "exactitude@5", "mrr@5", "ms_par_suggestion"]].round(3))
pd.DataFrame(res_sug["exemples"]).T
""")

md(r"""
## 8. Export : artefacts du vrai service et empreintes de tous les produits (pour le groupe 4)
""")

code(r"""
config = X.exporter_service(ctx, SORTIE / "artefacts_service")
print(json.dumps(config, ensure_ascii=False, indent=2))

# L'étape du pipeline, avec le modèle retenu, sur le même catalogue
sys.path.insert(0, str(CODE / "pipeline"))
import yaml, etape_empreintes_textes as etape
cfg = yaml.safe_load((CODE / "config" / "config.yaml").read_text(encoding="utf-8"))
cfg.update({"modele_texte": choix, "appareil": APPAREIL, "sortie": str(SORTIE / "empreintes_texte"),
            "catalogue": {"source": "auto", "chemin": CATALOGUE}})
(CODE / "config" / "config_kaggle.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
etape.main(["--config", str(CODE / "config" / "config_kaggle.yaml")])
with mlflow.start_run(run_name=f"export service ({choix})"):
    mlflow.log_params({k: str(v) for k, v in config.items() if k != "categories"})
    mlflow.log_artifacts(str(SORTIE / "artefacts_service"), "artefacts_service")
    mlflow.log_artifact(str(SORTIE / "empreintes_texte" / "manifeste.json"))
""")

md("## 9. Rapport et zip à télécharger")

code(r"""
ctx.resultats["anglais"] = ctx.anglais
X.ecrire_resultats(ctx, SORTIE / "resultats.json")
rapport = ecrire_rapport(ctx.resultats, SORTIE / "rapport")
import shutil
shutil.make_archive(str(TRAVAIL / "resultats_module3"), "zip", SORTIE)
print("À télécharger (onglet Output) :", TRAVAIL / "resultats_module3.zip",
      f"{(TRAVAIL / 'resultats_module3.zip').stat().st_size / 1e6:.1f} Mo")
from IPython.display import Markdown
Markdown(rapport.read_text(encoding="utf-8"))
""")

nb = {"cells": cellules, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                      "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
texte = json.dumps(nb, ensure_ascii=False, indent=1).replace("@@CODE@@", code_embarque())
(RACINE / "kaggle" / "module3_experiences.ipynb").write_text(texte, encoding="utf-8")
print("écrit :", RACINE / "kaggle" / "module3_experiences.ipynb", f"({len(texte) / 1e3:.0f} ko)")
