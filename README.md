# AllYouNeed 237 – Module 3 : langage (groupe 3)

Le service texte du projet AllYouNeed 237 (cours « Réseaux de neurones et Deep Learning », M. Tinku).
Il transforme un texte en **empreinte numérique** (embedding), devine sa **catégorie**, **normalise** la
requête (unités, dimensions, fautes) et propose des **suggestions de fin de requête**.

Les textes du catalogue de buildforlong.com sont courts, bilingues (français et anglais) et pleins de
dimensions (« 60 × 60 », « sac de 50 kg », « 2,5 mm² ») : une requête en français doit retrouver un nom
écrit en anglais.

## Où on en est

| Livrable | Contenu | État |
|---|---|---|
| Contrat C3 | `contrats/C3_texte.openapi.yaml` (OpenAPI 3.1), à geler avec les groupes 4, 6 et 7 | v0.1 proposé |
| Doublure (jour 3) | `AYN_MODE=doublure` : respecte le contrat, réponses fabriquées | prête, image Docker testée |
| Normalisation des requêtes | `src/ayn_texte/normalisation.py` : unités, dimensions, fautes de frappe | prête, testée |
| Comparaison des modèles de texte | 9 encodeurs (TF-IDF mots et caractères, CLIP multilingue, paraphrase MiniLM et mpnet, LaBSE, e5 small, base, large), 5 tâches (dont des requêtes réalistes écrites comme un client et la recherche bilingue), par catégorie, suivie dans MLflow | banc d'essai passé sur Kaggle (v0.2) ; v0.3 à relancer |
| Classifieur de catégorie | régression logistique et perceptron PyTorch, F1 par catégorie, matrice de confusion | prêt |
| Suggestions de fin de requête | LSTM par caractères (PyTorch) contre préfixe et préfixe + bigramme | prêt |
| Étape du pipeline | `pipeline/etape_empreintes_textes.py` : relançable, reprise, journal, configuration | prête, testée |
| Vrai service | `AYN_MODE=reel` avec les artefacts du banc d'essai | prêt, testé sans Docker |
| Rapport | `rapport/RAPPORT_MODULE3.md`, régénéré par le banc d'essai | après le passage sur Kaggle |

## Nouveautés de la v0.3 (après le premier passage sur Kaggle)

- **Bilingue rétabli** : transformers 5 a supprimé `pipeline("translation")` ; la traduction automatique des noms
  (MarianMT `Helsinki-NLP/opus-mt-fr-en`) est maintenant chargée directement (`AutoModelForSeq2SeqLM` +
  `generate`) et contrôlée avec un lexique de termes du métier (`src/ayn_texte/traduction.py`).
- **Requêtes réalistes** (`src/ayn_texte/requetes_realistes.py`) : 86 requêtes écrites comme un client
  (synonymes, besoin, métier, anglais, fautes), chacune avec tous ses produits pertinents ; nDCG@10, précision@5.
  Elles corrigent le biais des requêtes fabriquées à partir des noms, qui avantagent le TF-IDF, et comptent
  double dans le score qui choisit le modèle du service.
- **LSTM** : les poids gardés sont ceux de la meilleure époque de validation (affichée, suivie dans MLflow,
  expliquée dans le rapport).
- **Rapport** : lecture des résultats (biais lexical, Divers et petites catégories, pourquoi le bigramme gagne).
- Normalisation : « 60 sur 60 » devient aussi « 60x60 ».

## Le banc d'essai (MLflow)

Tout se lance sur le GPU de Kaggle avec `kaggle/module3_experiences.ipynb` (le code du dépôt y est embarqué ;
`python kaggle/gen_notebook.py` le régénère après une modification). Ou en local :
`python experiences/lancer_tout.py --catalogue donnees` (long sur processeur).

Il écrit `resultats_module3.zip` : `resultats.json`, `suivi_mlflow/` (tous les essais),
`artefacts_service/` (pour le vrai service), `empreintes_texte/` (pour le groupe 4) et `rapport/`.
Voir les essais : `mlflow ui --backend-store-uri sqlite:///suivi_mlflow/mlflow.db`.

## L'étape du pipeline (pour le module 7)

```
python pipeline/etape_empreintes_textes.py --config config/config.yaml
```

Tous les réglages sont dans `config/config.yaml` (catalogue, modèle, lots, sortie). Une 2e exécution sans
changement ne recalcule rien ; une exécution coupée reprend les paquets déjà faits ; journal dans
`<sortie>/journal.log`. Sortie pour le groupe 4 : `empreintes_texte.npy` (lignes de norme 1), `ids.json`
(l'identifiant de chaque ligne), `manifeste.json` (modèle, dimension, date, empreinte des textes).
Le catalogue est lu par `src/ayn_texte/donnees.py` : celui du groupe 1 (JSON ou CSV, champs en français
et en anglais, noms de colonnes reconnus automatiquement) ou, en attendant, la base `produits.db` du groupe 3.

## Le contrat C3 en bref

| Route | Pour qui | Entrée | Sortie |
|---|---|---|---|
| `GET /sante` | tous (module 7) | | statut, modèle, dimension, doublure ou non |
| `POST /v1/analyse` | passerelle (groupe 6) | `{texte, k}` | texte normalisé, corrections, empreinte, k catégories |
| `POST /v1/empreintes` | moteur (groupe 4), passerelle | `{textes[1..64], role: requete\|document}` | une empreinte (norme 1) par texte |
| `POST /v1/categories` | passerelle | `{texte, k}` | k catégories avec leur probabilité |
| `GET /v1/categories` | tous | | la taxonomie utilisée |
| `POST /v1/normalisation` | passerelle | `{texte}` | texte normalisé et liste des changements |
| `GET /v1/suggestions?prefixe=…&k=5` | passerelle, appli (groupe 8) | début de requête | k requêtes complétées |

Toutes les empreintes sont normalisées : le produit scalaire est la similarité cosinus. Le nom du modèle
et la dimension sont renvoyés à chaque réponse ; la doublure renvoie 768 nombres (réglable).
Le contrat complet est aussi servi par le service lui-même sur `/contrat`, et la documentation
interactive sur `/docs`.

## Lancer la doublure

Sans Docker (Windows, PowerShell, dans ce dossier) :

```
python -m pip install -r requirements-doublure.txt
$env:PYTHONPATH = "src" ; $env:AYN_MODE = "doublure" ; python -m uvicorn ayn_texte.api:app --port 8003
```

Puis http://127.0.0.1:8003/docs.

Avec Docker :

```
docker build --build-arg MODE=doublure -t ayn237-texte:doublure .
docker run -p 8003:8003 ayn237-texte:doublure
```

## Lancer le vrai service

Après le banc d'essai, avec ses artefacts (`artefacts_service/`) :

```
$env:PYTHONPATH = "src" ; $env:AYN_MODE = "reel" ; $env:AYN_ARTEFACTS = "sorties\banc\artefacts_service"
python -m pip install -r requirements.txt
python -m uvicorn ayn_texte.api:app --port 8003
```

Au premier démarrage, le modèle d'empreintes retenu est téléchargé depuis Hugging Face (quelques centaines de Mo).
Avec Docker : `docker build -t ayn237-texte:0.3.0 .` puis
`docker run -p 8003:8003 -v <dossier des artefacts>:/artefacts ayn237-texte:0.3.0`.

## Variables d'environnement

| Variable | Rôle | Valeur par défaut |
|---|---|---|
| `AYN_MODE` | `doublure` ou `reel` | `reel` dans l'image, `doublure` hors image |
| `PORT` | port d'écoute | `8003` |
| `AYN_DIMENSION` | taille des empreintes de la doublure | `768` |
| `AYN_ARTEFACTS` | dossier des modèles entraînés (vrai service) | `/artefacts` |
| `HF_HOME` | cache des modèles Hugging Face | `/artefacts/hf` |
| `AYN_APPAREIL` | `cpu` ou `cuda` (vrai service) | `cpu` |
| `AYN_FAUX_ENCODEUR` | `1` pour les tests : pas de téléchargement de modèle | non |

Aucun mot de passe ni clé dans le dépôt.

## Les tests

```
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

`tests/test_contrat.py` vérifie que chaque réponse respecte le contrat (schémas du fichier OpenAPI),
que toutes les routes du contrat existent, et que les entrées invalides sont refusées (422).
Ils tournent sur la doublure, et sur le vrai service quand `AYN_ARTEFACTS` est défini
(avec `AYN_FAUX_ENCODEUR=1` pour ne rien télécharger). `tests/test_pipeline.py` vérifie qu'une 2e exécution
ne change rien et qu'une coupure reprend ; `tests/test_suggestions.py` entraîne un petit LSTM.

## Organisation du dépôt

```
contrats/          le contrat C3 (source de vérité)
src/ayn_texte/     api.py (routes), schemas.py, doublure.py, moteur.py (vrai service),
                   normalisation.py, donnees.py (chargeur), encodeurs.py, requetes.py, evaluation.py,
                   classifieur.py, suggestions.py (préfixe, LSTM), experiences.py (banc d'essai), rapport.py
tests/             contrat, normalisation, suggestions, pipeline
config/            configuration (catalogue, modèle, sortie)
pipeline/          étape « empreintes de textes »
experiences/       lancer_tout.py : le banc d'essai en une commande
kaggle/            le notebook du banc d'essai (GPU) et son générateur
rapport/           rapport des résultats (protocole, chiffres, explication des modèles, limites)
```

Pas de gros fichiers dans git (données, modèles, empreintes, suivi MLflow) : voir `.gitignore`.
Ils sont publiés comme pièces jointes d'une version GitHub (Releases) ou partagés par le module 7.
Une étiquette de version à chaque intégration : v0.1 (I1), v0.2 (I2), v0.3 (I3), v1.0 (soutenance).
