"""
Le banc d'essai complet du module 3, en une commande (le notebook Kaggle fait la même chose, cellule par cellule).

    python experiences/lancer_tout.py --catalogue donnees --sortie sorties/banc
    python experiences/lancer_tout.py --modeles tfidf-mots,tfidf-caracteres,paraphrase-minilm   (plus léger)

Résultats : <sortie>/resultats.json, <sortie>/artefacts_service/ (pour le vrai service),
rapport/RAPPORT_MODULE3.md, et les essais dans MLflow (<sortie>/suivi_mlflow/mlflow.db).
"""

import argparse
import os
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from ayn_texte import experiences as X  # noqa: E402
from ayn_texte.rapport import ecrire_rapport  # noqa: E402

TOUS = "tfidf-mots,tfidf-caracteres,clip-multilingue,paraphrase-minilm,paraphrase-mpnet,labse,e5-small,e5-base,e5-large"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--catalogue", default=str(RACINE / "donnees"))
    a.add_argument("--sortie", default=str(RACINE / "sorties" / "banc"))
    a.add_argument("--modeles", default=TOUS)
    a.add_argument("--appareil", default=None, help="cuda, cpu ou vide (automatique)")
    a.add_argument("--epoques-lstm", type=int, default=30)
    a.add_argument("--sans-traduction", action="store_true")
    a.add_argument("--sans-mlflow", action="store_true")
    args = a.parse_args()
    sortie = Path(args.sortie)
    sortie.mkdir(parents=True, exist_ok=True)

    suivi = not args.sans_mlflow
    if suivi:
        os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
        import mlflow
        (sortie / "suivi_mlflow").mkdir(exist_ok=True)
        mlflow.set_tracking_uri("sqlite:///" + (sortie / "suivi_mlflow" / "mlflow.db").resolve().as_posix())
        mlflow.set_experiment("ayn237-module3-texte")

    ctx = X.preparer_donnees(args.catalogue)
    print(ctx.resultats["donnees"])
    if not args.sans_traduction:
        X.traduire_si_besoin(ctx, appareil=args.appareil)
    X.comparer_modeles(ctx, args.modeles.split(","), appareil=args.appareil, suivi=suivi)
    choix = X.choisir_modele(ctx)
    X.fusion_lexicale(ctx, choix)
    X.entrainer_classifieur(ctx, suivi=suivi)
    appareil = args.appareil or ("cuda" if _cuda() else "cpu")
    X.entrainer_suggestions(ctx, appareil=appareil, epoques=args.epoques_lstm, suivi=suivi)
    X.exporter_service(ctx, sortie / "artefacts_service")
    ctx.resultats["anglais"] = ctx.anglais
    X.ecrire_resultats(ctx, sortie / "resultats.json")
    print("Rapport :", ecrire_rapport(ctx.resultats, RACINE / "rapport"))


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


if __name__ == "__main__":
    main()
