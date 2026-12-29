"""Les mesures : recherche (rappel@k, MRR, par catégorie) et classification (exactitude, F1, confusion)."""

from collections import defaultdict

import numpy as np


def similarites(Q, D):
    s = Q @ D.T
    return s.toarray() if hasattr(s, "toarray") else np.asarray(s)


def rangs(S, bons):
    """Pour chaque requête : le rang (1 = premier) du premier document correct."""
    res = []
    for i, ensemble in enumerate(bons):
        ordre = np.argsort(-S[i], kind="stable")
        positions = np.flatnonzero(np.isin(ordre, list(ensemble)))
        res.append(int(positions[0]) + 1 if len(positions) else len(ordre) + 1)
    return np.array(res)


def mesures_rangs(r, ks=(1, 5, 10)):
    m = {f"rappel@{k}": float(np.mean(r <= k)) for k in ks}
    m["mrr@10"] = float(np.mean(np.where(r <= 10, 1.0 / r, 0.0)))
    return m


def mesures_par_categorie(r, categories, ks=(1, 5, 10)):
    groupes = defaultdict(list)
    for x, c in zip(r, categories):
        groupes[c].append(x)
    return {c: {**mesures_rangs(np.array(v), ks), "n": len(v)} for c, v in sorted(groupes.items())}


def macro(par_categorie, cle):
    """Moyenne des catégories (chaque catégorie compte autant, petite ou grosse)."""
    return float(np.mean([m[cle] for m in par_categorie.values()]))


def mesures_classification(vrais, predits, classes):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
    p, r, f, n = precision_recall_fscore_support(vrais, predits, labels=classes, average=None, zero_division=0)
    presentes = [c for c in classes if c in set(vrais)]       # le F1 macro porte sur les catégories du test
    return {
        "exactitude": float(accuracy_score(vrais, predits)),
        "f1_macro": float(f1_score(vrais, predits, labels=presentes, average="macro", zero_division=0)),
        "f1_pondere": float(f1_score(vrais, predits, labels=presentes, average="weighted", zero_division=0)),
        "par_categorie": {c: {"precision": float(p[i]), "rappel": float(r[i]), "f1": float(f[i]), "n": int(n[i])}
                          for i, c in enumerate(classes)},
        "confusion": confusion_matrix(vrais, predits, labels=classes).tolist(),
    }


def mesures_ensembles(S, pertinents, k_max=10):
    """
    Requêtes à plusieurs bonnes réponses (jeu réaliste) : précision@5 et @10, succès@5, nDCG@10, MRR@10.
    pertinents : pour chaque requête, l'ensemble des indices des produits qui y répondent.
    """
    res = []
    for i, bons in enumerate(pertinents):
        ordre = np.argsort(-S[i], kind="stable")[:k_max]
        rel = np.array([j in bons for j in ordre], dtype=float)
        gains = rel / np.log2(np.arange(2, k_max + 2))
        ideal = np.ones(min(len(bons), k_max)) / np.log2(np.arange(2, min(len(bons), k_max) + 2))
        premier = np.flatnonzero(rel)
        res.append({"precision@5": rel[:5].mean(), "precision@10": rel.mean(), "succes@5": float(rel[:5].any()),
                    "ndcg@10": gains.sum() / ideal.sum(), "mrr@10": 1.0 / (premier[0] + 1) if len(premier) else 0.0})
    return res


def moyenne_mesures(liste):
    if not liste:
        return {}
    return {k: float(np.mean([m[k] for m in liste])) for k in liste[0]}
