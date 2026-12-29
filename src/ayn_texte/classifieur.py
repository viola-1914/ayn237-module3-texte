"""
Classifieur de catégorie à partir du texte seul.

Deux têtes posées sur les empreintes (ou sur le TF-IDF) :
- régression logistique (scikit-learn), la force de régularisation C choisie sur la validation ;
- petit perceptron multicouche (PyTorch) : empreinte → couche cachée (ReLU, abandon) → une sortie par
  catégorie, entraîné par entropie croisée pondérée (les petites catégories pèsent plus), arrêt anticipé
  sur le F1 macro de validation.
"""

import numpy as np

from .evaluation import mesures_classification


def _dense(X):
    return X.toarray() if hasattr(X, "toarray") else X


class ClassifieurLogistique:
    type = "logistique"

    def __init__(self, C=10.0):
        from sklearn.linear_model import LogisticRegression
        self.C = C
        try:
            self.m = LogisticRegression(alpha=1.0 / C, max_iter=3000, class_weight="balanced")
        except TypeError:                                  # scikit-learn < 1.10
            self.m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")

    def entrainer(self, X, y, X_val=None, y_val=None):
        self.m.fit(X, y)
        self.classes = list(self.m.classes_)
        return self

    def probabilites(self, X):
        return self.m.predict_proba(X)


def choisir_logistique(X, y, X_val, y_val, grille=(0.3, 1, 3, 10, 30, 100)):
    """Essaie plusieurs C, garde le meilleur F1 macro sur la validation."""
    meilleur, scores = None, {}
    for C in grille:
        clf = ClassifieurLogistique(C).entrainer(X, y)
        pred = [clf.classes[i] for i in clf.probabilites(X_val).argmax(1)]
        f1 = mesures_classification(y_val, pred, clf.classes)["f1_macro"]
        scores[C] = f1
        if meilleur is None or f1 > scores[meilleur.C]:
            meilleur = clf
    return meilleur, scores


class ClassifieurMLP:
    type = "mlp"

    def __init__(self, caches=256, abandon=0.3, lr=1e-3, epoques=200, patience=15, graine=0):
        self.reglages = dict(caches=caches, abandon=abandon, lr=lr, epoques=epoques, patience=patience, graine=graine)

    def _reseau(self, d, n):
        import torch.nn as nn
        r = self.reglages
        return nn.Sequential(nn.Dropout(0.1), nn.Linear(d, r["caches"]), nn.ReLU(), nn.Dropout(r["abandon"]),
                             nn.Linear(r["caches"], n))

    def entrainer(self, X, y, X_val, y_val, suivi=None):
        import torch
        import torch.nn.functional as F
        r = self.reglages
        torch.manual_seed(r["graine"])
        X, X_val = _dense(X).astype("float32"), _dense(X_val).astype("float32")
        self.classes = sorted(set(y))
        rang = {c: i for i, c in enumerate(self.classes)}
        yt = torch.tensor([rang[c] for c in y])
        compte = np.bincount(yt.numpy(), minlength=len(self.classes))
        poids = torch.tensor((len(yt) / (len(self.classes) * np.maximum(compte, 1))) ** 0.5, dtype=torch.float32)
        self.reseau = self._reseau(X.shape[1], len(self.classes))
        opt = torch.optim.AdamW(self.reseau.parameters(), lr=r["lr"], weight_decay=1e-4)
        Xt = torch.tensor(X)
        meilleur, etat, attente, self.historique = -1, None, 0, []
        for ep in range(1, r["epoques"] + 1):
            self.reseau.train()
            for idx in torch.randperm(len(Xt)).split(64):
                perte = F.cross_entropy(self.reseau(Xt[idx]), yt[idx], weight=poids)
                opt.zero_grad()
                perte.backward()
                opt.step()
            pred = [self.classes[i] for i in self.probabilites(X_val).argmax(1)]
            f1 = mesures_classification(y_val, pred, self.classes)["f1_macro"]
            self.historique.append((ep, perte.item(), f1))
            if suivi:
                suivi(ep, perte.item(), f1)
            if f1 > meilleur + 1e-4:
                meilleur, attente = f1, 0
                etat = {k: v.clone() for k, v in self.reseau.state_dict().items()}
            else:
                attente += 1
                if attente >= r["patience"]:
                    break
        self.reseau.load_state_dict(etat)
        self.meilleure_f1_val = meilleur
        return self

    def probabilites(self, X):
        import torch
        self.reseau.eval()
        with torch.no_grad():
            return torch.softmax(self.reseau(torch.tensor(_dense(X).astype("float32"))), 1).numpy()


def evaluer(clf, X, y):
    proba = clf.probabilites(X)
    pred = [clf.classes[i] for i in proba.argmax(1)]
    m = mesures_classification(y, pred, clf.classes)
    top3 = np.argsort(-proba, 1)[:, :3]
    m["exactitude_top3"] = float(np.mean([y[i] in [clf.classes[j] for j in top3[i]] for i in range(len(y))]))
    return m
