"""
Suggestions de fin de requête.

La tâche : l'utilisateur a tapé « robinet de lav » ; on propose de finir le mot en cours (« lavabo »),
ou, après une espace, le mot suivant. Quatre méthodes, comparées sur des produits jamais vus :

1. préfixe       : les mots du vocabulaire qui commencent par ce qui est tapé, du plus fréquent au moins fréquent ;
2. préfixe + bigramme : on préfère les mots qui suivent souvent le mot précédent (« robinet » → « lavabo ») ;
3. LSTM          : un réseau récurrent qui lit la requête caractère par caractère et écrit la suite
                   (recherche en faisceau) ; il peut inventer un mot qu'il n'a jamais vu ;
4. LSTM + vocabulaire : les candidats du préfixe, reclassés par la probabilité que leur donne le LSTM.
"""

import math
import re
from collections import Counter, defaultdict

import numpy as np

from .normalisation import normaliser

PAD, DEBUT, FIN, INCONNU = 0, 1, 2, 3


def preparer(texte):
    return normaliser(texte).texte


def decouper_contexte(prefixe):
    """« robinet de lav » → (« robinet de », « lav ») ; « robinet » + espace → (« robinet », « »)."""
    p = preparer(prefixe) + (" " if prefixe.endswith(" ") else "")
    if p.endswith(" "):
        return p.strip(), ""
    avant, _, mot = p.rpartition(" ")
    return avant, mot


# ----------------------------------------------------------------------------- méthodes par préfixe

class Prefixe:
    def __init__(self, requetes, bigramme=False, poids_bigramme=5.0):
        self.frequence, self.suivants = Counter(), defaultdict(Counter)
        for q in requetes:
            mots = preparer(q).split()
            self.frequence.update(mots)
            for a, b in zip(["<debut>"] + mots, mots):
                self.suivants[a][b] += 1
        self.bigramme, self.poids = bigramme, poids_bigramme
        self.vocabulaire = sorted(self.frequence)

    def candidats(self, avant, mot, n=50):
        if not mot and not self.bigramme:
            return []
        precedent = avant.split()[-1] if avant else "<debut>"
        if mot:
            liste = [w for w in self.vocabulaire if w.startswith(mot) and w != mot]
        else:
            liste = list(self.suivants[precedent])
        def score(w):
            s = math.log1p(self.frequence[w])
            if self.bigramme:
                s += self.poids * math.log1p(self.suivants[precedent][w])
            return s
        liste.sort(key=lambda w: -score(w))
        return [(w, score(w)) for w in liste[:n]]

    def suggerer(self, prefixe, k=5):
        avant, mot = decouper_contexte(prefixe)
        res = self.candidats(avant, mot, k)
        total = sum(math.exp(s) for _, s in res) or 1
        return [(w, math.exp(s) / total) for w, s in res]


# ----------------------------------------------------------------------------- LSTM par caractères

class Alphabet:
    def __init__(self, textes=None, caracteres=None):
        if caracteres is None:
            compte = Counter(c for t in textes for c in t)
            caracteres = sorted(c for c, n in compte.items() if n >= 2)
        self.caracteres = caracteres
        self.rang = {c: i + 4 for i, c in enumerate(caracteres)}

    def __len__(self):
        return len(self.caracteres) + 4

    def coder(self, texte):
        return [self.rang.get(c, INCONNU) for c in texte]

    def lettre(self, i):
        return self.caracteres[i - 4] if i >= 4 else ""


def classe_lstm():
    import torch.nn as nn

    class LSTMCaracteres(nn.Module):
        """Caractère → embedding → 2 couches LSTM → probabilité du caractère suivant."""

        def __init__(self, n_caracteres, dim=48, caches=256, couches=2, abandon=0.2):
            super().__init__()
            self.embedding = nn.Embedding(n_caracteres, dim, padding_idx=PAD)
            self.lstm = nn.LSTM(dim, caches, num_layers=couches, batch_first=True, dropout=abandon)
            self.abandon = nn.Dropout(abandon)
            self.sortie = nn.Linear(caches, n_caracteres)

        def forward(self, x, etat=None):
            h, etat = self.lstm(self.embedding(x), etat)
            return self.sortie(self.abandon(h)), etat

    return LSTMCaracteres


class SuggesteurLSTM:
    def __init__(self, alphabet, reglages=None, appareil="cpu"):
        import torch
        self.torch, self.alphabet, self.appareil = torch, alphabet, appareil
        self.reglages = reglages or {"dim": 48, "caches": 256, "couches": 2, "abandon": 0.2}
        self.modele = classe_lstm()(len(alphabet), **self.reglages).to(appareil)

    # --- entraînement : prédire chaque caractère à partir des précédents (entropie croisée)
    def _lots(self, textes, taille, melanger, rng):
        ordre = rng.permutation(len(textes)) if melanger else np.arange(len(textes))
        for i in range(0, len(ordre), taille):
            groupe = [[DEBUT] + self.alphabet.coder(textes[j][:80]) + [FIN] for j in ordre[i:i + taille]]
            L = max(len(g) for g in groupe)
            x = np.full((len(groupe), L - 1), PAD)
            y = np.full((len(groupe), L - 1), PAD)
            for r, g in enumerate(groupe):
                x[r, :len(g) - 1], y[r, :len(g) - 1] = g[:-1], g[1:]
            yield self.torch.tensor(x, device=self.appareil), self.torch.tensor(y, device=self.appareil)

    def bits_par_caractere(self, textes):
        import torch.nn.functional as F
        self.modele.eval()
        total, n = 0.0, 0
        with self.torch.no_grad():
            for x, y in self._lots(textes, 256, False, None):
                sortie, _ = self.modele(x)
                total += float(F.cross_entropy(sortie.reshape(-1, sortie.shape[-1]), y.reshape(-1),
                                               ignore_index=PAD, reduction="sum"))
                n += int((y != PAD).sum())
        return total / max(n, 1) / math.log(2)

    def entrainer(self, textes, textes_val, epoques=30, lr=3e-3, lot=128, patience=4, graine=0, suivi=None):
        import torch.nn.functional as F
        self.torch.manual_seed(graine)
        rng = np.random.default_rng(graine)
        opt = self.torch.optim.Adam(self.modele.parameters(), lr=lr)
        planif = self.torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=1)
        meilleur, etat, attente, self.historique, self.meilleure_epoque = float("inf"), None, 0, [], 0
        for ep in range(1, epoques + 1):
            self.modele.train()
            total, n = 0.0, 0
            for x, y in self._lots(textes, lot, True, rng):
                sortie, _ = self.modele(x)
                perte = F.cross_entropy(sortie.reshape(-1, sortie.shape[-1]), y.reshape(-1), ignore_index=PAD)
                opt.zero_grad()
                perte.backward()
                self.torch.nn.utils.clip_grad_norm_(self.modele.parameters(), 1.0)
                opt.step()
                k = int((y != PAD).sum())
                total, n = total + perte.item() * k, n + k
            bpc_val = self.bits_par_caractere(textes_val)
            planif.step(bpc_val)
            self.historique.append((ep, total / n / math.log(2), bpc_val))
            if suivi:
                suivi(ep, total / n / math.log(2), bpc_val)
            if bpc_val < meilleur - 1e-3:
                meilleur, attente, self.meilleure_epoque = bpc_val, 0, ep
                etat = {k: v.detach().clone() for k, v in self.modele.state_dict().items()}
            else:
                attente += 1
                if attente >= patience:
                    break
        # On remet les poids de la meilleure époque de validation (pas ceux de la dernière : après ce point,
        # le réseau commence à apprendre par cœur les textes d'entraînement et prédit moins bien les nouveaux).
        self.modele.load_state_dict(etat)
        self.meilleur_bpc_val = meilleur
        if suivi:
            print(f"  meilleur point de validation : l'époque {self.meilleure_epoque} "
                  f"({meilleur:.3f} bits/caractère), poids de cette époque gardés", flush=True)
        return self

    # --- utilisation
    def _etat_apres(self, texte):
        x = self.torch.tensor([[DEBUT] + self.alphabet.coder(texte)], device=self.appareil)
        sortie, etat = self.modele(x)
        return self.torch.log_softmax(sortie[0, -1], -1), etat

    def _pas(self, i, etat):
        sortie, etat = self.modele(self.torch.tensor([[i]], device=self.appareil), etat)
        return self.torch.log_softmax(sortie[0, -1], -1), etat

    def generer(self, prefixe, k=5, faisceau=10, longueur_max=20):
        """Recherche en faisceau : les k fins de mot les plus probables."""
        self.modele.eval()
        avant, mot = decouper_contexte(prefixe)
        contexte = (avant + " " if avant else "") + mot
        with self.torch.no_grad():
            logp, etat = self._etat_apres(contexte)
            faisceaux, finis = [("", 0.0, logp, etat)], []
            for _ in range(longueur_max):
                nouveaux = []
                for suite, score, lp, et in faisceaux:
                    valeurs, indices = lp.topk(faisceau)
                    for v, i in zip(valeurs.tolist(), indices.tolist()):
                        lettre = self.alphabet.lettre(i)
                        if i == FIN or lettre == " ":
                            if mot + suite:
                                finis.append((mot + suite, score + v))
                        elif i >= 4:
                            nouveaux.append((suite + lettre, score + v, i, et))
                nouveaux.sort(key=lambda t: -t[1])
                faisceaux = []
                for suite, score, i, et in nouveaux[:faisceau]:
                    lp, et2 = self._pas(i, et)
                    faisceaux.append((suite, score, lp, et2))
                if not faisceaux:
                    break
        vus, res = set(), []
        for w, s in sorted(finis, key=lambda t: -t[1]):
            if w not in vus and w != mot:
                vus.add(w)
                res.append((w, s))
        return res[:k]

    def score_mot(self, contexte, mot_complet):
        """Log-probabilité que le LSTM donne à « mot_complet » (suivi d'une espace) après le contexte."""
        logp, etat = self._etat_apres(contexte)
        total = 0.0
        for i in self.alphabet.coder(mot_complet) + [self.alphabet.rang.get(" ", FIN)]:
            total += float(logp[i])
            logp, etat = self._pas(i, etat)
        return total

    def reclasser(self, prefixe, candidats, k=5):
        """Méthode 4 : les candidats du vocabulaire, classés par le LSTM."""
        self.modele.eval()
        avant, mot = decouper_contexte(prefixe)
        contexte = (avant + " " if avant else "")
        with self.torch.no_grad():
            notes = [(w, self.score_mot(contexte, w)) for w, _ in candidats]
        notes.sort(key=lambda t: -t[1])
        return notes[:k]

    def sauver(self, chemin, extra=None):
        self.torch.save({"caracteres": self.alphabet.caracteres, "reglages": self.reglages,
                         "poids": {k: v.cpu() for k, v in self.modele.state_dict().items()}, **(extra or {})}, chemin)

    @classmethod
    def charger(cls, chemin, appareil="cpu"):
        import torch
        paquet = torch.load(chemin, map_location=appareil, weights_only=False)
        s = cls(Alphabet(caracteres=paquet["caracteres"]), paquet["reglages"], appareil)
        s.modele.load_state_dict(paquet["poids"])
        s.modele.eval()
        return s


def en_probabilites(liste):
    """Des scores (log-probabilités) aux nombres entre 0 et 1 qui somment à 1."""
    if not liste:
        return []
    m = max(s for _, s in liste)
    e = [(w, math.exp(s - m)) for w, s in liste]
    t = sum(v for _, v in e)
    return [(w, v / t) for w, v in e]


# ----------------------------------------------------------------------------- évaluation

def cas_de_test(requetes, max_par_mot=3):
    """Pour chaque mot (3 lettres ou plus) de chaque requête : on tape 1, 2, 3 lettres, il faut retrouver le mot."""
    cas = []
    for q in requetes:
        mots = preparer(q).split()
        for j, w in enumerate(mots):
            if len(w) < 3 or not re.search(r"[a-z]", w):
                continue
            for n in range(1, min(max_par_mot, len(w) - 1) + 1):
                cas.append((" ".join(mots[:j] + [w[:n]]), w, n))
    return cas


def evaluer_methode(proposer, cas, k=5):
    """proposer(prefixe, k) → liste de mots. Exactitude@1, @k et MRR@k, et par nombre de lettres tapées."""
    rangs, par_n = [], defaultdict(list)
    for prefixe, cible, n in cas:
        proposes = proposer(prefixe, k)
        r = proposes.index(cible) + 1 if cible in proposes else k + 1
        rangs.append(r)
        par_n[n].append(r)
    r = np.array(rangs)
    res = {"exactitude@1": float(np.mean(r == 1)), f"exactitude@{k}": float(np.mean(r <= k)),
           f"mrr@{k}": float(np.mean(np.where(r <= k, 1 / r, 0))), "n": len(r)}
    for n, v in sorted(par_n.items()):
        res[f"exactitude@{k}_apres_{n}_lettres"] = float(np.mean(np.array(v) <= k))
    return res
