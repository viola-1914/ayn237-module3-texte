"""
Le banc d'essai du module 3, étape par étape, chaque essai suivi dans MLflow.
Utilisé par le notebook Kaggle (kaggle/module3_experiences.ipynb) et par experiences/lancer_tout.py.

    ctx = preparer_donnees(chemin_catalogue)
    traduire_si_besoin(ctx)                  # anglais automatique si le catalogue n'en a pas (en attendant C1)
    comparer_modeles(ctx, ["tfidf-mots", "e5-base", ...])
    choisir_modele(ctx)
    entrainer_classifieur(ctx)
    entrainer_suggestions(ctx)
    exporter_service(ctx, dossier)
"""

import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np

from . import evaluation as ev
from . import __version__
from .classifieur import ClassifieurMLP, choisir_logistique, evaluer
from .donnees import (charger_catalogue, cle_jumeau, decouper, fusionner_petites_categories, texte_document)
from .encodeurs import MODELES, EncodeurHachage, brut, creer_encodeur, latence_ms, preparer
from .normalisation import Correcteur, normaliser
from .requetes import fabriquer_requetes, requete
from .requetes_realistes import GENRES, juger, recouvrement


def _mlflow():
    try:
        import mlflow
        return mlflow
    except ImportError:
        return None


class Contexte(dict):
    """Un sac de résultats partagé entre les étapes (et écrit dans resultats.json à la fin)."""
    __getattr__ = dict.get

    def __setattr__(self, k, v):
        self[k] = v


# ----------------------------------------------------------------------------- 0. données

def preparer_donnees(chemin, source="auto", graine=0):
    produits, fichier = charger_catalogue(chemin, source)
    fusionnees = fusionner_petites_categories(produits)
    deplaces = decouper(produits, graine)
    ctx = Contexte(produits=produits, fichier=fichier, graine=graine, resultats={})
    ctx.categories = [p["categorie"] for p in produits]
    ctx.split = np.array([p["split"] for p in produits])
    ctx.documents = [texte_document(p) for p in produits]
    # Jumeaux : produits au nom identique ; trouver l'un pour l'autre compte comme juste
    groupes = {}
    for i, p in enumerate(produits):
        groupes.setdefault(cle_jumeau(p), set()).add(i)
    ctx.jumeaux = [groupes[cle_jumeau(p)] for p in produits]
    ctx.correcteur = Correcteur([p["nom_fr"] for p in produits] + [p["desc_fr"] or "" for p in produits])
    ctx.resultats["donnees"] = {
        "fichier": fichier, "produits": len(produits), "avec_anglais": sum(1 for p in produits if p["nom_en"]),
        "categories": dict(Counter(ctx.categories).most_common()), "fusionnees_dans_divers": fusionnees,
        "decoupage": dict(Counter(ctx.split.tolist())), "jumeaux_deplaces": deplaces,
        "produits_avec_jumeau": int(sum(len(j) > 1 for j in ctx.jumeaux)),
        "longueur_nom_moyenne": float(np.mean([len(p["nom_fr"]) for p in produits])),
    }
    # Requêtes de test fabriquées (propres, puis avec fautes et autres écritures des unités)
    ctx.requetes_propres = fabriquer_requetes(produits, graine + 1, bruit=False)
    ctx.requetes_bruitees = fabriquer_requetes(produits, graine + 2, bruit=True)
    # Requêtes réalistes écrites à la main (synonymes, besoin, métier, anglais, fautes de client)
    ctx.realistes, ecartees = juger(produits)
    rec_fab = [recouvrement(q, ctx.jumeaux[i], produits) for q, i in ctx.requetes_propres]
    par_genre = {}
    for r in ctx.realistes:
        r["recouvrement"] = recouvrement(r["texte"], r["pertinents"], produits)
        par_genre.setdefault(r["genre"], []).append(r)
    ctx.resultats["requetes_realistes"] = {
        "gardees": len(ctx.realistes), "ecartees_sans_produit": ecartees,
        "par_genre": {g: {"requetes": len(v), "produits_pertinents_moyen": float(np.mean([len(r["pertinents"]) for r in v])),
                          "recouvrement_lexical": float(np.mean([r["recouvrement"] for r in v]))}
                      for g, v in par_genre.items()},
        "recouvrement_lexical_requetes_fabriquees": float(np.mean(rec_fab)),
        "recouvrement_lexical_requetes_realistes": float(np.mean([r["recouvrement"] for r in ctx.realistes])) if ctx.realistes else None,
    }
    return ctx


def traduire_si_besoin(ctx, modele=None, appareil=None, traducteur=None):
    """
    La tâche bilingue a besoin des noms en anglais. Le catalogue du groupe 1 les aura ; en attendant,
    on les obtient par traduction automatique (MarianMT chargé directement, compatible transformers 5),
    marquée comme telle dans tous les résultats, et contrôlée avec un lexique de termes du métier.
    """
    from .traduction import MODELE_PAR_DEFAUT, charger_traducteur, controler, traduire_noms
    modele = modele or MODELE_PAR_DEFAUT
    produits = ctx.produits
    if all(p["nom_en"] for p in produits):
        ctx.anglais = "catalogue"
        for p in produits:
            p["nom_en_eval"] = p["nom_en"]
        return
    if traducteur is None:
        traducteur = charger_traducteur(modele, appareil)
    manquants = [i for i, p in enumerate(produits) if not p["nom_en"]]
    noms = [produits[i]["nom_fr"] for i in manquants]
    anglais, infos = traduire_noms(noms, traducteur)
    for p in produits:
        p["nom_en_eval"] = p["nom_en"]
    for i, en in zip(manquants, anglais):
        produits[i]["nom_en_eval"] = en
    controle = controler(noms, anglais)
    ctx.anglais = f"traduction automatique ({modele})"
    ctx.resultats["traduction"] = {"modele": modele, **infos, "traduits": len(manquants), "controle": controle,
                                   "exemples": [(produits[i]["nom_fr"], produits[i]["nom_en_eval"]) for i in manquants[:20]]}
    if controle["traductions_vides"] > len(manquants) * 0.05:
        raise RuntimeError(f"Traduction suspecte : {controle['traductions_vides']} traductions vides")
    return ctx.resultats["traduction"]


# ----------------------------------------------------------------------------- 1. comparaison des modèles

def _recherche(enc, ctx, requetes, documents_vec, pretraitement=None):
    textes = [q for q, _ in requetes]
    if pretraitement is not None:
        textes = [pretraitement(q) for q in textes]
    Q = enc.encoder(textes, "requete")
    S = ev.similarites(Q, documents_vec)
    cibles = [i for _, i in requetes]
    r_strict = ev.rangs(S, [{i} for i in cibles])
    r_jumeaux = ev.rangs(S, [ctx.jumeaux[i] for i in cibles])
    cats = [ctx.categories[i] for i in cibles]
    par_cat = ev.mesures_par_categorie(r_jumeaux, cats)
    return {**{f"{k}": v for k, v in ev.mesures_rangs(r_jumeaux).items()},
            **{f"strict_{k}": v for k, v in ev.mesures_rangs(r_strict).items()},
            "macro_rappel@5": ev.macro(par_cat, "rappel@5"), "par_categorie": par_cat}, Q


def _bilingue(enc, ctx):
    fr = [p["nom_fr"] for p in ctx.produits]
    en = [p["nom_en_eval"] for p in ctx.produits]
    res = {}
    for nom, source, cible in (("fr_vers_en", fr, en), ("en_vers_fr", en, fr)):
        if hasattr(enc, "vec"):
            enc.ajuster(cible)                              # TF-IDF : vocabulaire de la langue cherchée
        S = ev.similarites(enc.encoder(source, "requete"), enc.encoder(cible, "document"))
        r = ev.rangs(S, ctx.jumeaux)
        par_cat = ev.mesures_par_categorie(r, ctx.categories)
        res[nom] = {**ev.mesures_rangs(r), "macro_rappel@5": ev.macro(par_cat, "rappel@5"), "par_categorie": par_cat}
    return res


def _realiste(enc, ctx, D, corriger=True):
    """Le jeu réaliste : plusieurs bonnes réponses par requête ; mesures moyennes, par genre et par requête."""
    textes = [r["texte"] for r in ctx.realistes]
    if corriger:                                        # comme le service : unités + correction des fautes
        textes = [normaliser(t, ctx.correcteur).texte for t in textes]
    Q = enc.encoder(textes, "requete")
    par_requete = ev.mesures_ensembles(ev.similarites(Q, D), [r["pertinents"] for r in ctx.realistes])
    for m, r in zip(par_requete, ctx.realistes):
        m.update({"texte": r["texte"], "genre": r["genre"]})
    cles = ("precision@5", "precision@10", "succes@5", "ndcg@10", "mrr@10")
    garder = lambda liste: ev.moyenne_mesures([{k: m[k] for k in cles} for m in liste])
    par_genre = {g: garder([m for m in par_requete if m["genre"] == g]) for g in GENRES
                 if any(m["genre"] == g for m in par_requete)}
    faible = [m for m, r in zip(par_requete, ctx.realistes) if r["recouvrement"] < 0.5]
    fort = [m for m, r in zip(par_requete, ctx.realistes) if r["recouvrement"] >= 0.5]
    return {**garder(par_requete), "par_genre": par_genre,
            "recouvrement_faible": {**garder(faible), "n": len(faible)},
            "recouvrement_fort": {**garder(fort), "n": len(fort)},
            "par_requete": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()} for m in par_requete]}, Q


def _classification(enc, ctx, docs_vec):
    tr, va, te = (ctx.split == s for s in ("train", "val", "test"))
    y = np.array(ctx.categories)
    sel = lambda m: docs_vec[np.flatnonzero(m)]
    clf, grille = choisir_logistique(sel(tr), list(y[tr]), sel(va), list(y[va]))
    m = evaluer(clf, sel(te), list(y[te]))
    m["C_choisi"], m["f1_val_par_C"] = clf.C, grille
    return m, clf


def comparer_modeles(ctx, cles, appareil=None, mesurer_latence=True, encodeurs=None, suivi=True):
    """Pour chaque modèle : recherche FR (propre, bruitée, bruitée normalisée), bilingue, catégorie, latence."""
    mlflow = _mlflow() if suivi else None
    docs = ctx.documents
    ctx.resultats.setdefault("comparaison", {})
    ctx.vecteurs = ctx.vecteurs or {}
    ctx.vecteurs_requetes = ctx.vecteurs_requetes or {}
    for cle in cles:
        print(f"\n=== {cle} ===", flush=True)
        debut = time.time()
        try:
            enc = encodeurs[cle] if encodeurs and cle in encodeurs else creer_encodeur(cle, appareil)
        except Exception as e:                              # modèle introuvable, mémoire…
            print(f"  impossible de charger {cle} : {e}")
            ctx.resultats["comparaison"][cle] = {"erreur": str(e)}
            continue
        res = {"modele": MODELES.get(cle, {}).get("nom", cle), "type": MODELES.get(cle, {}).get("type", "test")}
        # a) sans normalisation, sur les requêtes bruitées
        enc.pretraitement = brut
        enc.ajuster(docs)
        D_brut = enc.encoder(docs, "document")
        res["bruitee_sans_normalisation"], _ = _recherche(enc, ctx, ctx.requetes_bruitees, D_brut)
        # b) avec la normalisation (unités, dimensions) des deux côtés
        enc.pretraitement = preparer
        enc.ajuster(docs)
        t0 = time.time()
        D = enc.encoder(docs, "document")
        res["secondes_encodage_catalogue"] = round(time.time() - t0, 2)
        res["dimension"] = int(D.shape[1])
        res["propre"], Q_propres = _recherche(enc, ctx, ctx.requetes_propres, D)
        res["bruitee_normalisee"], _ = _recherche(enc, ctx, ctx.requetes_bruitees, D)
        # c) + correction des fautes avec le vocabulaire du catalogue
        res["bruitee_normalisee_corrigee"], _ = _recherche(
            enc, ctx, ctx.requetes_bruitees, D, pretraitement=lambda q: normaliser(q, ctx.correcteur).texte)
        # d) bilingue
        if any(p.get("nom_en_eval") for p in ctx.produits):
            res["bilingue"] = _bilingue(enc, ctx)
            enc.ajuster(docs)
        # d bis) requêtes réalistes (sans puis avec la correction des fautes, comme le service)
        if ctx.realistes:
            res["realiste_sans_correction"], _ = _realiste(enc, ctx, D, corriger=False)
            res["realiste"], Q_real = _realiste(enc, ctx, D, corriger=True)
            ctx.vecteurs_realistes = ctx.vecteurs_realistes or {}
            ctx.vecteurs_realistes[cle] = Q_real
        # e) catégorie à partir du texte (régression logistique sur les empreintes)
        res["categorie"], _ = _classification(enc, ctx, D)
        # f) latence pour une requête, sur processeur (comme dans le service)
        if mesurer_latence:
            try:
                if hasattr(enc, "modele"):
                    enc.modele.to("cpu")
                res["latence_cpu_ms"] = round(latence_ms(enc, [q for q, _ in ctx.requetes_propres[:60]], 30), 1)
            except Exception as e:
                res["latence_cpu_ms"] = None
                print("  latence non mesurée :", e)
        res["secondes_total"] = round(time.time() - debut, 1)
        ctx.resultats["comparaison"][cle] = res
        ctx.vecteurs[cle] = D
        ctx.vecteurs_requetes[cle] = Q_propres
        print(f"  propre rappel@5 {res['propre']['rappel@5']:.3f} · bruitée+norm+corr "
              f"{res['bruitee_normalisee_corrigee']['rappel@5']:.3f} · "
              + (f"FR→EN rappel@1 {res['bilingue']['fr_vers_en']['rappel@1']:.3f} · " if "bilingue" in res else "")
              + (f"réalistes nDCG@10 {res['realiste']['ndcg@10']:.3f} · " if "realiste" in res else "")
              + f"catégorie F1 macro {res['categorie']['f1_macro']:.3f} · latence {res.get('latence_cpu_ms')} ms")
        if mlflow:
            with mlflow.start_run(run_name=f"comparaison {cle}"):
                mlflow.set_tags({"etape": "comparaison", "anglais": ctx.anglais or "aucun"})
                mlflow.log_params({"modele": res["modele"], "type": res["type"], "dimension": res["dimension"],
                                   "requetes": len(ctx.requetes_propres), "produits": len(ctx.produits)})
                mlflow.log_metrics(_metriques_plates(res))
                mlflow.log_dict(res, "resultats.json")
        if hasattr(enc, "modele"):
            del enc
            _vider_gpu()
    return ctx.resultats["comparaison"]


def _metriques_plates(res):
    m = {}
    for bloc in ("propre", "bruitee_sans_normalisation", "bruitee_normalisee", "bruitee_normalisee_corrigee"):
        if bloc in res:
            for k in ("rappel@1", "rappel@5", "rappel@10", "mrr@10", "macro_rappel@5", "strict_rappel@1"):
                m[f"{bloc}_{k.replace('@', '_')}"] = res[bloc][k]
    for sens, v in res.get("bilingue", {}).items():
        for k in ("rappel@1", "rappel@5", "mrr@10", "macro_rappel@5"):
            m[f"{sens}_{k.replace('@', '_')}"] = v[k]
    for bloc in ("realiste", "realiste_sans_correction"):
        if bloc in res:
            for k in ("precision@5", "precision@10", "succes@5", "ndcg@10", "mrr@10"):
                m[f"{bloc}_{k.replace('@', '_')}"] = res[bloc][k]
    for g, v in res.get("realiste", {}).get("par_genre", {}).items():
        m[f"realiste_{g}_ndcg_10"] = v["ndcg@10"]
    for k in ("exactitude", "f1_macro", "exactitude_top3"):
        m[f"categorie_{k}"] = res["categorie"][k]
    for k in ("latence_cpu_ms", "secondes_encodage_catalogue"):
        if res.get(k) is not None:
            m[k] = res[k]
    return m


def _dense(X):
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X)


def _vider_gpu():
    try:
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    except Exception:
        pass


def score_global(r):
    """
    Le score qui départage les modèles : moyenne de 5 tâches, chacune entre 0 et 1. Le jeu réaliste y compte
    autant que les requêtes fabriquées propres et bruitées réunies (poids 2), pour corriger leur biais lexical.
    """
    parts = [(r["propre"]["mrr@10"], 1), (r["bruitee_normalisee_corrigee"]["mrr@10"], 1), (r["categorie"]["f1_macro"], 1)]
    if "bilingue" in r:
        parts.append(((r["bilingue"]["fr_vers_en"]["rappel@1"] + r["bilingue"]["en_vers_fr"]["rappel@1"]) / 2, 1))
    if "realiste" in r:
        parts.append((r["realiste"]["ndcg@10"], 2))
    return float(sum(v * w for v, w in parts) / sum(w for _, w in parts))


def choisir_modele(ctx, latence_max_ms=150.0):
    """
    Le service doit renvoyer une empreinte dense (pour l'index du groupe 4) et répondre vite sur processeur :
    on garde le meilleur score global parmi les modèles de phrases sous la latence maximale.
    """
    comp = {k: v for k, v in ctx.resultats["comparaison"].items() if "erreur" not in v}
    tableau = {k: {"score_global": score_global(v), "latence_cpu_ms": v.get("latence_cpu_ms"), "type": v["type"],
                   "realiste_ndcg@10": v.get("realiste", {}).get("ndcg@10"), "fabriquees_mrr@10": v["propre"]["mrr@10"]}
               for k, v in comp.items()}
    eligibles = [k for k, v in tableau.items() if v["type"] != "tfidf"
                 and (v["latence_cpu_ms"] is None or v["latence_cpu_ms"] <= latence_max_ms)]
    if not eligibles:
        eligibles = [k for k in tableau if tableau[k]["type"] != "tfidf"] or list(tableau)
    choix = max(eligibles, key=lambda k: tableau[k]["score_global"])
    ctx.modele_choisi = choix
    ctx.resultats["choix"] = {"modele": choix, "regle": f"meilleur score global (5 tâches, requêtes réalistes comptées double), "
                                                       f"modèle dense, latence CPU ≤ {latence_max_ms} ms",
                              "tableau": tableau}
    print(f"Modèle retenu : {choix} (score global {tableau[choix]['score_global']:.3f})")
    return choix


def fusion_lexicale(ctx, cle_dense, cle_lexicale="tfidf-caracteres", k_rrf=60):
    """Bonus : la fusion par rangs (RRF) du modèle retenu et du TF-IDF sur la recherche FR."""
    res = {}
    encs = {c: creer_encodeur(c) if c.startswith("tfidf") else None for c in (cle_lexicale,)}
    lex = encs[cle_lexicale].ajuster(ctx.documents)
    D_lex = lex.encoder(ctx.documents, "document")
    dense = creer_encodeur(cle_dense) if cle_dense in MODELES and MODELES[cle_dense]["type"] == "st" else None
    if dense is None:
        return None
    D_dense = ctx.vecteurs[cle_dense]
    for nom, requetes, pre in (("propre", ctx.requetes_propres, None),
                               ("bruitee_normalisee_corrigee", ctx.requetes_bruitees,
                                lambda q: normaliser(q, ctx.correcteur).texte)):
        textes = [pre(q) if pre else q for q, _ in requetes]
        S1 = ev.similarites(lex.encoder(textes), D_lex)
        S2 = ev.similarites(dense.encoder(textes, "requete"), D_dense)
        fusion = np.zeros_like(S1)
        for S in (S1, S2):
            ordre = np.argsort(-S, 1)
            rang = np.empty_like(ordre)
            np.put_along_axis(rang, ordre, np.arange(S.shape[1])[None, :].repeat(S.shape[0], 0), 1)
            fusion += 1.0 / (k_rrf + rang + 1)
        r = ev.rangs(fusion, [ctx.jumeaux[i] for _, i in requetes])
        res[nom] = ev.mesures_rangs(r)
    if ctx.realistes:
        textes = [normaliser(r["texte"], ctx.correcteur).texte for r in ctx.realistes]
        bons = [r["pertinents"] for r in ctx.realistes]
        S1 = ev.similarites(lex.encoder(textes), D_lex)
        S2 = ev.similarites(dense.encoder(textes, "requete"), D_dense)
        fusion = sum(1.0 / (k_rrf + _rangs_complets(S) + 1) for S in (S1, S2))
        res["realiste"] = {"fusion": ev.moyenne_mesures(ev.mesures_ensembles(fusion, bons)),
                           "dense_seul": ev.moyenne_mesures(ev.mesures_ensembles(S2, bons)),
                           "lexical_seul": ev.moyenne_mesures(ev.mesures_ensembles(S1, bons))}
    del dense
    _vider_gpu()
    ctx.resultats["fusion_rrf"] = {"dense": cle_dense, "lexical": cle_lexicale, **res}
    return res


def _rangs_complets(S):
    ordre = np.argsort(-S, 1)
    rang = np.empty_like(ordre)
    np.put_along_axis(rang, ordre, np.arange(S.shape[1])[None, :].repeat(S.shape[0], 0), 1)
    return rang


# ----------------------------------------------------------------------------- 2. classifieur

def entrainer_classifieur(ctx, cle=None, suivi=True):
    """
    Le classifieur du service reçoit des requêtes courtes, pas des fiches : on l'entraîne sur les fiches ET sur
    des requêtes fabriquées des produits d'entraînement, et on le mesure sur les deux (produits de test).
    """
    cle = cle or ctx.modele_choisi
    D, Q = ctx.vecteurs[cle], ctx.vecteurs_requetes[cle]
    y = np.array(ctx.categories)
    idx = {s: np.flatnonzero(ctx.split == s) for s in ("train", "val", "test")}
    empiler = lambda s: (np.vstack([_dense(D[idx[s]]), _dense(Q[idx[s]])]), list(y[idx[s]]) * 2)
    (Xtr, ytr), (Xva, yva) = empiler("train"), empiler("val")
    mlflow = _mlflow() if suivi else None
    res = {}
    lr, grille = choisir_logistique(Xtr, ytr, Xva, yva)
    courbe = []
    mlp = ClassifieurMLP().entrainer(Xtr, ytr, Xva, yva, suivi=lambda ep, perte, f1: courbe.append((ep, perte, f1)))
    for nom, clf in (("logistique", lr), ("mlp", mlp)):
        fiches = evaluer(clf, _dense(D[idx["test"]]), list(y[idx["test"]]))
        requetes = evaluer(clf, _dense(Q[idx["test"]]), list(y[idx["test"]]))
        res[nom] = {**fiches, "requetes": requetes}
    Qr = (ctx.vecteurs_realistes or {}).get(cle)
    if Qr is not None and ctx.realistes:
        for nom, clf in (("logistique", lr), ("mlp", mlp)):
            proba = clf.probabilites(_dense(Qr))
            top = np.argsort(-proba, 1)[:, :3]
            justes1 = [clf.classes[t[0]] in r["categories"] for t, r in zip(top, ctx.realistes)]
            justes3 = [any(clf.classes[j] in r["categories"] for j in t) for t, r in zip(top, ctx.realistes)]
            par_genre = {}
            for j, r in zip(justes1, ctx.realistes):
                par_genre.setdefault(r["genre"], []).append(j)
            res[nom]["realistes"] = {"exactitude": float(np.mean(justes1)), "exactitude_top3": float(np.mean(justes3)),
                                     "par_genre": {g: float(np.mean(v)) for g, v in par_genre.items()},
                                     "n": len(justes1)}
    # Sans Divers et sans les catégories de moins de 10 produits de test : un F1 macro plus stable
    n_test = Counter(y[idx["test"]])
    for nom in ("logistique", "mlp"):
        pc = res[nom]["par_categorie"]
        stables = [c for c in pc if n_test.get(c, 0) >= 10 and c != "Divers"]
        res[nom]["f1_macro_categories_stables"] = float(np.mean([pc[c]["f1"] for c in stables])) if stables else None
        res[nom]["categories_stables"] = stables
    res["logistique"].update({"C": lr.C, "f1_val_par_C": grille, "f1_val": max(grille.values())})
    res["mlp"].update({"reglages": mlp.reglages, "f1_val": mlp.meilleure_f1_val, "courbe": courbe})
    gagnant = "mlp" if res["mlp"]["f1_val"] > res["logistique"]["f1_val"] + 0.005 else "logistique"
    res["retenu"] = gagnant
    res["petites_categories"] = sorted(c for c, n in n_test.items() if n < 10)
    ctx.classifieur = {"logistique": lr, "mlp": mlp}[gagnant]
    ctx.classifieurs = {"logistique": lr, "mlp": mlp}
    ctx.resultats["classifieur"] = {"modele_empreintes": cle, **res}
    for nom in ("logistique", "mlp"):
        m = res[nom]
        print(f"{nom:<11}: fiches exactitude {m['exactitude']:.3f} F1 macro {m['f1_macro']:.3f} · "
              f"requêtes exactitude {m['requetes']['exactitude']:.3f} F1 macro {m['requetes']['f1_macro']:.3f}")
    for nom in ("logistique", "mlp"):
        if "realistes" in res[nom]:
            print(f"{nom:<11}: requêtes réalistes, bonne catégorie {res[nom]['realistes']['exactitude']:.3f} "
                  f"(dans les 3 premières {res[nom]['realistes']['exactitude_top3']:.3f})")
    print(f"Retenu (sur la validation) : {gagnant}")
    if mlflow:
        for nom in ("logistique", "mlp"):
            with mlflow.start_run(run_name=f"classifieur {nom} ({cle})"):
                mlflow.set_tags({"etape": "classifieur", "retenu": str(nom == gagnant)})
                mlflow.log_params({"modele_empreintes": cle, **({"C": lr.C} if nom == "logistique" else mlp.reglages)})
                m = res[nom]
                if "realistes" in m:
                    mlflow.log_metrics({"realistes_exactitude": m["realistes"]["exactitude"],
                                        "realistes_exactitude_top3": m["realistes"]["exactitude_top3"]})
                if m.get("f1_macro_categories_stables") is not None:
                    mlflow.log_metric("test_f1_macro_categories_stables", m["f1_macro_categories_stables"])
                mlflow.log_metrics({"test_exactitude": m["exactitude"], "test_f1_macro": m["f1_macro"],
                                    "test_f1_pondere": m["f1_pondere"], "test_exactitude_top3": m["exactitude_top3"],
                                    "test_requetes_exactitude": m["requetes"]["exactitude"],
                                    "test_requetes_f1_macro": m["requetes"]["f1_macro"],
                                    "val_f1_macro": m["f1_val"]})
                if nom == "mlp":
                    for ep, perte, f1 in courbe:
                        mlflow.log_metrics({"perte_entrainement": perte, "val_f1_macro_epoque": f1}, step=ep)
                mlflow.log_dict(m, "resultats.json")
    return res


# ----------------------------------------------------------------------------- 3. suggestions

def corpus_suggestions(ctx, n_requetes=4, graine=10):
    """Les textes que le LSTM et le préfixe apprennent : noms normalisés et requêtes fabriquées, par découpage."""
    rng = random.Random(graine)
    corpus = {"train": [], "val": [], "test": []}
    for p, s in zip(ctx.produits, ctx.split):
        textes = [normaliser(p["nom_fr"]).texte] + [requete(p["nom_fr"], rng) for _ in range(n_requetes)]
        if p.get("nom_en"):
            textes.append(normaliser(p["nom_en"]).texte)
        corpus[s].extend(textes)
    return corpus


def entrainer_suggestions(ctx, appareil="cpu", epoques=30, suivi=True, k=5):
    from .suggestions import Alphabet, Prefixe, SuggesteurLSTM, cas_de_test, evaluer_methode
    mlflow = _mlflow() if suivi else None
    corpus = corpus_suggestions(ctx)
    alphabet = Alphabet(corpus["train"])
    lstm = SuggesteurLSTM(alphabet, appareil=appareil)
    courbe = []
    debut = time.time()
    lstm.entrainer(corpus["train"], corpus["val"], epoques=epoques,
                   suivi=lambda ep, bpc, bpc_val: (courbe.append((ep, bpc, bpc_val)),
                                                    print(f"  époque {ep:2d}  bits/caractère {bpc:.3f}  validation {bpc_val:.3f}", flush=True)))
    duree = time.time() - debut
    lstm.modele.to("cpu")
    lstm.appareil = "cpu"
    prefixe = Prefixe(corpus["train"])
    bigramme = Prefixe(corpus["train"], bigramme=True)
    test_requetes = [q for q in corpus["test"]]
    cas = cas_de_test(test_requetes)
    if len(cas) > 2000:                                        # assez pour des mesures stables, et rapide
        cas = random.Random(0).sample(cas, 2000)
    vocab_train = set(prefixe.frequence)
    hors_vocab = float(np.mean([c[1] not in vocab_train for c in cas])) if cas else 0.0
    methodes = {
        "prefixe": lambda p, k: [w for w, _ in prefixe.suggerer(p, k)],
        "prefixe + bigramme": lambda p, k: [w for w, _ in bigramme.suggerer(p, k)],
        "lstm": lambda p, k: [w for w, _ in lstm.generer(p, k)],
        "lstm + vocabulaire": lambda p, k: [w for w, _ in lstm.reclasser(p, bigramme.candidats(*_decoupe(p), 30), k)],
    }
    res = {"bits_par_caractere_val": lstm.meilleur_bpc_val, "meilleure_epoque": lstm.meilleure_epoque,
           "epoques_faites": len(courbe), "epoques_max": epoques, "bits_par_caractere_test": lstm.bits_par_caractere(corpus["test"]),
           "cas_de_test": len(cas), "mots_hors_vocabulaire": hors_vocab, "courbe": courbe,
           "secondes_entrainement": round(duree, 1), "corpus": {k: len(v) for k, v in corpus.items()},
           "reglages_lstm": lstm.reglages, "methodes": {}}
    for nom, f in methodes.items():
        t0 = time.time()
        res["methodes"][nom] = {**evaluer_methode(f, cas, k), "ms_par_suggestion": (time.time() - t0) / max(len(cas), 1) * 1000}
        m = res["methodes"][nom]
        print(f"  {nom:<22} exactitude@1 {m['exactitude@1']:.3f}  @{k} {m[f'exactitude@{k}']:.3f}  "
              f"({m['ms_par_suggestion']:.1f} ms)", flush=True)
    meilleure = max(res["methodes"], key=lambda n: res["methodes"][n][f"mrr@{k}"])
    res["exemples"] = {p: {nom: f(p, 3) for nom, f in methodes.items()}
                       for p in ("rob", "robinet de l", "cab", "disj", "peint", "carreau 6", "tuyau pvc ", "amp")}
    res["retenue"] = meilleure
    ctx.lstm, ctx.prefixe_suggestions = lstm, bigramme
    ctx.corpus_suggestions = corpus
    ctx.resultats["suggestions"] = res
    if mlflow:
        with mlflow.start_run(run_name="suggestions LSTM caractères"):
            mlflow.set_tags({"etape": "suggestions", "methode_retenue": meilleure})
            mlflow.log_params({**lstm.reglages, "alphabet": len(alphabet), "textes_train": len(corpus["train"])})
            for ep, bpc, bpc_val in courbe:
                mlflow.log_metrics({"bits_par_caractere": bpc, "bits_par_caractere_val": bpc_val}, step=ep)
            mlflow.log_metrics({"bits_par_caractere_test": res["bits_par_caractere_test"],
                                "meilleure_epoque": lstm.meilleure_epoque,
                                "mots_hors_vocabulaire": hors_vocab})
            for nom, m in res["methodes"].items():
                cle = nom.replace(" + ", "_plus_").replace(" ", "_")
                mlflow.log_metrics({f"{cle}_exactitude_1": m["exactitude@1"], f"{cle}_exactitude_{k}": m[f"exactitude@{k}"],
                                    f"{cle}_mrr_{k}": m[f"mrr@{k}"]})
    return res


def _decoupe(prefixe):
    from .suggestions import decouper_contexte
    return decouper_contexte(prefixe)


# ----------------------------------------------------------------------------- 4. export pour le service

def exporter_service(ctx, dossier):
    """Écrit tout ce dont le vrai service a besoin (sans les poids du modèle d'empreintes, pris sur Hugging Face)."""
    import joblib
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    cle = ctx.modele_choisi
    m = MODELES.get(cle, {})
    clf = ctx.classifieur
    if clf.type == "mlp":
        import torch
        torch.save({"classes": clf.classes, "reglages": clf.reglages, "poids": clf.reseau.state_dict()},
                   dossier / "classifieur_mlp.pt")
        fichier_clf = "classifieur_mlp.pt"
    else:
        joblib.dump({"classes": clf.classes, "modele": clf.m}, dossier / "classifieur_logistique.joblib")
        fichier_clf = "classifieur_logistique.joblib"
    ctx.lstm.sauver(dossier / "suggestions_lstm.pt")
    (dossier / "suggestions_corpus.json").write_text(json.dumps(
        sum(ctx.corpus_suggestions.values(), []), ensure_ascii=False), encoding="utf-8")
    (dossier / "vocabulaire.json").write_text(json.dumps(
        [p["nom_fr"] for p in ctx.produits] + [p["desc_fr"] or "" for p in ctx.produits]
        + [p["nom_en"] or "" for p in ctx.produits], ensure_ascii=False), encoding="utf-8")
    config = {"modele_cle": cle, "modele": m.get("nom", cle), "prefixe_requete": m.get("requete", ""),
              "prefixe_document": m.get("document", ""), "dimension": int(ctx.vecteurs[cle].shape[1]),
              "classifieur": fichier_clf, "classifieur_type": clf.type,
              "categories": sorted(set(ctx.categories)),
              "suggestions": ctx.resultats["suggestions"]["retenue"], "version": __version__}
    (dossier / "config_service.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return config


def ecrire_resultats(ctx, chemin):
    def propre(o):
        if isinstance(o, dict):
            return {str(k): propre(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [propre(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, set):
            return sorted(o)
        return o
    Path(chemin).write_text(json.dumps(propre(ctx.resultats), ensure_ascii=False, indent=2), encoding="utf-8")
