"""
Le rapport du module 3, régénéré à chaque exécution du banc d'essai à partir de resultats.json :
rapport/RAPPORT_MODULE3.md et ses figures (rapport/figures/).
"""

import json
from pathlib import Path

import numpy as np


def _f(x, n=3):
    return "–" if x is None else f"{x:.{n}f}".replace(".", ",")


def _ms(x):
    return "–" if x is None else f"{x:.0f}"


def figures(res, dossier):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dossier.mkdir(parents=True, exist_ok=True)
    noms = []
    comp = {k: v for k, v in res.get("comparaison", {}).items() if "erreur" not in v}
    if comp:
        cles = list(comp)
        series = {"recherche FR (MRR@10)": [comp[c]["propre"]["mrr@10"] for c in cles],
                  "requêtes bruitées, normalisées (MRR@10)": [comp[c]["bruitee_normalisee_corrigee"]["mrr@10"] for c in cles],
                  "catégorie (F1 macro)": [comp[c]["categorie"]["f1_macro"] for c in cles]}
        if all("bilingue" in comp[c] for c in cles):
            series["FR→EN (rappel@1)"] = [comp[c]["bilingue"]["fr_vers_en"]["rappel@1"] for c in cles]
        fig, ax = plt.subplots(figsize=(11, 4.5))
        x = np.arange(len(cles))
        w = 0.8 / len(series)
        for i, (nom, v) in enumerate(series.items()):
            ax.bar(x + i * w - 0.4 + w / 2, v, w, label=nom)
        ax.set_xticks(x, cles, rotation=20, ha="right")
        ax.set_ylim(0, 1)
        ax.set_title("Comparaison des modèles de texte (plus haut = mieux)")
        ax.legend(fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(dossier / "comparaison_modeles.png", dpi=130)
        plt.close(fig)
        noms.append("comparaison_modeles.png")
    reels = {k: v for k, v in comp.items() if "realiste" in v}
    if reels:
        cles = list(reels)
        genres = list(next(iter(reels.values()))["realiste"]["par_genre"])
        fig, ax = plt.subplots(figsize=(11, 4.5))
        x = np.arange(len(cles))
        series = [("requêtes fabriquées (MRR@10)", [reels[c]["propre"]["mrr@10"] for c in cles])]
        series += [(f"réalistes : {g}", [reels[c]["realiste"]["par_genre"].get(g, {}).get("ndcg@10", 0) for c in cles])
                   for g in genres]
        w = 0.8 / len(series)
        for i, (nom, v) in enumerate(series):
            ax.bar(x + i * w - 0.4 + w / 2, v, w, label=nom, hatch="//" if i == 0 else None)
        ax.set_xticks(x, cles, rotation=20, ha="right")
        ax.set_ylim(0, 1)
        ax.set_title("Requêtes fabriquées contre requêtes réalistes (nDCG@10 par genre)")
        ax.legend(fontsize=7, ncol=3)
        fig.tight_layout()
        fig.savefig(dossier / "requetes_realistes.png", dpi=130)
        plt.close(fig)
        noms.append("requetes_realistes.png")
    clf = res.get("classifieur")
    if clf:
        m = clf[clf["retenu"]]
        classes = list(m["par_categorie"])
        C = np.array(m["confusion"], dtype=float)
        C = C / np.maximum(C.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.imshow(C, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(classes)), classes, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(classes)), classes, fontsize=8)
        ax.set_xlabel("catégorie prédite")
        ax.set_ylabel("vraie catégorie")
        ax.set_title(f"Matrice de confusion (test, fiches) : {clf['retenu']}")
        fig.tight_layout()
        fig.savefig(dossier / "confusion.png", dpi=130)
        plt.close(fig)
        noms.append("confusion.png")
        if clf["mlp"].get("courbe"):
            ep, perte, f1 = zip(*clf["mlp"]["courbe"])
            fig, ax = plt.subplots(figsize=(7, 3.5))
            ax.plot(ep, perte, label="perte d'entraînement")
            ax2 = ax.twinx()
            ax2.plot(ep, f1, color="tab:orange", label="F1 macro validation")
            ax.set_xlabel("époque")
            ax.set_title("Entraînement du perceptron (classifieur)")
            fig.legend(loc="upper right", fontsize=8)
            fig.tight_layout()
            fig.savefig(dossier / "courbe_mlp.png", dpi=130)
            plt.close(fig)
            noms.append("courbe_mlp.png")
    sug = res.get("suggestions")
    if sug and sug.get("courbe"):
        ep, bpc, bpc_val = zip(*sug["courbe"])
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.plot(ep, bpc, label="entraînement")
        ax.plot(ep, bpc_val, label="validation")
        ax.set_xlabel("époque")
        ax.set_ylabel("bits par caractère")
        ax.set_title("Entraînement du LSTM par caractères")
        ax.legend()
        fig.tight_layout()
        fig.savefig(dossier / "courbe_lstm.png", dpi=130)
        plt.close(fig)
        noms.append("courbe_lstm.png")
    return noms


EXPLICATIONS = """
## Comment marchent les modèles

### TF-IDF (la base simple)
Chaque texte devient un vecteur de très grande taille, une case par mot (TF-IDF mots) ou par morceau de
2 à 5 lettres (TF-IDF caractères). La valeur d'une case est grande si le mot est fréquent dans ce texte
mais rare dans le catalogue. Deux textes se ressemblent s'ils partagent des mots rares. Rien n'est appris par
un réseau : c'est un comptage. Les morceaux de lettres résistent mieux aux fautes de frappe (« robinnet »
garde presque tous les morceaux de « robinet ») et rapprochent des mots voisins dans les deux langues
(« câble » / « cable »), mais le TF-IDF ne sait pas que « tap » et « robinet » veulent dire la même chose.

### Les modèles de phrases multilingues (sentence-transformers)
Ce sont des Transformers (BERT, XLM-RoBERTa) déjà entraînés par d'autres sur des millions de paires de phrases.
Le texte est découpé en sous-mots, chaque sous-mot devient un vecteur, les couches d'attention les mélangent
selon le contexte, puis on fait la moyenne des vecteurs (mean pooling) pour obtenir une seule empreinte de
quelques centaines de nombres, ramenée à une norme de 1. L'entraînement de ces modèles est contrastif : on
rapproche les empreintes de deux phrases qui veulent dire la même chose (une question et sa réponse, une phrase
et sa traduction) et on éloigne celles des autres phrases du même lot. C'est pour cela qu'une requête en
français peut retrouver un nom en anglais. Nous ne les ré-entraînons pas : nous les comparons tels quels.
- **paraphrase-multilingual** (MiniLM, mpnet) : un modèle anglais de paraphrases, transmis à 50 langues par
  distillation (le modèle multilingue apprend à imiter les empreintes du modèle anglais sur des traductions).
- **LaBSE** : entraîné sur des paires de traductions dans 109 langues, très bon pour retrouver une traduction,
  moins pour les ressemblances de sens.
- **multilingual-e5** (small, base, large) : entraîné sur des paires requête / passage ; il attend le
  préfixe « query: » devant une requête et « passage: » devant une fiche produit.
- **CLIP multilingue** : le modèle texte déjà utilisé dans l'application, distillé pour parler la langue de
  l'encodeur texte de CLIP (utile pour comparer un texte à une image).

### La régression logistique (classifieur)
Pour chaque catégorie, une somme pondérée des nombres de l'empreinte donne un score ; la fonction softmax
transforme les scores en probabilités. Les poids sont appris en minimisant l'entropie croisée (l'erreur sur
la bonne catégorie), avec une pénalité sur la taille des poids (régularisation, force réglée sur la validation)
et des poids de classe plus forts pour les petites catégories.

### Le perceptron multicouche (classifieur, PyTorch)
Empreinte → couche cachée de 256 neurones (ReLU) → une sortie par catégorie. L'entraînement répète :
1. on prend un lot de 64 exemples (fiches et requêtes fabriquées des produits d'entraînement) ;
2. propagation avant : le réseau calcule ses probabilités ;
3. on mesure l'entropie croisée, pondérée pour que les petites catégories comptent davantage ;
4. rétropropagation : le gradient de l'erreur par rapport à chaque poids ;
5. AdamW déplace chaque poids un peu dans le sens qui réduit l'erreur (taux d'apprentissage 0,001) ;
6. l'abandon (dropout) éteint au hasard 30 % des neurones à chaque pas pour éviter d'apprendre par cœur.
Après chaque époque (un passage sur toutes les données), on mesure le F1 macro sur la validation ;
on garde la meilleure époque et on s'arrête après 15 époques sans progrès (arrêt anticipé).

### Le LSTM par caractères (suggestions)
Le réseau lit la requête une lettre à la fois. Chaque lettre devient un vecteur (embedding de 48 nombres) ;
deux couches LSTM de 256 cellules gardent une mémoire de ce qui a été lu : à chaque lettre, trois « portes »
apprises décident quoi oublier, quoi ajouter et quoi transmettre. Une couche de sortie donne la probabilité
de chaque lettre suivante. Entraînement : sur chaque nom de produit et requête fabriquée, on demande de
prédire la lettre suivante à chaque position (en lui donnant les vraies lettres précédentes) ; l'erreur est
l'entropie croisée, mesurée en bits par caractère (moins il y en a, mieux il prédit). Adam, taux 0,003,
gradients limités à 1 (les LSTM peuvent exploser), arrêt anticipé sur la validation.
Pour suggérer, une recherche en faisceau garde les 10 débuts de mot les plus probables, lettre après lettre,
jusqu'à une espace. Variante « LSTM + vocabulaire » : on prend les mots du catalogue qui commencent comme
ce qui est tapé, et le LSTM les classe par probabilité.

### La recherche par préfixe (base simple des suggestions)
On liste les mots du catalogue qui commencent par ce qui est tapé, du plus fréquent au moins fréquent.
Variante bigramme : on préfère les mots qui suivent souvent le mot précédent (« robinet » → « lavabo »).
"""


NOMS_GENRES = {"synonyme": "synonymes", "besoin": "le besoin", "metier": "métier", "anglais": "anglais",
               "ecrit_client": "écrit vite"}


def _phrase_realistes(rr):
    if not rr:
        return "non mesurées."
    return (f"{rr['gardees']} requêtes écrites à la main à partir des besoins d'un client, pas des noms des fiches "
            "(synonymes, besoin sans le nom du produit, termes de métier, anglais, écriture rapide). Chaque requête "
            "a une règle qui désigne tous les produits du catalogue qui y répondent ; on mesure la précision@5, le "
            "succès@5 et le nDCG@10 (les bons produits en haut de la liste comptent plus). Requêtes écartées faute de "
            f"produit dans ce catalogue : {', '.join(rr['ecartees_sans_produit']) or 'aucune'}.")


def _section_realistes(res, comp):
    rr = res.get("requetes_realistes")
    reels = {k: v for k, v in comp.items() if "realiste" in v}
    if not rr or not reels:
        return []
    genres = [g for g in NOMS_GENRES if g in rr["par_genre"]]
    L = ["", "### 3.1 bis Requêtes réalistes : la comparaison honnête", "",
         "**Le biais des requêtes fabriquées.** Une requête fabriquée reprend des mots du nom du produit cherché : "
         f"en moyenne **{_f(rr['recouvrement_lexical_requetes_fabriquees'], 2)}** de ses mots sont dans le nom d'un bon "
         f"produit, contre **{_f(rr['recouvrement_lexical_requetes_realistes'], 2)}** pour les requêtes réalistes. "
         "Le TF-IDF, qui compare des mots, est donc avantagé sur les premières par construction ; les modèles de "
         "phrases, eux, sont faits pour rapprocher des textes de même sens écrits avec d'autres mots.", "",
         "| genre | requêtes | produits pertinents (moyenne) | recouvrement lexical |", "|---|---|---|---|"]
    for g in genres:
        v = rr["par_genre"][g]
        L.append(f"| {NOMS_GENRES[g]} | {v['requetes']} | {v['produits_pertinents_moyen']:.0f} | {_f(v['recouvrement_lexical'], 2)} |")
    L += ["", "nDCG@10 par genre (requêtes passées par la normalisation et la correction, comme dans le service) :", "",
          "| modèle | tous | " + " | ".join(NOMS_GENRES[g] for g in genres) + " | P@5 | succès@5 | mots peu partagés | sans correction |",
          "|---|---|" + "---|" * len(genres) + "---|---|---|---|"]
    for c, v in reels.items():
        r = v["realiste"]
        L.append(f"| {c} | **{_f(r['ndcg@10'])}** | " + " | ".join(_f(r["par_genre"].get(g, {}).get("ndcg@10")) for g in genres)
                 + f" | {_f(r['precision@5'])} | {_f(r['succes@5'])} | {_f(r['recouvrement_faible'].get('ndcg@10'))} | "
                 f"{_f(v.get('realiste_sans_correction', {}).get('ndcg@10'))} |")
    L += ["", "« mots peu partagés » : les requêtes dont moins de la moitié des mots sont dans le nom d'un bon produit."]
    # Lecture automatique
    best_fab = max(comp, key=lambda c: comp[c]["propre"]["mrr@10"])
    best_real = max(reels, key=lambda c: reels[c]["realiste"]["ndcg@10"])
    tfidf = [c for c in reels if reels[c]["type"] == "tfidf"]
    denses = [c for c in reels if reels[c]["type"] != "tfidf"]
    L += ["", "**Lecture.** Sur les requêtes fabriquées, le meilleur est **" + best_fab + "** (MRR@10 "
          f"{_f(comp[best_fab]['propre']['mrr@10'])}) ; sur les requêtes réalistes, c'est **{best_real}** "
          f"(nDCG@10 {_f(reels[best_real]['realiste']['ndcg@10'])})."]
    if tfidf and denses:
        t = max(tfidf, key=lambda c: reels[c]["realiste"]["ndcg@10"])
        d = max(denses, key=lambda c: reels[c]["realiste"]["ndcg@10"])
        rt, rd = reels[t]["realiste"], reels[d]["realiste"]
        L.append(f"Meilleur TF-IDF ({t}) contre meilleur modèle de phrases ({d}) : nDCG@10 {_f(rt['ndcg@10'])} contre "
                 f"{_f(rd['ndcg@10'])} ; en anglais {_f(rt['par_genre'].get('anglais', {}).get('ndcg@10'))} contre "
                 f"{_f(rd['par_genre'].get('anglais', {}).get('ndcg@10'))} ; sur les requêtes aux mots peu partagés "
                 f"{_f(rt['recouvrement_faible'].get('ndcg@10'))} contre {_f(rd['recouvrement_faible'].get('ndcg@10'))}.")
        ecart = (rd["recouvrement_faible"].get("ndcg@10") or 0) - (rt["recouvrement_faible"].get("ndcg@10") or 0)
        if ecart >= 0.03:
            L.append("C'est là que se voit l'apport du modèle de phrases : il retrouve un produit sans partager ses mots, "
                     "ce que le TF-IDF ne peut pas faire. Le classement sur les requêtes fabriquées ne le montrait pas.")
        elif ecart <= -0.03:
            L.append("Ici, même sur les requêtes qui partagent peu de mots, le TF-IDF reste devant : les modèles de "
                     "phrases testés tels quels ne comprennent pas assez ce vocabulaire de quincaillerie. Piste : les "
                     "affiner sur des paires requête / produit (apprentissage contrastif) quand il y aura de vraies requêtes.")
        else:
            L.append("Sur les requêtes qui partagent peu de mots, l'écart est faible : ni l'un ni l'autre ne suffit seul, "
                     "d'où l'intérêt de la fusion (3.5).")
    choix = (res.get("choix") or {}).get("modele")
    if choix in reels:
        pires = sorted(reels[choix]["realiste"]["par_requete"], key=lambda m: m["ndcg@10"])[:8]
        L += ["", f"Les requêtes réalistes les plus difficiles pour {choix} (à regarder pour améliorer le service) :", "",
              "| requête | genre | nDCG@10 | P@5 |", "|---|---|---|---|"]
        L += [f"| {m['texte']} | {NOMS_GENRES.get(m['genre'], m['genre'])} | {_f(m['ndcg@10'])} | {_f(m['precision@5'])} |"
              for m in pires]
    return L


def _commentaire_categories(res, clf):
    d = res.get("donnees", {})
    m = clf[clf["retenu"]]
    pc = m["par_categorie"]
    L = ["", "**Lecture des catégories.**"]
    if "Divers" in pc and pc["Divers"]["n"] and pc["Divers"]["f1"] < 0.6:
        dv = pc["Divers"]
        fusion = d.get("fusionnees_dans_divers") or []
        L.append(f"- *Divers* (F1 {_f(dv['f1'])} sur {dv['n']} produits de test) n'est pas une vraie catégorie : c'est un "
                 "fourre-tout du site (« divers, miscellaneous »)" + (f", plus les catégories de moins de 5 produits "
                 f"({', '.join(fusion)})" if fusion else "") + ". Ses produits ressemblent à ceux d'autres rayons "
                 "(un outil, une pièce de plomberie…), donc le classifieur les range ailleurs, et ce n'est pas faux "
                 "pour un client. Dans le service, une prédiction Divers ou peu sûre est rendue avec les 3 meilleures "
                 "catégories et leurs probabilités, pour que l'appli ne s'appuie pas sur un seul choix.")
    absentes = [c for c, x in pc.items() if x["n"] == 0]
    if absentes:
        L.append(f"- Catégories sans aucun produit de test (pas de mesure possible) : {', '.join(absentes)}.")
    petites = [c for c, x in pc.items() if 0 < x["n"] < 10]
    if petites:
        liste = ", ".join(f"{c} : {pc[c]['n']}" for c in petites)
        L.append(f"- Petites catégories ({liste} produits de test) : "
                 "un seul produit mal classé fait varier le F1 de 0,1 à 0,5 ; ces chiffres ne permettent pas de "
                 "conclure. Le catalogue du groupe 1 (1 596 produits) et une validation croisée les rendront plus sûrs.")
    for nom in ("logistique", "mlp"):
        x = clf[nom]
        if x.get("f1_macro_categories_stables") is not None:
            L.append(f"- {nom} : F1 macro sur les catégories d'au moins 10 produits de test, Divers exclu "
                     f"({len(x['categories_stables'])} catégories) : **{_f(x['f1_macro_categories_stables'])}** "
                     f"(contre {_f(x['f1_macro'])} sur toutes).")
    for nom in ("logistique", "mlp"):
        r = clf[nom].get("realistes")
        if r:
            L.append(f"- {nom} sur les {r['n']} requêtes réalistes (juste si la catégorie prédite est celle d'un bon "
                     f"produit) : {_f(r['exactitude'])}, dans les 3 premières {_f(r['exactitude_top3'])} ; par genre : "
                     + ", ".join(f"{NOMS_GENRES.get(g, g)} {_f(v)}" for g, v in r["par_genre"].items()) + ".")
    return L


def _commentaire_suggestions(sug):
    L = [""]
    if sug.get("meilleure_epoque"):
        L.append(f"**Arrêt anticipé.** La perte de validation est la plus basse à l'époque {sug['meilleure_epoque']} "
                 f"({_f(sug['bits_par_caractere_val'], 3)} bits par caractère) ; ensuite elle remonte pendant que la perte "
                 "d'entraînement continue de baisser : le réseau commence à apprendre par cœur les textes d'entraînement. "
                 f"L'entraînement s'arrête après {sug.get('epoques_faites')} époques (patience de 4) et **ce sont les poids de "
                 f"l'époque {sug['meilleure_epoque']} qui sont gardés** et mesurés, pas ceux de la dernière.")
    met = sug.get("methodes", {})
    if "lstm" in met and "prefixe + bigramme" in met:
        b, l = met["prefixe + bigramme"], met["lstm"]
        lv = met.get("lstm + vocabulaire", l)
        gagnant = sug.get("retenue")
        if gagnant != "prefixe + bigramme":
            g = met.get(gagnant, l)
            L += ["", f"**{gagnant} gagne ici** (exactitude@1 {_f(g['exactitude@1'])} contre {_f(b['exactitude@1'])} pour "
                  f"préfixe + bigramme), pour {g['ms_par_suggestion']:.0f} ms contre "
                  f"{b['ms_par_suggestion']:.1f} ms par suggestion : à vérifier sous la charge du service."]
            return L
        L += ["", f"**Pourquoi la base bigramme gagne.** Exactitude@1 : préfixe + bigramme {_f(b['exactitude@1'])}, "
              f"LSTM {_f(l['exactitude@1'])}, LSTM + vocabulaire {_f(lv['exactitude@1'])}. Le vocabulaire du catalogue est "
              f"fermé et petit, et presque tous les mots du test existent déjà dans l'entraînement "
              f"(hors vocabulaire : {_f(sug.get('mots_hors_vocabulaire'))}) : compter les mots et les paires de mots suffit. "
              "Le LSTM sait inventer la fin d'un mot jamais vu, mais il invente aussi des mots faux (« peintile », "
              "« cabre ») que la mesure punit, et il a peu de textes pour apprendre (quelques milliers de requêtes). "
              f"Il est aussi plus de mille fois plus lent ({l['ms_par_suggestion']:.0f} ms contre {b['ms_par_suggestion']:.1f} ms "
              f"par suggestion). Le service utilise donc **{gagnant}**. Le LSTM reste utile en reclassement, et "
              "deviendrait intéressant avec les vraies requêtes des utilisateurs (fautes, mots nouveaux) : c'est une "
              "piste écrite, pas un choix par défaut."]
    return L


def _a_retenir(res):
    L = []
    choix = (res.get("choix") or {}).get("modele")
    comp = res.get("comparaison", {})
    if choix and choix in comp:
        v = comp[choix]
        r = v.get("realiste", {})
        L.append(f"- Modèle d'empreintes du service : **{choix}** ({v['modele']}, {v['dimension']} nombres), "
                 f"latence CPU {_ms(v.get('latence_cpu_ms'))} ms ; requêtes réalistes nDCG@10 {_f(r.get('ndcg@10'))}.")
    bi = comp.get(choix, {}).get("bilingue") if choix else None
    if bi:
        L.append(f"- Bilingue (avec {res.get('anglais')}) : FR→EN rappel@1 {_f(bi['fr_vers_en']['rappel@1'])}, "
                 f"EN→FR {_f(bi['en_vers_fr']['rappel@1'])}.")
    reels = {k: v for k, v in comp.items() if "erreur" not in v and "realiste" in v}
    if reels:
        bf = max(reels, key=lambda c: reels[c]["propre"]["mrr@10"])
        br = max(reels, key=lambda c: reels[c]["realiste"]["ndcg@10"])
        L.append(f"- Requêtes fabriquées à partir des noms : meilleur {bf} ; requêtes écrites comme un client "
                 f"(section 3.1 bis) : meilleur {br}. Les requêtes fabriquées avantagent le TF-IDF (biais lexical).")
    clf = res.get("classifieur")
    if clf:
        m = clf[clf["retenu"]]
        L.append(f"- Classifieur retenu : {clf['retenu']} (F1 macro fiches {_f(m['f1_macro'])}, requêtes {_f(m['requetes']['f1_macro'])}).")
    sug = res.get("suggestions")
    if sug:
        L.append(f"- Suggestions : {sug['retenue']} retenue ; LSTM gardé à sa meilleure époque de validation "
                 f"({sug.get('meilleure_epoque')}).")
    return (["## Ce qu'il faut retenir", ""] + L + [""]) if L else []


def ecrire_rapport(res, dossier):
    dossier = Path(dossier)
    figs = figures(res, dossier / "figures")
    d = res.get("donnees", {})
    L = ["# Module 3 : langage (groupe 3) – rapport des résultats", "",
         "Projet AllYouNeed 237. Rapport régénéré automatiquement par le banc d'essai (`resultats.json`). "
         "Tous les essais sont aussi dans MLflow (paramètres, mesures, fichiers).", "",
         *_a_retenir(res),
         "## 1. Données", "",
         f"- Catalogue utilisé : `{Path(d.get('fichier', '?')).name}` ({d.get('produits')} produits). "
         "**Provisoire** : c'est la collecte du groupe 3 ; le catalogue officiel du groupe 1 (1 596 produits, "
         "français et anglais) sera lu par le même chargeur dès qu'il sera publié.",
         f"- Textes en anglais dans le catalogue : {d.get('avec_anglais')} produits. "
         f"Pour la tâche bilingue : **{res.get('anglais') or 'aucun anglais : tâche bilingue non mesurée'}**.",
         f"- Découpage entraînement / validation / test : {d.get('decoupage')} ; deux produits au nom identique "
         f"(« jumeaux ») sont toujours du même côté ({d.get('produits_avec_jumeau')} produits ont un jumeau, "
         f"{d.get('jumeaux_deplaces')} déplacés pour respecter cette règle).",
         f"- Catégories rangées dans Divers (moins de 5 produits) : {', '.join(d.get('fusionnees_dans_divers') or []) or 'aucune'}.",
         "", "| catégorie | produits |", "|---|---|"]
    L += [f"| {c} | {n} |" for c, n in (d.get("categories") or {}).items()]
    tr = res.get("traduction")
    if tr:
        c = tr.get("controle", {})
        L += ["", "### Traduction automatique des noms (en attendant le catalogue du groupe 1)", "",
              f"Modèle `{tr['modele']}` (MarianMT, Transformer encodeur-décodeur entraîné sur les corpus parallèles OPUS), "
              f"chargé directement avec `AutoModelForSeq2SeqLM` puis `generate` (recherche en faisceau de 4) : la tâche "
              f"« translation » de `pipeline` n'existe plus dans transformers 5. {tr.get('noms_uniques')} noms différents "
              f"traduits en {tr.get('secondes')} s.",
              f"Contrôle par un lexique de {len(c.get('par_terme', {}))} termes du métier présents dans les noms : "
              f"**{_f(c.get('taux_termes_bien_traduits'))}** des termes ont un équivalent anglais attendu dans la traduction "
              f"({c.get('termes_controles')} occurrences ; traductions vides : {c.get('traductions_vides')} ; "
              f"identiques au français : {c.get('traductions_identiques_au_francais')}).", "",
              "| terme | noms | bien traduits |", "|---|---|---|"]
        L += [f"| {t} | {v['noms']} | {v['bien_traduits']} |" for t, v in c.get("par_terme", {}).items()]
        L += ["", "| nom français | traduction |", "|---|---|"]
        L += [f"| {fr} | {en} |" for fr, en in tr.get("exemples", [])[:10]]
    L += ["", "## 2. Protocole", "",
          "- **Recherche en français** : pour chaque produit, une requête fabriquée à partir de son nom (le premier mot "
          "et 1 à 3 autres mots, sans accents une fois sur deux). Le produit, ou un jumeau, doit sortir parmi les "
          "k premiers de tout le catalogue. Mesures : rappel@1, @5, @10 et MRR@10 (moyenne de 1/rang).",
          "- **Requêtes bruitées** : les mêmes, avec une faute de frappe et une autre écriture des unités "
          "(« 2,5mm² », « 60 X 60 », « 50kgs »). Mesurées sans normalisation, avec la normalisation des unités, "
          "puis avec la correction des fautes.",
          "- **Bilingue** : chaque nom français doit retrouver le nom anglais du même produit parmi tous les noms "
          "anglais (et l'inverse).",
          "- **Requêtes réalistes** : " + _phrase_realistes(res.get("requetes_realistes")),
          "- **Catégorie** : régression logistique sur les empreintes des fiches d'entraînement, force choisie sur la "
          "validation, mesurée sur le test : exactitude, F1 macro (chaque catégorie compte autant).",
          "- **Latence** : temps pour encoder une requête seule sur processeur (le service tournera sans GPU).",
          "- Les mesures par catégorie sont dans `resultats.json` et MLflow ; le tableau 3.3 les donne pour le modèle retenu.", ""]
    comp = {k: v for k, v in res.get("comparaison", {}).items() if "erreur" not in v}
    if comp:
        L += ["## 3. Comparaison des modèles", "", "### 3.1 Tableau général", "",
              "| modèle | dim. | FR R@1 | FR R@5 | FR MRR | bruitées R@5 | réalistes nDCG@10 | réalistes P@5 | FR→EN R@1 | EN→FR R@1 | catégorie F1 | latence CPU (ms) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c, v in comp.items():
            bi = v.get("bilingue", {})
            L.append(f"| {c} | {v['dimension']} | {_f(v['propre']['rappel@1'])} | {_f(v['propre']['rappel@5'])} | "
                     f"{_f(v['propre']['mrr@10'])} | {_f(v['bruitee_normalisee_corrigee']['rappel@5'])} | "
                     f"{_f(v.get('realiste', {}).get('ndcg@10'))} | {_f(v.get('realiste', {}).get('precision@5'))} | "
                     f"{_f(bi.get('fr_vers_en', {}).get('rappel@1'))} | {_f(bi.get('en_vers_fr', {}).get('rappel@1'))} | "
                     f"{_f(v['categorie']['f1_macro'])} | {_ms(v.get('latence_cpu_ms'))} |")
        if "comparaison_modeles.png" in figs:
            L += ["", "![comparaison](figures/comparaison_modeles.png)"]
        L += _section_realistes(res, comp)
        if "requetes_realistes.png" in figs:
            L += ["", "![requêtes réalistes](figures/requetes_realistes.png)"]
        L += ["", "### 3.2 Ce qu'apporte la normalisation (requêtes bruitées, rappel@5)", "",
              "| modèle | sans normalisation | unités et dimensions | + correction des fautes |", "|---|---|---|---|"]
        for c, v in comp.items():
            L.append(f"| {c} | {_f(v['bruitee_sans_normalisation']['rappel@5'])} | {_f(v['bruitee_normalisee']['rappel@5'])} | "
                     f"{_f(v['bruitee_normalisee_corrigee']['rappel@5'])} |")
    choix = res.get("choix")
    if choix:
        cle = choix["modele"]
        v = comp[cle]
        L += ["", "### 3.3 Résultats par catégorie du modèle retenu (recherche FR, requêtes propres)", "",
              "| catégorie | requêtes | rappel@1 | rappel@5 | MRR@10 |", "|---|---|---|---|---|"]
        for cat, m in v["propre"]["par_categorie"].items():
            alerte = " ⚠" if m["n"] < 20 else ""
            L.append(f"| {cat}{alerte} | {m['n']} | {_f(m['rappel@1'])} | {_f(m['rappel@5'])} | {_f(m['mrr@10'])} |")
        L += ["", "⚠ : moins de 20 requêtes, chiffre fragile.", "",
              "### 3.4 Le modèle retenu", "",
              f"Règle : {choix['regle']}. Score global = moyenne pondérée de la MRR FR (requêtes fabriquées propres), "
              "de la MRR sur requêtes bruitées corrigées, du F1 macro de catégorie, du rappel@1 bilingue (si mesuré) "
              "et du nDCG@10 des requêtes réalistes (poids 2). Le service doit rendre une empreinte dense de taille fixe "
              "(contrat C3, index du groupe 4) : un TF-IDF n'est donc pas candidat, même s'il gagne une mesure.", "",
              "| modèle | score global | réalistes nDCG@10 | fabriquées MRR@10 | latence CPU (ms) |", "|---|---|---|---|---|"]
        for c, t in sorted(choix["tableau"].items(), key=lambda kv: -kv[1]["score_global"]):
            L.append(f"| {'**' + c + '**' if c == cle else c} | {_f(t['score_global'])} | {_f(t.get('realiste_ndcg@10'))} | "
                     f"{_f(t.get('fabriquees_mrr@10'))} | {_ms(t['latence_cpu_ms'])} |")
        L += ["", f"**Retenu : {cle}** ({comp[cle]['modele']}, {comp[cle]['dimension']} nombres par empreinte)."]
    fu = res.get("fusion_rrf")
    if fu:
        L += ["", "### 3.5 Bonus : fusion avec le TF-IDF", "",
              f"Fusion par rangs (RRF) de {fu['dense']} et de {fu['lexical']} : rappel@5 "
              f"{_f(fu['propre']['rappel@5'])} (requêtes propres), {_f(fu['bruitee_normalisee_corrigee']['rappel@5'])} "
              "(bruitées corrigées)."]
        if fu.get("realiste"):
            r = fu["realiste"]
            L += ["", f"Sur les requêtes réalistes (nDCG@10) : fusion {_f(r['fusion']['ndcg@10'])}, {fu['dense']} seul "
                  f"{_f(r['dense_seul']['ndcg@10'])}, {fu['lexical']} seul {_f(r['lexical_seul']['ndcg@10'])}."]
        L += ["", "Conseil au groupe 4 (index et recherche) : garder l'empreinte dense du service pour le sens (synonymes, "
              "anglais) et y ajouter un index lexical (TF-IDF ou BM25) pour les références et les dimensions exactes, "
              "fusionnés par rangs (RRF)."]
    clf = res.get("classifieur")
    if clf:
        L += ["", "## 4. Classifieur de catégorie (texte seul)", "",
              f"Sur les empreintes de {clf['modele_empreintes']}, entraîné sur les fiches et des requêtes fabriquées des "
              "produits d'entraînement ; choisi sur la validation ; mesuré sur les produits de test.", "",
              "| classifieur | fiches : exactitude | fiches : F1 macro | top 3 | requêtes : exactitude | requêtes : F1 macro |",
              "|---|---|---|---|---|---|"]
        for nom in ("logistique", "mlp"):
            m = clf[nom]
            L.append(f"| {nom}{' (retenu)' if nom == clf['retenu'] else ''} | {_f(m['exactitude'])} | {_f(m['f1_macro'])} | "
                     f"{_f(m['exactitude_top3'])} | {_f(m['requetes']['exactitude'])} | {_f(m['requetes']['f1_macro'])} |")
        m = clf[clf["retenu"]]
        L += ["", "| catégorie | fiches de test | précision | rappel | F1 |", "|---|---|---|---|---|"]
        for cat, x in m["par_categorie"].items():
            if x["n"] == 0:
                L.append(f"| {cat} | 0 | – | – | – |")
                continue
            alerte = " ⚠" if x["n"] < 10 else ""
            L.append(f"| {cat}{alerte} | {x['n']} | {_f(x['precision'])} | {_f(x['rappel'])} | {_f(x['f1'])} |")
        L += ["", "⚠ : moins de 10 produits de test : on ne tire pas de conclusion de ce chiffre."]
        L += _commentaire_categories(res, clf)
        for f in ("confusion.png", "courbe_mlp.png"):
            if f in figs:
                L += ["", f"![{f}](figures/{f})"]
    sug = res.get("suggestions")
    if sug:
        L += ["", "## 5. Suggestions de fin de requête", "",
              f"Cas de test : {sug['cas_de_test']} (chaque mot des requêtes de produits de test, après 1, 2 ou 3 lettres). "
              f"Mots du test absents du vocabulaire d'entraînement : {_f(sug['mots_hors_vocabulaire'])}. "
              f"LSTM : {_f(sug['bits_par_caractere_test'], 2)} bits par caractère sur le test, "
              f"entraîné en {sug['secondes_entrainement']} s.", "",
              "| méthode | exactitude@1 | exactitude@5 | MRR@5 | après 1 lettre | après 3 lettres | ms par suggestion |",
              "|---|---|---|---|---|---|---|"]
        for nom, m in sug["methodes"].items():
            L.append(f"| {nom}{' (retenue)' if nom == sug['retenue'] else ''} | {_f(m['exactitude@1'])} | "
                     f"{_f(m['exactitude@5'])} | {_f(m['mrr@5'])} | {_f(m.get('exactitude@5_apres_1_lettres'))} | "
                     f"{_f(m.get('exactitude@5_apres_3_lettres'))} | {m['ms_par_suggestion']:.1f} |")
        if sug.get("exemples"):
            L += ["", "| tapé | " + " | ".join(sug["methodes"]) + " |", "|---|" + "---|" * len(sug["methodes"])]
            for p, par in sug["exemples"].items():
                L.append(f"| « {p} » | " + " | ".join(", ".join(par[n]) for n in sug["methodes"]) + " |")
        if "courbe_lstm.png" in figs:
            L += ["", "![courbe LSTM](figures/courbe_lstm.png)"]
        L += _commentaire_suggestions(sug)
    L += [EXPLICATIONS,
          "## Limites", "",
          "- Les requêtes **fabriquées** viennent des noms de produits : elles favorisent le TF-IDF (biais lexical, voir 3.1 bis). "
          "Le jeu **réaliste** corrige en partie ce biais, mais il est petit et écrit par nous ; de vraies requêtes "
          "d'utilisateurs, journalisées par le service puis jugées, donneront la mesure de référence.",
          "- Tant que le catalogue officiel n'est pas là, l'anglais de la tâche bilingue vient d'une **traduction "
          "automatique** : les chiffres bilingues mesurent alors la capacité à retrouver cette traduction.",
          "- Le catalogue est provisoire (collecte du groupe 3) ; les chiffres changeront avec celui du groupe 1.",
          "- Petites catégories : quelques produits de test seulement ; leurs chiffres sont signalés et fragiles.",
          "- La latence est mesurée sur le processeur de Kaggle ; elle sera différente sur le serveur du projet.", "",
          "## Reproduire", "",
          "- Banc d'essai complet : notebook `kaggle/module3_experiences.ipynb` (GPU), ou `python experiences/lancer_tout.py`.",
          "- Suivi : `mlflow ui --backend-store-uri sqlite:///suivi_mlflow/mlflow.db` dans le dossier des résultats.",
          "- Empreintes du catalogue pour le groupe 4 : `python pipeline/etape_empreintes_textes.py`.", ""]
    (dossier / "RAPPORT_MODULE3.md").write_text("\n".join(L), encoding="utf-8")
    return dossier / "RAPPORT_MODULE3.md"
