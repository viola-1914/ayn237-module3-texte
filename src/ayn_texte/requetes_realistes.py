"""
Un jeu de requêtes « réalistes », écrites à la main à partir des besoins d'un client (pas à partir des noms
des fiches), pour une comparaison honnête des modèles.

Pourquoi : les requêtes fabriquées (requetes.py) sont faites avec les mots du nom du produit. Elles partagent
donc presque toujours des mots avec la fiche cherchée, ce qui avantage le TF-IDF (qui compare des mots).
Un vrai client écrit autrement : un synonyme (« mitigeur » pour « robinet »), son besoin (« pour couper le
courant »), un terme de métier (« fer HA12 »), de l'anglais (« light bulb »), ou un mot mal orthographié.

Jugement de pertinence : pour chaque requête, une règle (expression régulière sur le nom normalisé sans
accents, et parfois sur la catégorie) désigne TOUS les produits du catalogue qui y répondent. Les requêtes
qui ne trouvent aucun produit dans le catalogue utilisé sont écartées (et listées dans le rapport) : le jeu
s'adapte donc au catalogue du groupe 1 quand il arrivera. Mesures : précision@5 et @10 (part des k premiers
qui sont pertinents), succès@5 (au moins un pertinent dans les 5 premiers), nDCG@10, MRR@10.

Ce jeu reste petit et écrit par nous : c'est une vérification de bon sens, pas un remplaçant des vraies
requêtes des utilisateurs, que le service pourra journaliser.
"""

import re

from .normalisation import normaliser, sans_accents

# (requête, genre, règle sur le nom, règle sur la catégorie ou None)
REQUETES = [
    # --- synonymes et mots courants absents des fiches
    ("mitigeur", "synonyme", r"robinet|mitigeur|melangeur", None),
    ("chasse d'eau", "synonyme", r"chasse|reservoir|mecanisme", None),
    ("toilettes", "synonyme", r"\bwc\b|cuvette|toilette|chasse", None),
    ("vasque salle de bain", "synonyme", r"lavabo|vasque", None),
    ("lampe", "synonyme", r"ampoule|lampe|\bled\b|lustre|plafonnier|applique|reglette|spot|projecteur|hublot", None),
    ("fil électrique", "synonyme", r"cable|\bfils?\b|conducteur", None),
    ("frigo", "synonyme", r"refrigerateur|frigo|congelateur|frigidaire", None),
    ("machine à laver le linge", "synonyme", r"lave.?linge|machine a laver", None),
    ("prise murale", "synonyme", r"\bprises?\b", None),
    ("carrelage", "synonyme", r"carreau|carrelage|faience", None),
    ("faïence pour mur", "synonyme", r"carreau|faience", None),
    ("boulons", "synonyme", r"boulon|\bvis\b|ecrou|tige filetee", None),
    ("chevilles plastique", "synonyme", r"cheville", None),
    ("tôle pour toiture", "synonyme", r"\btoles?\b|bac|ondul", None),
    ("multiprise", "synonyme", r"multiprise|rallonge|bloc multi", None),
    ("pommeau de douche", "synonyme", r"douche|pommeau", None),
    ("vanne d'arrêt", "synonyme", r"vanne|robinet d.?arret|robinet a boisseau|\barret\b", None),
    ("plafonnier", "synonyme", r"plafonnier|lustre|luminaire|hublot|reglette", None),
    ("colle pour carreaux", "synonyme", r"colle|mortier", None),
    ("enduit de lissage", "synonyme", r"enduit|lissage", None),
    # --- le besoin, sans le nom du produit
    ("pour couper le courant en cas de court-circuit", "besoin", r"disjoncteur|differentiel|fusible|coupe.?circuit", None),
    ("pour éclairer une pièce", "besoin", r"ampoule|lampe|\bled\b|lustre|plafonnier|applique|reglette|spot|projecteur|hublot", None),
    ("réparer une fuite sur la terrasse", "besoin", r"etanch|bitume|mastic|membrane|hydrofuge|sika|silicone", r"etancheite"),
    ("raccorder deux tuyaux pvc", "besoin", r"raccord|manchon|coude|\bte\b|reduction|union|jonction|culotte", None),
    ("peindre un mur intérieur", "besoin", r"peinture|enduit|rouleau|pinceau", None),
    ("fixer une étagère au mur", "besoin", r"cheville|\bvis\b|crochet|fixation|tige filetee|equerre", None),
    ("se laver les mains", "besoin", r"lavabo|vasque|robinet|mitigeur|savon", None),
    ("garder les aliments au frais", "besoin", r"refrigerateur|congelateur|frigo", None),
    ("évacuer les eaux usées", "besoin", r"tuyau|tube|\bpvc\b|siphon|coude|culotte|regard", r"plomberie|sanitaire"),
    ("brancher plusieurs appareils", "besoin", r"multiprise|rallonge|\bprises?\b", None),
    ("protéger le toit de la pluie", "besoin", r"etanch|bitume|membrane|tole|toiture|gouttiere", None),
    ("nettoyer la maison", "besoin", r"aspirateur|balai|serpillere|seau|nettoy", None),
    ("chauffer l'eau de la douche", "besoin", r"chauffe.?eau|ballon|cumulus", None),
    ("ventiler une pièce", "besoin", r"ventilateur|ventilation|extracteur|climatiseur", None),
    # --- termes de métier
    ("fer à béton", "metier", r"\bfers?\b|tige|barre|\bha\s?\d", None),
    ("gaine électrique", "metier", r"gaine|icta|tube irl|conduit", None),
    ("tableau électrique", "metier", r"coffret|tableau|\bbox\b", None),
    ("différentiel 30 mA", "metier", r"differentiel", None),
    ("disjoncteur 2 pôles", "metier", r"disjoncteur", None),
    ("coude pvc 90 degrés", "metier", r"coude", None),
    ("té pvc", "metier", r"\bte\b", None),
    ("tuyau pvc évacuation", "metier", r"(tuyau|tube).*pvc|pvc.*(tuyau|tube)", None),
    ("câble 2,5 mm²", "metier", r"cable.*2\.5|2\.5.*cable|\b2\.5 mm2", None),
    ("hydrofuge", "metier", r"hydrofuge|etanch", None),
    ("collier de serrage", "metier", r"collier", None),
    ("siphon de sol", "metier", r"siphon|bonde", None),
    ("ppr 25", "metier", r"\bppr\b|polypropylene", None),
    ("ciment 42.5", "metier", r"ciment|\bcpj\b", None),
    # --- anglais (le catalogue est en français ; la page anglaise du site existe)
    ("water tap", "anglais", r"robinet|mitigeur|melangeur", None),
    ("light bulb", "anglais", r"ampoule|lampe", None),
    ("electric cable", "anglais", r"cable|\bfils?\b", None),
    ("circuit breaker", "anglais", r"disjoncteur|differentiel", None),
    ("wall tiles", "anglais", r"carreau|faience|carrelage", None),
    ("white paint", "anglais", r"peinture", None),
    ("toilet", "anglais", r"\bwc\b|cuvette|toilette", None),
    ("wash basin", "anglais", r"lavabo|vasque", None),
    ("kitchen sink", "anglais", r"evier", None),
    ("pvc pipe", "anglais", r"(tuyau|tube).*pvc|pvc.*(tuyau|tube)", None),
    ("fridge", "anglais", r"refrigerateur|congelateur|frigo", None),
    ("washing machine", "anglais", r"lave.?linge|machine a laver", None),
    ("vacuum cleaner", "anglais", r"aspirateur", None),
    ("power socket", "anglais", r"\bprises?\b", None),
    ("light switch", "anglais", r"interrupteur|va.et.vient|poussoir", None),
    ("screws", "anglais", r"\bvis\b", None),
    ("waterproofing", "anglais", r"etanch|hydrofuge|bitume|membrane", None),
    ("ceiling light", "anglais", r"plafonnier|lustre|luminaire|hublot|reglette", None),
    ("shower head", "anglais", r"douche|pommeau", None),
    ("cement", "anglais", r"ciment", None),
    ("roofing sheet", "anglais", r"\btoles?\b|bac|ondul", None),
    ("wardrobe", "anglais", r"armoire|penderie", None),
    ("chandelier", "anglais", r"lustre", None),
    ("extension cord", "anglais", r"rallonge|multiprise", None),
    ("pipe elbow", "anglais", r"coude", None),
    ("bucket", "anglais", r"\bseaux?\b", None),
    ("freezer", "anglais", r"congelateur", None),
    ("tile adhesive", "anglais", r"colle|mortier", None),
    # --- comme un client l'écrit vite (phonétique, abréviations, fautes fréquentes)
    ("robiné", "ecrit_client", r"robinet", None),
    ("disjonteur", "ecrit_client", r"disjoncteur", None),
    ("anpoule led", "ecrit_client", r"ampoule", None),
    ("cable 2.5", "ecrit_client", r"cable", None),
    ("frigidaire", "ecrit_client", r"refrigerateur|congelateur|frigo", None),
    ("lavabot", "ecrit_client", r"lavabo", None),
    ("peinture a eau blanche", "ecrit_client", r"peinture", None),
    ("interupteur double", "ecrit_client", r"interrupteur|intterupteur|va.et.vient", None),
    ("carreau 60 sur 60", "ecrit_client", r"carreau.*60x60|60x60", None),
    ("wc complet", "ecrit_client", r"\bwc\b|cuvette", None),
]

GENRES = {"synonyme": "synonymes, mots courants", "besoin": "le besoin, sans le nom",
          "metier": "termes de métier", "anglais": "anglais", "ecrit_client": "écrit vite par un client"}


def cle_nom(texte):
    return sans_accents(normaliser(texte or "").texte.lower())


def juger(produits):
    """
    Rend (gardees, ecartees) : gardees = [{"texte", "genre", "pertinents": set d'indices, "categories"}],
    ecartees = requêtes sans aucun produit pertinent dans ce catalogue.
    """
    noms = [cle_nom(p["nom_fr"]) for p in produits]
    cats = [sans_accents(str(p["categorie"]).lower()) for p in produits]
    gardees, ecartees = [], []
    for texte, genre, motif, motif_cat in REQUETES:
        rn = re.compile(motif) if motif else None
        rc = re.compile(motif_cat) if motif_cat else None
        pert = {i for i in range(len(produits))
                if (rn is None or rn.search(noms[i])) and (rc is None or rc.search(cats[i]))}
        if not pert:
            ecartees.append(texte)
            continue
        gardees.append({"texte": texte, "genre": genre, "pertinents": pert,
                        "categories": sorted({produits[i]["categorie"] for i in pert})})
    return gardees, ecartees


def recouvrement(requete, pertinents, produits):
    """Part des mots de la requête (3 lettres et plus) qui apparaissent dans le nom d'au moins un produit pertinent."""
    mots = [m for m in cle_nom(requete).split() if len(m) >= 3]
    if not mots:
        return 0.0
    vocab = set()
    for i in pertinents:
        vocab.update(cle_nom(produits[i]["nom_fr"]).split())
    return sum(m in vocab for m in mots) / len(mots)
