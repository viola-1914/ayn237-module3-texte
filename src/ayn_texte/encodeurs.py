"""
Les encodeurs comparés : deux bases TF-IDF (mots, caractères) et des modèles de phrases multilingues.
Chaque encodeur a la même interface :
    enc.ajuster(documents)                    (TF-IDF seulement : apprend le vocabulaire)
    enc.encoder(textes, role="requete"|"document")  → matrice (n, d), lignes de norme 1
"""

import hashlib
import time

import numpy as np

from .normalisation import normaliser, sans_accents

# Les modèles à comparer, avec leurs préfixes (e5 veut « query: » pour une requête, « passage: » pour un document)
MODELES = {
    "tfidf-mots": {"type": "tfidf", "analyseur": "word", "ngrammes": (1, 2)},
    "tfidf-caracteres": {"type": "tfidf", "analyseur": "char_wb", "ngrammes": (2, 5)},
    "clip-multilingue": {"type": "st", "nom": "sentence-transformers/clip-ViT-B-32-multilingual-v1"},
    "paraphrase-minilm": {"type": "st", "nom": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"},
    "paraphrase-mpnet": {"type": "st", "nom": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"},
    "labse": {"type": "st", "nom": "sentence-transformers/LaBSE"},
    "e5-small": {"type": "st", "nom": "intfloat/multilingual-e5-small", "requete": "query: ", "document": "passage: "},
    "e5-base": {"type": "st", "nom": "intfloat/multilingual-e5-base", "requete": "query: ", "document": "passage: "},
    "e5-large": {"type": "st", "nom": "intfloat/multilingual-e5-large", "requete": "query: ", "document": "passage: "},
}


def preparer(texte):
    """Ce que voient tous les encodeurs : le texte normalisé (unités, dimensions, minuscules)."""
    return normaliser(texte).texte


def brut(texte):
    """Sans normalisation (pour mesurer ce qu'elle apporte) : seulement les minuscules."""
    return texte.lower()


class EncodeurTFIDF:
    def __init__(self, analyseur="word", ngrammes=(1, 2)):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.pretraitement = preparer
        self.vec = TfidfVectorizer(analyzer=analyseur, ngram_range=ngrammes, sublinear_tf=True, min_df=1,
                                   preprocessor=lambda t: sans_accents(self.pretraitement(t)))
        self.dimension = None

    def ajuster(self, documents):
        self.vec.fit(documents)
        self.dimension = len(self.vec.vocabulary_)
        return self

    def encoder(self, textes, role="requete"):
        return self.vec.transform(textes)                 # matrice creuse, lignes de norme 1


class EncodeurPhrases:
    def __init__(self, nom, requete="", document="", appareil=None, lot=64):
        from sentence_transformers import SentenceTransformer
        self.nom, self.prefixes, self.lot = nom, {"requete": requete, "document": document}, lot
        self.pretraitement = preparer
        self.modele = SentenceTransformer(nom, device=appareil)
        f = getattr(self.modele, "get_embedding_dimension", None) or getattr(self.modele, "get_sentence_embedding_dimension", None)
        self.dimension = (f() if f else None) or len(self.encoder(["test"])[0])

    def ajuster(self, documents):
        return self

    def encoder(self, textes, role="requete"):
        p = self.prefixes[role]
        return self.modele.encode([p + self.pretraitement(t) for t in textes], batch_size=self.lot,
                                  normalize_embeddings=True, convert_to_numpy=True,
                                  show_progress_bar=False).astype("float32")


class EncodeurHachage:
    """Faux encodeur pour les tests : un vecteur pseudo-aléatoire par mot, moyenné (aucun téléchargement)."""

    def __init__(self, dimension=64):
        self.dimension, self.nom = dimension, "hachage"
        self.pretraitement = preparer

    def ajuster(self, documents):
        return self

    def encoder(self, textes, role="requete"):
        sortie = np.zeros((len(textes), self.dimension), dtype="float32")
        for i, t in enumerate(textes):
            for m in sans_accents(self.pretraitement(t)).split():
                g = int.from_bytes(hashlib.md5(m.encode()).digest()[:8], "little")
                sortie[i] += np.random.default_rng(g).standard_normal(self.dimension)
            n = np.linalg.norm(sortie[i])
            sortie[i] = sortie[i] / n if n else sortie[i]
        return sortie


def creer_encodeur(cle, appareil=None):
    m = MODELES[cle]
    if m["type"] == "tfidf":
        return EncodeurTFIDF(m["analyseur"], m["ngrammes"])
    return EncodeurPhrases(m["nom"], m.get("requete", ""), m.get("document", ""), appareil)


def latence_ms(encodeur, requetes, repetitions=50):
    """Temps moyen pour encoder UNE requête (comme dans le service), en millisecondes."""
    encodeur.encoder(requetes[:2])                        # échauffement
    debut = time.perf_counter()
    for i in range(repetitions):
        encodeur.encoder([requetes[i % len(requetes)]])
    return (time.perf_counter() - debut) / repetitions * 1000
