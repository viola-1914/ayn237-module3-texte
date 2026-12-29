"""
Étape du pipeline (module 3) : calculer les empreintes de textes de tous les produits.

    python pipeline/etape_empreintes_textes.py --config config/config.yaml

- Tous les réglages sont dans le fichier de configuration (catalogue, modèle, taille de lot, sortie).
- Relançable : si rien n'a changé (mêmes textes, même modèle), elle ne recalcule rien et le résultat est identique.
- Reprise : les empreintes sont écrites par paquets ; après une coupure, les paquets déjà faits sont gardés.
- Journal : chaque exécution écrit dans <sortie>/journal.log.

Sortie (pour le groupe 4, qui construit l'index) :
  empreintes_texte.npy   matrice float32 (produits × dimension), lignes de norme 1
  ids.json               l'identifiant du produit de chaque ligne, dans le même ordre
  manifeste.json         modèle, dimension, nombre, empreinte des textes, date, version
"""

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from ayn_texte import __version__  # noqa: E402
from ayn_texte.donnees import charger_catalogue, texte_document  # noqa: E402
from ayn_texte.encodeurs import MODELES, EncodeurHachage, EncodeurPhrases  # noqa: E402


def lire_config(chemin):
    import yaml
    return yaml.safe_load(Path(chemin).read_text(encoding="utf-8"))


def empreinte_texte(texte):
    return hashlib.sha256(texte.encode("utf-8")).hexdigest()


def creer_encodeur(nom, appareil, lot, faux):
    if faux:
        return EncodeurHachage(64), "hachage (test)"
    m = MODELES.get(nom, {"nom": nom})
    if m.get("type") == "tfidf":
        raise SystemExit("Le TF-IDF ne donne pas d'empreinte dense pour l'index : choisir un modèle de phrases.")
    enc = EncodeurPhrases(m["nom"], m.get("requete", ""), m.get("document", ""), appareil, lot)
    return enc, m["nom"]


def main(argv=None):
    a = argparse.ArgumentParser(description="Étape du pipeline : empreintes de textes (module 3)")
    a.add_argument("--config", default=str(RACINE / "config" / "config.yaml"))
    a.add_argument("--force", action="store_true", help="tout recalculer")
    a.add_argument("--faux-encodeur", action="store_true", help="pour les tests : pas de téléchargement")
    args = a.parse_args(argv)

    cfg = lire_config(args.config)
    base = Path(args.config).resolve().parent.parent
    sortie = (base / cfg["sortie"]).resolve()
    paquets = sortie / "paquets"
    paquets.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(sortie / "journal.log", encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)], force=True)
    log = logging.getLogger("empreintes_texte")
    debut = time.time()

    produits, fichier = charger_catalogue(base / cfg["catalogue"]["chemin"], cfg["catalogue"].get("source", "auto"))
    langues = tuple(cfg.get("langues", ["fr", "en"]))
    textes = [texte_document(p, langues, cfg.get("longueur_max", 300)) for p in produits]
    ids = [p["id"] for p in produits]
    cle_textes = hashlib.sha256("\n".join(map(str, ids)).encode() + "\n".join(textes).encode()).hexdigest()
    modele_demande = "hachage (test)" if args.faux_encodeur else MODELES.get(cfg["modele_texte"], {}).get("nom", cfg["modele_texte"])
    log.info("catalogue %s : %d produits ; modèle %s", fichier, len(produits), modele_demande)

    manifeste = sortie / "manifeste.json"
    if manifeste.exists() and not args.force:
        ancien = json.loads(manifeste.read_text(encoding="utf-8"))
        if ancien.get("cle_textes") == cle_textes and ancien.get("modele") == modele_demande \
                and (sortie / "empreintes_texte.npy").exists():
            log.info("rien n'a changé depuis le %s : empreintes déjà à jour", ancien.get("date"))
            return 0

    taille = int(cfg.get("paquet", 256))
    encodeur, modele = None, modele_demande
    morceaux = []
    for n, i in enumerate(range(0, len(textes), taille)):
        bloc_textes, bloc_ids = textes[i:i + taille], ids[i:i + taille]
        cles = [empreinte_texte(modele + "\n" + t) for t in bloc_textes]
        f = paquets / f"paquet_{n:05d}.npz"
        if f.exists() and not args.force:
            z = np.load(f, allow_pickle=False)
            if list(z["cles"]) == cles:
                morceaux.append(z["vecteurs"])
                log.info("paquet %d déjà fait (%d textes) : gardé", n, len(bloc_textes))
                continue
        if encodeur is None:
            encodeur, modele = creer_encodeur(cfg["modele_texte"], cfg.get("appareil"), int(cfg.get("lot", 64)),
                                              args.faux_encodeur)
        t0 = time.time()
        v = np.asarray(encodeur.encoder(bloc_textes, "document"), dtype="float32")
        np.savez(f, vecteurs=v, cles=np.array(cles))
        morceaux.append(v)
        log.info("paquet %d calculé : %d textes en %.1f s", n, len(bloc_textes), time.time() - t0)

    V = np.vstack(morceaux) if morceaux else np.zeros((0, 1), dtype="float32")
    normes = np.linalg.norm(V, axis=1)
    if len(V) and not np.allclose(normes, 1, atol=1e-3):
        raise SystemExit("Des empreintes ne sont pas de norme 1 : arrêt")
    np.save(sortie / "empreintes_texte.npy", V)
    (sortie / "ids.json").write_text(json.dumps(ids, ensure_ascii=False), encoding="utf-8")
    info = {"modele": modele, "dimension": int(V.shape[1]), "produits": len(ids), "normalisees": True,
            "langues": list(langues), "catalogue": str(fichier), "cle_textes": cle_textes,
            "sha256_empreintes": hashlib.sha256((sortie / "empreintes_texte.npy").read_bytes()).hexdigest(),
            "date": time.strftime("%Y-%m-%d %H:%M:%S"), "version_module3": __version__}
    manifeste.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    # les paquets qui ne servent plus (catalogue plus court) sont retirés
    for f in paquets.glob("paquet_*.npz"):
        if int(f.stem.split("_")[1]) >= len(morceaux):
            f.unlink()
    log.info("terminé : %d empreintes de dimension %d en %.1f s → %s", len(ids), V.shape[1], time.time() - debut, sortie)
    return 0


if __name__ == "__main__":
    sys.exit(main())
