import json
import shutil
import sqlite3
import sys
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "pipeline"))
import etape_empreintes_textes as etape  # noqa: E402


def faux_depot(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "donnees").mkdir()
    with sqlite3.connect(tmp_path / "donnees" / "produits.db") as c:
        c.executescript("""CREATE TABLE categories (id INTEGER PRIMARY KEY, nom TEXT, nb_produits INTEGER);
            CREATE TABLE produits (id INTEGER PRIMARY KEY, nom TEXT, description TEXT, categorie_id INTEGER,
                                   garde INTEGER, split TEXT);
            INSERT INTO categories VALUES (1, 'Plomberie', 3);""")
        c.executemany("INSERT INTO produits VALUES (?,?,?,1,1,'train')",
                      [(i, f"Tuyau PVC {i * 10}", f"tuyau de {i} m") for i in range(1, 8)])
    (tmp_path / "config" / "config.yaml").write_text(
        "catalogue: {source: auto, chemin: donnees}\nmodele_texte: e5-base\nlangues: [fr, en]\n"
        "paquet: 3\nsortie: sorties/empreintes_texte\n", encoding="utf-8")
    return tmp_path / "config" / "config.yaml"


def test_etape_relancable_et_reprise(tmp_path):
    cfg = faux_depot(tmp_path)
    sortie = tmp_path / "sorties" / "empreintes_texte"
    assert etape.main(["--config", str(cfg), "--faux-encodeur"]) == 0
    V = np.load(sortie / "empreintes_texte.npy")
    ids = json.loads((sortie / "ids.json").read_text())
    assert V.shape[0] == len(ids) == 7 and np.allclose(np.linalg.norm(V, axis=1), 1, atol=1e-4)
    manifeste = json.loads((sortie / "manifeste.json").read_text())
    # 2e exécution : rien ne change
    assert etape.main(["--config", str(cfg), "--faux-encodeur"]) == 0
    assert json.loads((sortie / "manifeste.json").read_text())["date"] == manifeste["date"]
    # coupure simulée : on perd le résultat et un paquet ; la reprise garde les autres et redonne la même chose
    (sortie / "manifeste.json").unlink()
    (sortie / "paquets" / "paquet_00001.npz").unlink()
    assert etape.main(["--config", str(cfg), "--faux-encodeur"]) == 0
    assert np.allclose(np.load(sortie / "empreintes_texte.npy"), V)
    assert "déjà fait" in (sortie / "journal.log").read_text(encoding="utf-8")
    shutil.rmtree(tmp_path / "sorties")
