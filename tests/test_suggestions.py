import pytest

from ayn_texte.suggestions import Alphabet, Prefixe, cas_de_test, decouper_contexte, en_probabilites, evaluer_methode

CORPUS = ["robinet de lavabo", "robinet mitigeur", "robinet de cuisine", "tuyau pvc 110", "tuyau pvc 32",
          "câble électrique 2.5 mm2", "câble souple", "carreau 60x60", "carreau 45x45"] * 3


def test_decouper_contexte():
    assert decouper_contexte("robinet de lav") == ("robinet de", "lav")
    assert decouper_contexte("robinet ") == ("robinet", "")
    assert decouper_contexte("Câble 2,5mm") == ("câble 2.5", "mm")


def test_prefixe_et_bigramme():
    p = Prefixe(CORPUS)
    assert p.suggerer("rob")[0][0] == "robinet"
    b = Prefixe(CORPUS, bigramme=True)
    assert [w for w, _ in b.suggerer("tuyau ")][0] == "pvc"          # le mot suivant le plus fréquent
    assert abs(sum(s for _, s in b.suggerer("ca")) - 1) < 1e-6


def test_evaluation():
    cas = cas_de_test(["robinet de lavabo"])
    assert ("robinet de l", "lavabo", 1) in cas
    p = Prefixe(CORPUS, bigramme=True)
    m = evaluer_methode(lambda q, k: [w for w, _ in p.suggerer(q, k)], cas)
    assert 0 <= m["exactitude@1"] <= m["exactitude@5"] <= 1


def test_lstm_apprend_et_se_recharge(tmp_path):
    torch = pytest.importorskip("torch")
    from ayn_texte.suggestions import SuggesteurLSTM
    s = SuggesteurLSTM(Alphabet(CORPUS), {"dim": 16, "caches": 32, "couches": 1, "abandon": 0.0})
    s.entrainer(CORPUS, CORPUS[:5], epoques=30, lr=1e-2, lot=8, patience=30)
    assert s.meilleur_bpc_val < 2.5                                  # il a appris quelque chose
    s.sauver(tmp_path / "lstm.pt")
    s2 = SuggesteurLSTM.charger(tmp_path / "lstm.pt")
    assert [w for w, _ in s2.generer("robinet de l", 3)]
    classes = s2.reclasser("robinet de l", [("lavabo", 0), ("lampe", 0)], 2)
    assert classes[0][0] == "lavabo"
    assert torch is not None


def test_probabilites():
    p = en_probabilites([("a", -1.0), ("b", -2.0)])
    assert p[0][1] > p[1][1] and abs(p[0][1] + p[1][1] - 1) < 1e-9
