import pytest

from ayn_texte.normalisation import Correcteur, distance, normaliser


@pytest.mark.parametrize("avant,apres", [
    ("Carreau 60 X 60cm", "carreau 60x60 cm"),
    ("carreau 60*60", "carreau 60x60"),
    ("carreau 60 par 60", "carreau 60x60"),
    ("lavabo 60×45×20", "lavabo 60x45x20"),
    ("cable 2,5mm²", "cable 2.5 mm2"),
    ("Câble 2.5 mm2", "câble 2.5 mm2"),
    ("Sac de 50kgs", "sac de 50 kg"),
    ("ciment 50 kilos", "ciment 50 kg"),
    ("Peinture 20 LITRES", "peinture 20 l"),
    ("ampoule 9W 220V", "ampoule 9 w 220 v"),
    ("robinet 1/2''", "robinet 1/2 pouce"),
    ("fer 8mm", "fer 8 mm"),
])
def test_unites_et_dimensions(avant, apres):
    assert normaliser(avant).texte == apres


def test_rien_a_changer():
    r = normaliser("robinet de lavabo")
    assert r.texte == "robinet de lavabo"
    assert r.corrections == []


def test_distance():
    assert distance("robinet", "robinet") == 0
    assert distance("robnet", "robinet") == 1
    assert distance("disjoncteru", "disjoncteur") == 1     # inversion de deux lettres
    assert distance("abc", "xyzuvw") == 3


def test_correcteur():
    c = Correcteur(["Robinet de lavabo", "Disjoncteur différentiel", "Peinture blanche", "Carreau 60x60"])
    assert normaliser("robinnet", c).texte == "robinet"
    assert normaliser("disjoncteru", c).texte == "disjoncteur"
    assert normaliser("differentiel", c).texte == "differentiel"       # connu sans les accents : on ne touche pas
    assert normaliser("xylophone", c).texte == "xylophone"             # inconnu et loin de tout : on ne touche pas
    r = normaliser("pienture", c)
    assert r.texte == "peinture" and r.corrections[-1].type == "orthographe"
