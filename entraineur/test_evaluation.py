"""La mesure doit juger un modèle comme l'appareil, et le rapport dire ce qu'elle
a mesuré (python3 entraineur/test_evaluation.py). Il ne faut que numpy.

Deux défauts trouvés le 2026-12-23 : le son était lissé deux fois (les fausses
détections étaient sous-comptées), et le rapport imprimait le taux de RATÉS
sous le titre « entendues ». Un troisième le 2026-12-24 : un clip court était
mesuré sans rien après lui, et le modèle n'avait pas le temps de répondre.
"""

import importlib.util
import json
import sys
import tempfile
import types
import unittest
from collections import deque
from pathlib import Path
from unittest import mock

import numpy as np

ICI = Path(__file__).resolve().parent

def faux_pymicro(outputs):
    """pymicro_wakeword réduit à l'essentiel : la probabilité qu'il rend est
    DÉJÀ la moyenne des sliding_window_size dernières sorties."""
    class Model:
        output_scale, output_zero_point = 1 / 256, 0

        def __init__(self, window):
            self.sliding_window_size = window
            self._probabilities = deque(maxlen=window)
            self._features = []

        @classmethod
        def from_config(cls, path):
            return cls(json.loads(Path(path).read_text())["micro"]["sliding_window_size"])

        def reset(self):
            self._probabilities.clear()

        def process_streaming_prob(self, output):
            self._probabilities.append(output / 256)
            if len(self._probabilities) < self.sliding_window_size:
                return 0.0
            return sum(self._probabilities) / len(self._probabilities)

    class Features:
        def process_streaming(self, pcm):
            return iter(outputs)

    m = types.ModuleType("pymicro_wakeword")
    m.MicroWakeWord, m.MicroWakeWordFeatures = Model, Features
    return m


def charger():
    spec = importlib.util.spec_from_file_location("entrainer_sous_test", ICI / "entrainer.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class SortiesBrutes(unittest.TestCase):
    # Cinq sorties fortes : exactement une fenêtre de 5 pleine.
    POINTE = [0] * 20 + [255] * 5 + [0] * 20

    def ecouter(self, fenetre):
        e = charger()
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(sys.modules, {"pymicro_wakeword": faux_pymicro(self.POINTE)}):
            j = Path(d) / "m.json"
            j.write_text(json.dumps({"micro": {"sliding_window_size": fenetre}}))
            return e, e.Ecouteur(j).octets(np.zeros(16000))

    def test_sorties_non_lissees_quelle_que_soit_la_fenetre(self):
        for fenetre in (1, 5, 10):
            with self.subTest(fenetre=fenetre):
                self.assertEqual(self.ecouter(fenetre)[1].tolist(), self.POINTE)

    def test_une_pointe_breve_declenche_comme_sur_l_appareil(self):
        e, octets = self.ecouter(5)
        comptes = e.compter_par_cran(e.sommes(octets, 5), 5)
        self.assertEqual(int(comptes[-1]), 1)  # même au cran le plus strict, 254


def pymicro_en_retard(trames_du_clip):
    """Un modèle qui répond comme les vrais : cinq sorties fortes qui commencent
    90 ms APRÈS la fin du clip. Il ne les rend que si le son dure assez."""
    faux = faux_pymicro([])

    class Features:
        def process_streaming(self, pcm):
            n = len(pcm) // 2 // 480  # une sortie par 30 ms
            return iter([255 if trames_du_clip + 3 <= k < trames_du_clip + 8 else 0 for k in range(n)])

    faux.MicroWakeWordFeatures = Features
    return faux


class SilenceApresLeClip(unittest.TestCase):
    def test_un_mot_entendu_juste_apres_la_fin_du_clip_compte(self):
        e = charger()
        clip = np.zeros(20 * 480)  # 0,6 s
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(sys.modules, {"pymicro_wakeword": pymicro_en_retard(20)}), \
                mock.patch.object(e, "lire_audio", lambda p: clip):
            j = Path(d) / "m.json"
            j.write_text(json.dumps({"micro": {"sliding_window_size": 5}}))
            m = e.mesurer(j, {"positifs": {"synthèse piper": ["a.wav"]}, "proches": ["b.wav"], "long": {}}, (5,))
        self.assertEqual(m["positifs"]["synthèse piper"]["5"], [255 * 5])
        self.assertEqual(m["proches"]["5"], [255 * 5])  # une phrase proche est jugée pareil


class Familles(unittest.TestCase):
    def test_une_ligne_par_famille_de_voix(self):
        e = charger()
        synth = {"positif": [], "negatif": [], "familles": {"piper mls": [f"/c/{i}.wav" for i in range(200)], "google": [f"/c/g{i}.wav" for i in range(200)]}}
        _, test = e.jeux_eval(synth, {"validation": [], "test": []})
        self.assertEqual(sorted(test["positifs"]), ["synthèse google", "synthèse piper mls"])
        self.assertTrue(all(e.cote(p) == "test" for v in test["positifs"].values() for p in v))

    def test_une_famille_sourde_ne_se_cache_pas_dans_la_moyenne(self):
        e = charger()
        # 300 clips entendus d'une famille, 0 sur 300 de l'autre : 50 % en moyenne.
        m = {"fenetres": [5], "positifs": {"synthèse piper mls": {"5": [1275] * 300}, "synthèse google": {"5": [0] * 300}},
             "proches": {"5": []}, "long": {"parole_fr": {"heures": 10.0, "comptes": {"5": [0] * len(e.CRANS)}}}}
        r = e.meilleur_par_fenetre(m, 0.5)[0]
        self.assertAlmostEqual(r["entendus_synthese"], 0.5)
        self.assertEqual(r["entendus_reels"], 0.0)  # aucune vraie voix ici : jamais comptées comme telles


class Rapport(unittest.TestCase):
    def rapport(self, rates):
        e = charger()
        seuils = {"fenetre": 10, "principal": 239, "heures": 31.0, "prouve": True, "heures_pour_prouver": 6.0}
        neuf = {"rates": {"synthèse": rates}, "fa_h": 0.39, "longs": {"parole_fr": (12, 31.0)}, "proches": (3, 133)}
        synth = {"moteur": "piper", "voix": 126, "positif": [], "negatif": []}
        return e.rapport_public_md("m", {"phrase": "Hé Cumulus"}, "v", synth, {}, seuils, neuf, 1.0, [])

    def test_le_taux_entendu_n_est_pas_le_taux_de_rates(self):
        self.assertIn("gardées de côté, entendues | 12 % (37/300) |", self.rapport((263, 300)))
        self.assertIn("gardées de côté, entendues | 88 % (263/300) |", self.rapport((37, 300)))

    def test_le_rapport_nomme_la_famille_que_le_modele_n_entend_pas(self):
        e = charger()
        seuils = {"fenetre": 5, "principal": 254, "heures": 31.0, "prouve": True, "heures_pour_prouver": 6.0}
        neuf = {"rates": {"synthèse piper mls": (30, 300), "synthèse google": (300, 300)}, "fa_h": 0.4, "longs": {}, "proches": (0, 1)}
        texte = e.rapport_public_md("m", {"phrase": "x"}, "v", {"moteur": "piper", "voix": 1, "positif": [], "negatif": []}, {}, seuils, neuf, 1.0, [])
        self.assertIn("entendues : piper mls | 90 % (270/300) |", texte)
        self.assertIn("entendues : google | 0 % (0/300) |", texte)
        self.assertIn("rate plus de la moitié des voix gardées de côté** (google 300/300)", texte)

    def test_un_modele_sourd_est_denonce(self):
        self.assertIn("rate plus de la moitié", self.rapport((263, 300)))
        self.assertNotIn("rate plus de la moitié", self.rapport((37, 300)))


if __name__ == "__main__":
    unittest.main()
