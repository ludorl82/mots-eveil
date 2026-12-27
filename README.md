# mots-eveil

Un entraîneur de **mots d'éveil** pour [microWakeWord](https://github.com/kahrendt/microWakeWord)
(le moteur des Voice PE d'ESPHome et de Home Assistant), qui n'utilise **que des
voix de synthèse libres et des données libres**. Tu donnes une phrase
(« Hé Cumulus »), il rend un modèle `.tflite`, son manifeste `.json`, le bout de
YAML ESPHome et un rapport qui dit, chiffres à l'appui, **ce qui est mesuré et
surtout ce qui ne l'est pas**.

> **État : public.** Code sous licence **MIT** (voir plus bas). Deux points de
> licence des données restent à confirmer (échos MIT, MUSAN `music`) : voir « Sources de données ».

## Ce que ça fait

1. **Préchargement** (une fois, dans `EVEIL_CACHE`) : échos de pièce, parole
   française lue, bruits et musique libres.
2. **Synthèse** de la phrase (plusieurs graphies et prises) par
   [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS), qui imite 37 voix
   françaises libres à partir d'un court extrait de chacune, et par une voix de
   [Piper](https://github.com/OHF-Voice/piper1-gpl) ; plus des phrases « qui ne
   sont pas le mot » dites par les mêmes voix, pour que le modèle n'apprenne
   pas « la voix de synthèse » au lieu du mot. Une prise où le mot dure trop
   longtemps est écartée et comptée dans le rapport. Sur un processeur, sans
   carte, compter 10 secondes par clip : une nuit pour un mot neuf.
3. **Spectrogrammes** microWakeWord avec bruit et écho.
4. **Entraînement** sur une carte NVIDIA (2 variantes, la meilleure sur la
   *sélection* est livrée, jamais jugée sur le test).
5. **Évaluation** par `pymicro-wakeword` sur le son brut, comme l'appareil le
   fait : le seuil est un *cran* (`int(p × 255)`) comparé à la somme des N
   dernières sorties. Fausses détections par heure sur de la parole française
   et des bruits jamais entendus à l'entraînement ; le seuil et les trois
   sensibilités du Voice PE sont choisis par la cible (0,5 fausse détection par
   heure par défaut, prouvée par `(n + 3) / heures`).
6. **Livraison** dans `EVEIL_DONNEES/modeles/<mot>/<version>/` : `<mot>.tflite`,
   `<mot>.json`, `voice-pe.yaml`, `rapport.md`, `rapport.json`.

## Utilisation

```bash
./installer.sh                      # venv + microWakeWord au commit épinglé
mkdir -p donnees/mots/cumulus
cat > donnees/mots/cumulus/fiche.json <<'JSON'
{"phrase": "Hé Cumulus",
 "variantes": ["Hey Cumulus", "Eh Cumulus"],
 "negatifs_proches": ["Cumulus", "Hé Cumul", "Hé Romulus", "Hé plus", "Un cumulus"],
 "cible_fausses_detections_h": 0.5}
JSON
EVEIL_DONNEES=./donnees EVEIL_CACHE=./cache EVEIL_MOT=cumulus \
  venv-eveil/bin/python -u entraineur/entrainer.py          # --essai pour une petite chaîne de test
```

Il faut TensorFlow 2.21 (l'image `tensorflow/tensorflow:2.21.0-gpu` convient),
une carte NVIDIA avec ~4 Go libres (`EVEIL_GPU` force la carte), ~100 Go de
cache et plusieurs heures. `--sans-gpu` existe, mais est très lent.

Variables : `EVEIL_DONNEES`, `EVEIL_CACHE`, `EVEIL_MOT`, `EVEIL_GPU`,
`EVEIL_TF_MEMOIRE_MIO`, `EVEIL_GARDER_TRAVAIL=1` (débogage).

## La garde

L'entraîneur refuse de démarrer si son dossier de données contient `prises/`,
`ambiance/`, `reveils/` ou `repas/` : ces noms sont ceux d'un entraîneur
*privé* (vraies voix, ambiance d'une maison) dont celui-ci est la version
publique. Trois protections indépendantes : la garde (`garde_public`, appelée
au début de `main` et d'`entrainer_mot`), l'absence de tout chemin qui lise ces
dossiers, et `entraineur/test_public.py` (CI `garde`).

## Sources de données et voix libres

| Source | Rôle | Licence |
|---|---|---|
| [MUSAN](https://www.openslr.org/17/) (`noise`, `music`) | bruits et musique de fond | CC BY 4.0 |
| [Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) 0.6B | moteur de synthèse qui imite une voix | Apache 2.0 (modèle et code ; outil lancé dans un venv à part) |
| [CML-TTS](https://huggingface.co/datasets/ylacombe/cml-tts) français, extraits publiés par [Kyutai](https://huggingface.co/kyutai/tts-voices) | 35 voix imitées (lecteurs de LibriVox) | CC BY 4.0 |
| [Catalogue de voix de Trelis](https://huggingface.co/Trelis/streaming-text-to-speech-1) | 2 voix imitées : français du Québec et de France | Apache 2.0 |
| [Piper](https://github.com/OHF-Voice/piper1-gpl) voix `fr_FR-siwis-medium` (1 locuteur) | voix de synthèse | CC BY 4.0 (données SIWIS) ; Piper lui-même : GPL-3.0 (outil lancé dans un venv à part, pas le modèle) |
| [Multilingual LibriSpeech](https://huggingface.co/datasets/facebook/multilingual_librispeech) français | parole française lue (apprentissage et mesure) | CC BY 4.0 |
| [Mozilla Common Voice 17](https://commonvoice.mozilla.org/) français (miroir Hugging Face) | parole de milliers de locuteurs, dont québécois | CC0 1.0 |
| [FLEURS](https://huggingface.co/datasets/google/fleurs) `fr_fr` | parole française lue | CC BY 4.0 |
| [DEMAND](https://zenodo.org/records/1227121) | bruits de pièces et d'extérieur | CC BY 4.0 |
| [MIT IR Survey](https://huggingface.co/datasets/davidscripka/MIT_environmental_impulse_responses) | échos de pièce | **À CONFIRMER** : la fiche Hugging Face dit « unknown » et la page du MIT n'en dit rien ; CC BY 4.0 annoncé ailleurs, non vérifié |

Encore à vérifier : la licence des échos MIT, et le fait que la partie `music`
de MUSAN ne mélange pas des licences incompatibles. Ce dépôt ne contient aucun
fichier de ces jeux : il les télécharge à l'exécution depuis leur source.

**Les voix imitées** sont seulement des voix publiées pour servir à la synthèse,
sous licence libre, téléchargées à une révision fixée. N'y ajoutez jamais la
voix de quelqu'un sans son accord.

## Données écartées, et pourquoi

| Donnée | Pourquoi elle n'y est pas |
|---|---|
| Négatifs « officiels » de microWakeWord | Fiche Hugging Face `cc-by-nc-4.0` (non commercial), bâtis sur CHiME6, FMA, FSD50K et WHAM : un modèle distribué n'en dérive pas |
| AudioSet | Audio YouTube : pas redistribuable ; seules les étiquettes sont CC BY |
| FMA (Free Music Archive, `fma_xsmall`) | Licences variées, dont NC |
| Vraies voix, ambiance de maison, réveils d'appareil | Privées : elles n'entrent jamais ici (la garde) |
| Voix Google Cloud TTS fr-CA | Disponibles en **option** seulement (`EVEIL_GOOGLE_CLE` **et** `EVEIL_PUBLIC_GOOGLE=1`) : les conditions de Google ne sont pas tranchées pour un modèle distribué ; le rapport le dit quand elles servent |

## Ce que les essais ont donné

**Aucun des modèles d'essai n'est utilisable tel quel**, le quatrième s'en
approche (plus bas). Trois premiers essais sur
le même mot « Hé Cumulus », remesurés le 2026-12-24 avec l'évaluation corrigée,
sur le même jeu de test : 31 h de son long, et jusqu'à 300 prises gardées de
côté par famille de voix.

| | Essai 1 | Essai 2 (plus de négatifs libres) | Essai 3 (essai 2 + Google fr-CA) |
|---|---|---|---|
| Entendues, voix Piper `mls` (300) | 87 % | 45 % | 46 % |
| Entendues, voix Piper `siwis` (30) | 97 % | 17 % | 100 % |
| Entendues, voix Google fr-CA (300) | 34 % | **0 %** | 99 % |
| Fausses détections / h (son long libre) | 7,77 | 0,71 | 1,45 |
| dont Common Voice (milliers de locuteurs) | 14,75 | 1,25 | 2,62 |
| Phrases proches qui déclenchent | 84/192 | 11/192 | 18/192 |
| Cible 0,5 / h | non | non | non |

Ce qu'on en retient :

- **La voix Piper `mls` dit mal un texte court.** « Hé Cumulus » y dure 2,2 s en
  médiane, contre 0,8 s pour `siwis` et pour les voix Google, et la durée varie
  de 1,4 s chez un même locuteur. Elle fournit 5 700 des 5 760 exemples du mot
  de la recette libre. L'essai 2, entraîné sur elle seule, n'entend aucune des
  voix Google : il a appris cette voix, pas le mot.
- **L'essai 3 entend presque toutes les voix propres**, mais il a besoin des
  voix Google, qui restent une option, et il dépasse la cible.
- **L'essai 1 réagit à presque tout** : près d'une phrase proche sur deux.

### Essai 4 : les voix de Qwen3-TTS à la place de Piper `mls` (2026-12-26)

Même mot, même recette libre que l'essai 2, mais les exemples du mot viennent
de Qwen3-TTS (37 voix imitées) et de Piper `siwis` : 4 341 prises, dont 234
autres ont été écartées parce que le mot y durait trop longtemps.

| | Essai 2 | Essai 4 |
|---|---|---|
| Entendues, voix Google fr-CA, jamais entendues à l'entraînement | 0 % (sur 300) | **92 %** (2 851 sur 3 105) |
| Entendues, voix Qwen3 gardées de côté | sans objet | 99 % (341 sur 345) |
| Entendues, voix Piper `siwis` (30) | 17 % | 100 % |
| Fausses détections / h (31 h de son long libre) | 0,71 | 0,55 |
| Phrases proches qui déclenchent, voix Google | 11/192 | 27/225 |
| Phrases proches qui déclenchent, ses propres voix | sans objet | 9/29 |
| Cible 0,5 / h | non | non, de peu |

- **Le modèle a appris le mot, plus une voix** : il entend 92 % d'une famille
  de voix qu'il n'a jamais entendue, sans aucune voix Google à l'entraînement.
- **La cible est manquée de peu**, et une phrase proche sur trois déclenche
  avec ses propres voix. Ce modèle n'est pas à installer tel quel non plus.
- Les deux colonnes ne sont pas mesurées sur les mêmes clips Google : 300 pour
  l'essai 2, tous ceux du cache pour l'essai 4.

Le rapport : [`rapports/rapport-essai4-qwen3-cumulus-2026-12-26.md`](rapports/rapport-essai4-qwen3-cumulus-2026-12-26.md).
Synthétiser les 5 700 clips a pris une vingtaine d'heures de processeur sur
six cœurs ; l'entraînement, 78 minutes sur une carte de 8 Go.

### Corrections du 2026-12-23 et du 2026-12-24

Ce README a annoncé 88 % de voix entendues et une cible tenue à l'essai 2, puis
17 %. Les deux étaient faux, pour trois raisons, corrigées et testées depuis
(`entraineur/test_evaluation.py`) :

- le rapport imprimait le taux de **ratés** sous le titre « entendues » ;
- l'évaluation lissait les sorties du modèle deux fois, alors que l'appareil ne
  le fait qu'une : les fausses détections étaient sous-comptées ;
- un clip était mesuré sans rien après lui. Le modèle répond de 0,1 à 0,3 s
  après la fin du mot, et le clip finit avant : un mot entendu passait pour
  raté. La mesure ajoute maintenant une seconde de silence, et donne une ligne
  par famille de voix plutôt qu'un total qui les confond.

Même corrigés, ces chiffres sont optimistes : **aucune vraie voix du mot** n'est
dans l'entraînement ni dans la mesure, **aucune ambiance de maison** ni micro
réel, et une seule des voix libres est québécoise.

## Licence

Le code est sous licence **MIT** (fichier [`LICENSE`](LICENSE)). Les données et
les voix gardent leurs propres licences (tableau ci-dessus), et un modèle produit
en hérite : le rapport de chaque entraînement les liste. Piper (GPL-3.0) et
Qwen3-TTS (Apache 2.0) sont des outils lancés chacun dans un venv à part, pas
liés au code de ce dépôt.
