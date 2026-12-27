# Hé Cumulus — modèle de mot d'éveil, entraînement 20261227-0157

> **Mesure ajoutée le 2026-12-26.** Sur une famille de voix que ce modèle n'a jamais entendue, les voix
> Google fr-CA (clips en cache, non utilisés à l'entraînement) : 2 851 prises du mot sur 3 105 entendues (92 %),
> et 27 phrases proches sur 225 déclenchent. Le reste de ce rapport est tel que l'entraîneur l'a écrit.

**Lis ceci d'abord.** Ce modèle a été entraîné **uniquement sur des voix de synthèse** et des données libres, sans une seule vraie voix humaine disant le mot. Les chiffres ci-dessous ne disent donc PAS comment il se comporte avec ta voix, ta pièce et ton micro : teste-le chez toi, et garde l'ancien réglage sous la main.

## Ce qui est mesuré

Cible : **0.5 fausse détection par heure** au plus, mesurée sur du son long LIBRE : parole française lue (MLS) et bruits / musique (MUSAN), jamais entendus à l'entraînement.

| Mesure | Résultat |
|---|---|
| Fenêtre glissante / cran choisi | 10 sorties / 254 (seuil 0.996) |
| Voix de synthèse gardées de côté, entendues : piper siwis | 100 % (30/30) |
| Voix de synthèse gardées de côté, entendues : qwen3 cml-tts | 99 % (296/300) |
| Voix de synthèse gardées de côté, entendues : qwen3 fr-ca | 100 % (18/18) |
| Voix de synthèse gardées de côté, entendues : qwen3 fr-fr | 100 % (27/27) |
| Fausses détections par heure (son long libre) | 0.55 |
| Heures de son long mesurées | 31.00 h (fond_libre 2.86 h, parole_fr 20.14 h, parole_cv 8.00 h) |
| Phrases proches qui déclenchent | 9/29 |

**La cible n'est PAS tenue** : 0.55 fausse détection par heure, même au cran le plus prudent (0.5 visée). Ne pas installer ce modèle tel quel : plus de négatifs libres, ou une variante plus prudente, avant de s'en servir.

## Ce qui n'est PAS mesuré

- Aucune vraie voix du mot : le taux « entendu » vient de la même famille de voix de synthèse que l'entraînement (voix différentes d'un côté et de l'autre du partage, mais toutes synthétiques). Il est optimiste.
- Aucune ambiance de maison (télé, repas, enfants) ni ton micro : les fausses détections réelles seront probablement plus nombreuses que ci-dessus.
- Voix de synthèse presque toutes de France : une seule voix imitée est québécoise, sauf si l'option Google fr-CA a été activée (voir les sources).

## Variantes essayées

- base (livrée) : fenêtre 10, seuil 0.984, 0.41 h-GPU
- prudent : fenêtre 7, seuil 0.992, 0.39 h-GPU

## Ce qui a servi

- Synthèse : moteur qwen3+piper, 38 voix, 4341 prises du mot, 190 phrases proches. 234 prises écartées : le mot y durait trop longtemps.
- Aucune vraie prise, aucune ambiance de la maison, aucun réveil d'appareil.
- Spectrogrammes : {"positifs_synthese": {"training": 60620, "validation": 4320, "testing": 878}, "proches": {"training": 2920, "validation": 150, "testing": 29}, "negatifs_synthese": {"training": 17220, "validation": 1260, "testing": 239}, "fond_libre": {"training": 985, "validation": 2417}, "parole_fr": {"training": 41756}}
- Heures-GPU : 0.80

## Sources et licences

- rir : échos de pièce — CC BY 4.0 selon une source secondaire non vérifiée ; la fiche Hugging Face dit « unknown » et la page du MIT n'en dit rien : À CONFIRMER
- mls_fr : parole française lue — CC BY 4.0
- musan : bruits et musique de fond — CC BY 4.0 (noise, music)
- demand : bruits de pièces et d'extérieur, 16 kHz — CC BY 4.0 (DEMAND, Zenodo 1227121)
- common_voice_fr : parole française de milliers de locuteurs, dont québécois — CC0 1.0 (Mozilla Common Voice 17, miroir Hugging Face)
- fleurs_fr : parole française lue — CC BY 4.0 (FLEURS, fr_fr)
- qwen3_tts : moteur de synthèse qui imite les voix ci-dessous — Apache 2.0 (modèle et code)
- voix_cml_tts : 35 voix françaises imitées — CC BY 4.0 (CML-TTS, lecteurs de LibriVox ; extraits choisis et nettoyés par Kyutai)
- voix_trelis : 2 voix imitées : français du Québec et de France — Apache 2.0 (catalogue de voix de Trelis)
- piper_siwis : voix de synthèse libre (1 locuteur) — CC BY 4.0 (SIWIS) ; Piper : GPL-3.0 (outil, pas le modèle)

Écarté exprès de ce mode : AudioSet (audio YouTube), FMA (licences NC) et les négatifs officiels de microWakeWord (cc-by-nc-4.0).
