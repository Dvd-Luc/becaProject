# Suivi de la bécassine : présentation équipe / labo (déc. 2026), français

Notes d'orateur pour une présentation d'environ 20 min à l'équipe et au labo. Mêmes diapos,
chiffres et démos que la version anglaise : **[English version](presentation_2026-12.en.md)**.
Chaque diapo renvoie à sa jumelle anglaise (« EN ») : on peut changer de langue en cours de route.

Chiffres tirés de `HISTORY.md` et de `code/results/survey/*.csv` au 2026-12-03. Vérifier la
diapo 8 le jour même (voir [Le jour même](#le-jour-même)).

**Avant la présentation, lire [Deux règles pour cette présentation](#deux-règles-pour-cette-présentation).**
Une partie du public est en train de juger les lots d'écoute.

---

## Déroulé (~20 min)

| # | Diapo | Durée | Démo |
|---|---|---|---|
| 1 | Le message en une phrase | 1 min | |
| 2 | Question et données | 2 min | |
| 3 | Modèle de départ : Xeno-canto | 2,5 min | **annotator.py** |
| 4 | Écouter les erreurs du modèle | 3 min | **review.py** |
| 5 | Le suivi complet | 1,5 min | |
| 6 | Quelle confiance accorder ? | 3 min | |
| 7 | Ce que font les bécassines | 2,5 min | |
| 8 | Deux oreilles par son : la réécoute en équipe | 3 min | **page de lot** |
| 9 | La suite | 1 min | |
| | Remerciements + questions | ~1 min | |

<a id="s1"></a>
### 1. Le message en une phrase (1 min) · [EN](presentation_2026-12.en.md#s1)

**Dire :** *« Nous avons écouté 16 000 heures d'enregistrements du soir sur 88 sites avec un modèle
qui apprend de nos propres corrections, et nous avons mesuré la confiance qu'on peut accorder à
chaque détection. »*

- Visuel : un spectrogramme de chevrotement (`spectrograms.png`, panneau de gauche) en fond.

<a id="s2"></a>
### 2. Question et données (2 min) · [EN](presentation_2026-12.en.md#s2)

- Où et quand la Bécassine des marais parade-t-elle (chevrotement, chant) et crie-t-elle, sur les sites suivis ?
- **88 sites, 4 disques**, enregistreurs du **coucher du soleil à + 2 h** (deux fichiers d'une heure par soir).
- **16 231 fichiers = 16 215 h** d'audio : impossible à tout écouter.
- Trois sons cibles : **chevrotement** (les rectrices en vol de parade), **chant** (le « tic-ka »
  posé au sol ou sur un piquet), **cri** (cri de vol).
- Visuel : `spectrograms.png` (chevrotement / autre son pris pour un chevrotement / cri).

<a id="s3"></a>
### 3. Modèle de départ : Xeno-canto (2,5 min, avec la démo 1) · [EN](presentation_2026-12.en.md#s3)

- BirdNET (pré-entraîné sur les oiseaux du monde entier) + notre propre classifieur par-dessus.
- Matériel d'entraînement : **115 enregistrements Xeno-canto de 109 enregistreurs**, annotés à la main →
  extraits de 3 s : Cri 633, Chevrotement 473, Chant 749, Bruit 184.
- Validation croisée **groupée par enregistreur** : le modèle est toujours testé sur des
  enregistreurs qu'il n'a jamais entendus.
- → **Démo 1 (annotator.py)** : comment on annote un enregistrement. Voir [Démo 1](#démo-1-annotatorpy).

<a id="s4"></a>
### 4. Écouter les erreurs du modèle (3 min, avec la démo 2) · [EN](presentation_2026-12.en.md#s4)

- v0 sur le terrain : **17,5 fausses alarmes par heure** (score ≥ 0,5). Xeno-canto, c'est propre ;
  le marais la nuit, non.
- La solution : **écouter ce que le modèle signale, dire ce que c'est vraiment, réentraîner**.
  Chaque tour = une « génération ».
- Les sites sont répartis une fois pour toutes, **66 d'entraînement / 22 de test** : les verdicts
  des sites d'entraînement entraînent le modèle ; les sites de test ne servent qu'à le tester.
- Résultat (jeu de test terrain, sites de test) : **17,5 → 0,28 → 0,05** fausses alarmes / h
  (gén. 0, 1, 2), 0,20 pour la gén. 3. La reconnaissance sur des enregistreurs Xeno-canto inconnus
  tient (AP Cri 0,98, Chevrotement 0,94, Chant 0,95 pour la gén. 3).
- Visuel : `generations.png`.
- → **Démo 2 (review.py)** : juger les détections à l'aveugle. Voir [Démo 2](#démo-2-reviewpy).
- Limite : les bécassines sont rares dans les extraits de test de 20 min (16 fenêtres de cri,
  2 de chant, 0 de chevrotement) ; le jeu de test terrain mesure donc les **fausses alarmes**, le
  jeu de test Xeno-canto mesure la **reconnaissance**.

<a id="s5"></a>
### 5. Le suivi complet (1,5 min) · [EN](presentation_2026-12.en.md#s5)

- Tous les enregistrements, sur le **cluster MeSU** (Sorbonne) : environ **2 s de calcul par heure d'audio**.
- La gén. 3 garde **10 966 événements** : Cri 4 058 (score ≥ 0,9), Chevrotement 4 066 (≥ 0,5), Chant 2 842 (≥ 0,7).
- Visuel : la vue saison du tableau de bord (capture ; voir [Visuels à ajouter](#visuels-à-ajouter)).

<a id="s6"></a>
### 6. Quelle confiance accorder ? (3 min) · [EN](presentation_2026-12.en.md#s6)

- **Audit à l'aveugle** : un échantillon aléatoire par classe × site × classe de score, jugé sans
  voir la prédiction. Précision pondérée par le nombre d'événements de chaque strate ; IC 95 % par
  rééchantillonnage des **sites**.
- L'histoire des chevaux (gén. 2) : la précision du chevrotement était bonne dans le Doubs et le Jura,
  mais des **hennissements** trompaient le modèle sur quelques sites du Massif central. Verdicts des
  sites d'entraînement → gén. 3. Sur les **sites de test** : précision des chevrotements gardés
  **0,65 → 0,99**, 18 fausses détections sur 20 retirées, les vraies gardées.
- La gén. 3 dit « chant » plus facilement : sous 0,7, la plupart des chants étaient faux
  (précision 0,39 entraînement, 0,18 test) → **chant gardé à partir de 0,7** (décidé sur les seuls
  verdicts des sites d'entraînement).
- Tous les événements gardés : **0,947 [0,915 ; 0,963]** (sites de test seuls : 0,937 [0,871 ; 0,964]).
- Visuels : `spectrograms.png` (cheval vs chevrotement), `audit_bins.png`.
- Limite : chiffres de l'audit gén. 3 provisoires (environ 1 000 des 2 025 événements tirés jugés
  par moi) ; la réécoute en équipe (diapo 8) les complète.

<a id="s7"></a>
### 7. Ce que font les bécassines (2,5 min) · [EN](presentation_2026-12.en.md#s7)

- **Présence** (confirmée à l'écoute, gén. 3) : chevrotement sur **35 sites** (27 non confirmés),
  chant sur **50 sites** (2 non confirmés). « Non confirmé » veut dire que les meilleurs événements
  étaient autre chose, **pas** que l'oiseau est absent.
- **Horaire** : événement gardé médian à 33 min (cri), 37 min (chant), 45 min (chevrotement) après le coucher du soleil.
- **Chant et chevrotement le même soir** plus souvent que le hasard : observé / attendu
  **1,19 [1,11 ; 1,36]**, et plus que chevrotement + cri (+0,12 [+0,04 ; +0,28]). Dans une même
  soirée, le chant n'est pas plus proche du chevrotement dans le temps qu'attendu.
- Site par site : 27 sites testables, 4 significatifs (q < 0,1), 3 nettement propres au chant ;
  parades répétées (deux soirs à ≥ 7 jours d'écart, code atlas EOAC 4) sur 19 des 27.
- Visuels : diagramme en forêt « Chant et chevrotement ensemble » et panneau coucher du soleil du tableau de bord.

<a id="s8"></a>
### 8. Deux oreilles par son : la réécoute en équipe (3 min, avec la démo 3) · [EN](presentation_2026-12.en.md#s8)

- Pourquoi : des doutes sont apparus sur certains « chants » ; chaque étiquette Chant et chaque
  événement de l'audit gén. 3 reçoit donc **deux réponses indépendantes, à l'aveugle**, de l'équipe
  (2 331 extraits, 24 lots d'environ 195, ~1 h 30 chacun).
- Principe : deux séries A/B ; les lots d'une série ne partagent aucun extrait ; mon verdict
  antérieur ne compte pas ; **quand deux personnes sont d'accord, leur réponse l'emporte** ; les
  désaccords sont tranchés par arbitrage.
- À remplir le jour même : lots rendus ___ / 24, accord ___ % [IC], kappa ___ (voir [Le jour même](#le-jour-même)).
- → **Démo 3 (page de lot)** : voir [Démo 3](#démo-3-page-de-lot).
- Le dire de façon neutre : *« on veut deux oreilles indépendantes sur chaque son »* ; ne pas
  dire dans quel sens vont les doutes (ça orienterait ceux qui jugent encore).

<a id="s9"></a>
### 9. La suite (1 min) · [EN](presentation_2026-12.en.md#s9)

- La **gén. 4** s'entraîne sur les réponses de l'équipe (événements de l'audit gén. 3 des sites
  d'entraînement + étiquettes corrigées).
- Ses règles d'adoption sont écrites **avant** l'entraînement (comme pour la gén. 3) : reconnaissance
  pas plus basse sur le test Xeno-canto, fausses alarmes terrain pas plus hautes, vrais événements des
  sites de test gardés.
- Ensuite : précision corrigée par classe et par site, et le tableau de bord partagé avec l'équipe.
- **Remercier** les écouteurs et écouteuses (les nommer).

---

## Deux règles pour cette présentation

1. **Ne jamais montrer un extrait d'un lot.** Plusieurs personnes dans la salle jugent les lots à
   l'aveugle. Les démos n'utilisent que des extraits absents des lots, non liés à un extrait d'un lot,
   et tirés d'enregistrements qui n'en contiennent aucun (préparés par `make_demo.py`). Ne pas ouvrir
   une vraie page de lot (A01…B12) au vidéoprojecteur.
2. **Les démos n'écrivent jamais dans les vraies données.** Les commandes ci-dessous n'écrivent que
   dans `code/results/survey/review_packs/demo/`. Ne pas lancer `review.py` ni `annotator.py` sans
   les options de démo.

Aussi : pas de carte avec les positions exactes sur une diapo (sites de reproduction de la
bécassine). Utiliser la carte du tableau de bord sans fond de carte, ou à l'échelle du département,
et ne pas mettre les diapos en ligne.

---

## Script des démos

**Préparation (une fois, la veille, depuis `code/`) :**

```bash
source ../.becavenv/bin/activate
python src/tools/make_demo.py --figures --lang en      # page de démo, file, section annotateur, figures
python src/tools/make_demo.py --figures --lang fr      # figures en français aussi
```

- Tout est écrit dans `code/results/survey/review_packs/demo/` (ignoré par git).
- Garder `answers.csv` et `annotator_answers.csv` (les corrigés) ouverts sur **votre** écran seulement.
- Après une répétition, `python src/tools/make_demo.py --force` efface les verdicts et étiquettes
  de démo (mêmes extraits, même ordre).
- Répéter chaque démo une fois, avec le son sur les haut-parleurs de la salle.

### Démo 1 : annotator.py

```bash
python src/tools/annotator.py --config results/survey/review_packs/demo/demo_config.yaml --section annotator_demo
```

1. Ouvre `XC792404` (chevrotement, 45 s, Harald Pfleger, Xeno-canto, licence CC : le créditer sur la diapo).
2. Espace : écouter la partie visible. **Dire :** *« Chaque enregistrement est annoté à la main : la zone et ce que c'est. »*
3. Glisser sur une série de chevrotement (la première vers 2,8–4,2 s), touche **1** (Drumming). Elle devient une étiquette.
4. Molette : zoom ; `[` `]` : contraste ; clic droit sur une étiquette pour l'ajuster.
5. **s** : enregistre (dans le dossier de démo) et ouvre `XC465999` (cris, 16 s, Bodo Sonnenburg).
   Glisser sur un cri (vers 1,3–1,5 s), touche **3** (Call).
6. Fermer la fenêtre. **Dire :** *« Ces étiquettes deviennent des extraits d'entraînement de 3 s. »*

- Touches : 1 Drumming, 2 Song, 3 Call, 4 Other ; Espace écouter ; s enregistrer + suivant ; x « aucun cri » ; b retour.
- Secours : une capture de la fenêtre avec des étiquettes (la faire pendant la répétition).

### Démo 2 : review.py

```bash
python src/survey/review.py --queue audit --drive DEMO --dir results/survey/review_packs/demo/review --n 4
```

1. Sept extraits à l'aveugle (seuls 4 montrés avec `--n 4`). Le titre de la fenêtre montre le nom du
   site (commune + enregistreur), jamais une position. **Ne pas lancer `--list` au vidéoprojecteur** :
   la liste montre les classes prédites.
2. Espace : écouter l'événement ; **c** : avec le contexte. **Dire :** *« Je ne vois pas ce que le modèle a prédit : je dis ce que j'entends. »*
3. Répondre : **1** Chevrotement, **2** Chant, **3** Cri, **0** Bruit, **u** incertain, **b** retour.
4. Corrigé (votre écran seulement), extraits 1 à 4 de la file :
   1 chevrotement (vrai, 0,73) · 2 cri (vrai, 0,94) · 3 cri jugé bruit (0,56) · 4 chevrotement jugé bruit (0,66).
5. Fermer (q). **Dire :** *« Chaque réponse est enregistrée tout de suite ; sur les sites d'entraînement elle entraîne le modèle suivant, sur les sites de test elle sert seulement à le tester. »*

- Secours : une capture de la fenêtre pendant un extrait.

### Démo 3 : page de lot

Ouvrir `code/results/survey/review_packs/demo/DEMO.html` dans une **fenêtre de navigation privée** (rien n'est gardé).

1. Elle s'ouvre en français, comme les pages de l'équipe ; montrer le bouton **FR | EN** (en haut à droite).
2. Montrer : la case du nom (toujours le même), « Comment faire » (la consigne), le spectrogramme,
   le **cadre blanc** (le son à juger), les six réponses (dont **Râle d'eau**).
3. Écouter le cadre (Espace). Répondre avec les touches 1 à 6. Montrer ← pour revenir et changer d'avis.
4. Corrigé (votre écran seulement) : DEMO-001 cri · 002 chevrotement · 003 chevrotement · 004
   chevrotement jugé bruit (genre cheval) · 005 chevrotement jugé bruit · 006 cri. **DEMO-004** et **DEMO-006** sont les plus nets.
5. Montrer **Exporter mes verdicts** : télécharge `verdicts_DEMO.csv`. **Ne pas l'importer** (DEMO n'est pas un vrai lot).
6. **Dire :** *« Ni site, ni date, ni prédiction, ni réponse antérieure : juste le son. Deux personnes jugent chaque extrait. »*

- Secours : une capture de la page (la faire pendant la répétition).

---

## Visuels à ajouter

| Visuel | Montre | Source |
|---|---|---|
| `generations.png` | fausses alarmes / h (log) et AP Xeno-canto, gén. 0–3, avec IC | `make_demo.py --figures --lang fr` (depuis `demo/eval/`, `evaluate.py` gén. 0–3) |
| `audit_bins.png` | précision gén. 3 par classe × classe de score, entraînement vs test ; pourquoi le chant commence à 0,7 | `make_demo.py --figures --lang fr` |
| `spectrograms.png` | chevrotement, autre son pris pour un chevrotement, cri | `make_demo.py --figures --lang fr` (`--spec-items` pour choisir d'autres extraits) |
| Boucle de rétroaction | les générations en cycle | le schéma ci-dessous |
| Vue saison | soirs avec détections par site, courbe de saison | tableau de bord `full_gen3.html`, capture |
| Diagramme en forêt | chant × chevrotement site par site | tableau de bord, panneau « Chant et chevrotement ensemble » |
| Panneau fiabilité | détections brutes vs réelles estimées | tableau de bord, panneau fiabilité |
| Carte | présence par site | tableau de bord, **sans fond de carte / à l'échelle du département seulement** |

Figures en anglais : `figures/en/` (`--lang en`).

```mermaid
flowchart LR
  XC[Xeno-canto<br/>annotations à la main] --> M0[modèle gén. 0]
  M0 --> D[détections sur les<br/>sites d'entraînement]
  D --> V[verdicts à l'oreille<br/>à l'aveugle]
  V --> M1[génération suivante]
  M1 --> D
  M1 --> S[suivi complet<br/>16 215 h]
  S --> A[audit aléatoire à l'aveugle<br/>précision + IC]
  A --> V
  H[sites de test] -. test seulement .-> T[jeux de test]
```

---

## Le jour même

Depuis `code/`, avec les fichiers reçus copiés dans `data/survey/review/packs/received/` :

```bash
python src/survey/import_verdicts.py data/survey/review/packs/received/verdicts_*.csv --dry-run
```

- Donne les lots rendus, les extraits ayant leurs deux réponses, l'accord par paire et global
  (IC de Wilson) et le kappa de Cohen (IC bootstrap) : à recopier sur la diapo 8. `--dry-run`
  n'écrit rien.
- Si rien n'est revenu, dire « en cours : 24 lots distribués ».

---

## Glossaire FR → EN

| Français | English |
|---|---|
| chevrotement | drumming |
| chant | song |
| cri | call |
| râle d'eau | water rail |
| autre son / bruit | another sound / noise |
| incertain | unsure |
| sites de test (mis de côté) | heldout sites |
| sites d'entraînement | train sites |
| précision (part de vraies détections) | precision (share of true detections) |
| rappel | recall |
| fausses alarmes par heure | false alarms per hour |
| précision moyenne (AP) | average precision (AP) |
| classe de score | score bin |
| à l'aveugle | blind |
| audit (échantillon aléatoire) | audit (random sample) |
| intervalle de confiance (IC) | confidence interval |
| génération (du modèle) | generation (of the model) |
| accord, kappa | agreement, kappa |
| consensus, arbitrage | consensus, arbitration |
| lot d'écoute | review pack |
| parades répétées (code atlas 4) | repeated display (atlas code 4) |
