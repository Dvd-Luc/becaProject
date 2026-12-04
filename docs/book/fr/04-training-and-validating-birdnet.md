---
title: "Entraîner et valider BirdNET"
chapter: 4
status: written
sources:
  - code/src/training/make_folds.py
  - code/src/training/run_learning_curve.py
  - code/src/training/plot_learning_curve.py
  - code/src/training/birdnet_training.sh
---

Avec les extraits du chapitre 3, vous pouvez entraîner un classificateur BirdNET. La
question est de savoir comment il s'en sortira sur des enregistrements jamais entendus.
Une validation négligente répond à une autre question, plus facile : les extraits d'un
même enregistrement se ressemblent, si bien qu'un modèle validé sur des extraits
d'enregistrements qu'il a vus à l'entraînement obtient des scores bien trop bons. Ce
chapitre valide honnêtement, en groupant par auteur, et trace une courbe d'apprentissage
pour savoir si annoter davantage serait utile.

Dans ce chapitre, vous allez :

- partager les extraits en plis qui ne partagent jamais un auteur,
- entraîner un modèle par pli avec `birdnet_analyzer`,
- lancer la courbe d'apprentissage et la lire.

## Des plis groupés par auteur

Un auteur apporte le même micro, les mêmes sites et souvent les mêmes oiseaux à tous ses
enregistrements. `make_folds.py` garde donc tous les extraits d'un auteur du même côté de
chaque partage : la validation mesure alors ce que fait le modèle sur des sources jamais
entendues.

```bash | Cinq plis (depuis code/)
python src/training/make_folds.py --clips-csv outputs/clips/metadata.csv \
    --xc-csv data/xc_gallinago_gallinago/metadata.csv \
    --out-dir outputs/folds --folds 5
```

Les auteurs sont placés dans les plis un par un, ceux qui pèsent le plus dans les classes
rares d'abord, chacun dans le pli où il garde chaque classe au plus près d'un cinquième :

```python | Placement équilibré des auteurs (make_folds.py: assign_groups)
order = sorted(groups, key=lambda group: (-share(group), rng.random()))   # ①
load = [Counter() for _ in range(n_folds)]
fold_of = {}
for group in order:
    def cost(fold):                                                     # ②
        return sum(((load[fold][cls] + groups[group][cls]) / totals[cls]
                    - 1 / n_folds) ** 2
                   - (load[fold][cls] / totals[cls] - 1 / n_folds) ** 2
                   for cls in totals)
    best = min(range(n_folds), key=cost)
    fold_of[group] = best                                               # ③
    load[best].update(groups[group])
```

① Les auteurs qui détiennent une grande part d'une classe rare passent d'abord, tant que
chaque pli a encore de la place ; `--seed` ne sert qu'à départager les égalités : la même
graine donne les mêmes plis.

② Le coût de placer cet auteur dans un pli : de combien la part de chaque classe s'éloigne
de l'idéal 1/5.

③ Un pli par auteur : un auteur ne peut jamais être à la fois en entraînement et en validation.

Les extraits sont liés (liens physiques) dans `fold_K/train/<classe>/` et
`fold_K/val/<classe>/`, sans dupliquer d'espace disque, et `fold_stats.csv` compte
extraits et auteurs par pli, partie et classe. Un test vérifie ce groupement (chapitre 12).

## Entraîner avec birdnet_analyzer

```bash | Un modèle par pli, puis les prédictions (depuis code/)
# models/fold_K.tflite
bash src/training/birdnet_training.sh
# models/preds/fold_K/
bash src/training/model_analysis.sh
python src/tools/confusion_matrix.py outputs/folds models/preds \
    results/confusion_matrices.csv
```

`birdnet_training.sh` entraîne `python -m birdnet_analyzer.train` sur chaque
`fold_K/train` et le valide sur `fold_K/val` ; `model_analysis.sh` note chaque jeu de
validation avec le modèle de son pli ; `confusion_matrix.py` compte pour quoi chaque
classe a été prise.

::: note
Les deux scripts shell fixent en dur `outputs/folds/fold_0` ... `fold_4` et `models/` :
lancez-les depuis `code/` après un `make_folds.py` à 5 plis. Les hyperparamètres utilisés
par BirdNET sont enregistrés à côté de chaque modèle (`_Params.csv`) ; les générations
suivantes reprennent ceux de v0 (chapitre 6).
:::

## La courbe d'apprentissage

Annoter davantage d'enregistrements XC aiderait-il ? La courbe d'apprentissage entraîne
sur des fractions croissantes des auteurs d'entraînement de chaque pli et suit le score
de validation.

```bash | Courbe d'apprentissage (depuis code/)
python src/training/run_learning_curve.py \
    --clips-csv outputs/clips/metadata.csv \
    --xc-csv data/xc_gallinago_gallinago/metadata.csv
python src/training/plot_learning_curve.py --models-dir models/lc \
    --work-dir outputs/lc --out-dir results/lc
```

Par défaut, elle utilise les fractions 0,25, 0,5, 0,75 et 1,0, les graines de
sous-ensemble 0, 1 et 2, et 5 plis : un modèle par combinaison (une seule graine pour 1,0,
où le sous-ensemble est tout le réservoir). Les auteurs de validation restent les mêmes
pour chaque fraction, et pour une graine donnée les sous-ensembles sont emboîtés (celui de
25 % est inclus dans celui de 50 %) : la courbe compare des choses comparables. Le
traitement reprend où il s'est arrêté : plis et modèles existants sont sautés.

| Fichier | Contient |
|---|---|
| `outputs/lc/frac_X/seed_S/fold_stats.csv` | extraits et auteurs par pli de ce passage |
| `models/lc/frac_X/seed_S/fold_K.tflite` | le modèle, avec les métriques de BirdNET à côté |
| `results/lc/learning_curve_summary.csv` | moyenne et écart-type sur les plis, par classe, métrique et fraction |
| `results/lc/learning_curve_<metric>.png` | un panneau par classe : plis en points, moyenne ± écart-type |

## Lire les courbes

Aire sous la courbe précision-rappel (AUPRC) sur les auteurs de validation, moyenne sur
les 5 plis (`learning_curve_summary.csv`) :

| Auteurs d'entraînement (moyenne) | 20 | 41 | 62 | 82 |
|---|---|---|---|---|
| Cri | 0,906 | 0,946 | 0,956 | 0,959 |
| Chevrotement | 0,775 | 0,904 | 0,928 | 0,937 |
| Chant | 0,906 | 0,950 | 0,947 | 0,944 |

C'est le chevrotement qui gagne le plus à avoir plus d'auteurs ; les trois courbes sont
presque plates sur le dernier quart. Annoter davantage sur XC apporterait peu : le vrai
problème était ailleurs, sur le terrain, où le modèle n'avait jamais entendu le vent, le
bétail et les chevaux (chapitre 6).

Le modèle entraîné sur tous les extraits, `models/final/gallinago_v0.tflite`, est le
premier modèle du suivi, la génération 0.

::: tip
La dispersion entre plis est la dispersion entre auteurs de validation. Une forte
dispersion (chevrotement à 25 % : écart-type 0,14) dit que le score dépend de qui sert de
test : fiez-vous à la tendance, pas à la troisième décimale.
:::

## En résumé

- Les plis ne partagent jamais un auteur : la validation mesure de nouvelles sources.
- Un classificateur BirdNET par pli ; des sous-ensembles emboîtés pour la courbe d'apprentissage.
- La courbe s'aplatit : annoter davantage sur XC apporterait peu ; l'entraînement sur le terrain a apporté.
- `models/final/gallinago_v0.tflite` est la génération 0.

## Pour aller plus loin

- Le `--help` de `make_folds.py`, `run_learning_curve.py`, `plot_learning_curve.py`.
- Le chapitre 6 pour l'entraînement sur les verdicts de terrain ; le chapitre 7 pour le
  test XC sur des auteurs inconnus.
