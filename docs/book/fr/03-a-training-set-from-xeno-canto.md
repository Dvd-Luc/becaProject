---
title: "Un jeu d'entraînement depuis Xeno-canto"
chapter: 3
status: written
sources:
  - code/src/tools/recording_fetch_xc.py
  - code/src/tools/annotator.py
  - code/src/tools/annotation_tools.py
  - code/src/training/make_training_clips.py
  - code/src/common/labels.py
---

BirdNET apprend à partir de courts exemples : des fenêtres de 3 s, chacune rangée sous
la classe qu'elle contient. Le premier modèle a appris uniquement sur Xeno-canto (XC), la
bibliothèque publique d'enregistrements d'oiseaux, où le chevrotement, le chant et les
cris de la bécassine abondent et sont bien enregistrés. Ce chapitre transforme les
enregistrements XC en ces fenêtres : télécharger, écouter et étiqueter, découper.

Dans ce chapitre, vous allez :

- télécharger les enregistrements XC et leurs métadonnées,
- annoter des enregistrements dans l'annotateur à spectrogramme, et connaître le format des étiquettes,
- suivre l'avancement de l'annotation,
- découper les enregistrements étiquetés en extraits d'entraînement de 3 s, et connaître les règles du découpage.

## Télécharger les enregistrements

```bash | Télécharger les enregistrements XC (depuis code/)
export XC_API_KEY="votre_clé"
python src/tools/recording_fetch_xc.py
```

Le script demande à l'API XC tous les enregistrements de *Gallinago gallinago* de qualité
A ou B et les télécharge dans `data/xc_gallinago_gallinago/`, avec `metadata.csv` à côté.
Les fichiers déjà présents sont sautés : relancez-le plus tard pour récupérer les
nouveaux. Cela a donné 1 536 enregistrements (HISTORY.md).

| Colonne de `metadata.csv` | Sens |
|---|---|
| `file-name` | le fichier audio dans le dossier |
| `rec` | l'auteur : sert à grouper les plis (chapitre 4) et à tirer le test XC (chapitre 7) |
| `q` | qualité XC, A ou B |
| `type` | l'étiquette de type de son XC (souvent fausse : un indice, jamais la vérité) |

## Annoter dans l'annotateur à spectrogramme

Vous étiquetez des intervalles de temps, chacun avec une classe. L'annotateur montre le
spectrogramme, joue l'audio et enregistre vos étiquettes.

```bash | Annoter (depuis code/)
# voir la file, meilleure qualité d'abord
python src/tools/annotator.py --list
# annoter les 5 enregistrements suivants
python src/tools/annotator.py --n 5
# étiquetés « drum »
python src/tools/annotator.py --type drum --n 25
# résumé de l'avancement
python src/tools/annotator.py --status
```

| Action | Touche |
|---|---|
| sélectionner un intervalle | glisser sur le spectrogramme |
| lui donner une classe | `1` chevrotement, `2` chant, `3` cri |
| modifier une étiquette | clic droit dessus |
| écouter | `Espace` |
| enregistrer et passer au suivant | `s` |
| « écouté, aucun son » | `x` (écrit un fichier vide) |
| revenir au précédent | `b` |

Le travail en cours est sauvegardé automatiquement dans `<stem>.partial` et rechargé la
fois suivante. Les annotations d'entraînement couvrent 115 enregistrements de 109 auteurs
(HISTORY.md).

::: warning
N'étiquetez que Drumming, Song et Call. Le texte de l'étiquette devient plus tard un
dossier de classe, et tout autre texte devient une classe à part entière. Les autres sons
restent sans étiquette : les fenêtres d'autres sons sont tirées dans le temps non
étiqueté. La quatrième touche de l'annotateur, `Other`, est un reliquat ; un test refuse
les étiquettes `Other` (chapitre 12).
:::

L'annotateur saute tous les auteurs de l'échantillon de test XC (`annotator.exclude_csv`),
pour que les enregistrements de test ne deviennent jamais des données d'entraînement
(chapitre 7).

## Étiquettes Audacity : le format

Chaque enregistrement a un fichier d'étiquettes, `data/annotation_labels/<stem>.txt`, au
format d'étiquettes d'Audacity, si bien que vous pouvez aussi annoter dans Audacity :

```text | Un fichier d'étiquettes
0.000000	12.529322	Song
15.531191	22.018811	Song
21.976316	22.769562	Drumming
```

Une ligne par intervalle : début, fin (secondes), étiquette, séparés par des tabulations.
Un fichier vide veut dire « écouté, aucun son ». Un seul lecteur partagé lit ces fichiers
pour tous les scripts :

```python | Lire un fichier d'étiquettes (src/common/labels.py: read_labels)
for line in Path(path).read_text(encoding="utf-8").splitlines():
    if not line.strip() or line.startswith("\\"):           # ①
        continue
    parts = line.split("\t")
    if len(parts) < 3:
        continue
    labels.append((float(parts[0].replace(",", ".")),       # ②
                   float(parts[1].replace(",", ".")), parts[2].strip()))
```

① Les lignes commençant par `\` contiennent les plages de fréquence d'Audacity : sautées,
comme les lignes vides.

② Les virgules décimales (Audacity en français) sont acceptées.

## Suivre l'avancement

```bash | Avancement et statistiques (depuis code/)
python src/tools/annotation_tools.py status \
    --csv data/xc_gallinago_gallinago/metadata.csv \
    --labels-dir data/annotation_labels --allowed Drumming Song Call
python src/training/label_stats.py --labels-dir data/annotation_labels \
    --xc-csv data/xc_gallinago_gallinago/metadata.csv
```

`status` compte les enregistrements à faire, faits et « aucun son ». `label_stats.py`
résume les étiquettes par classe : nombre, durées, de combien d'enregistrements et
d'auteurs elles viennent, et à quel point elles se concentrent dans un fichier. Une classe
dont toutes les étiquettes viennent de trois auteurs ne se généralisera pas.

## Découper des extraits de 3 s

```bash | Découper les extraits d'entraînement (depuis code/)
python src/training/make_training_clips.py \
    --audio-dir data/xc_gallinago_gallinago \
    --labels-dir data/annotation_labels --out-dir outputs/clips
```

Les règles :

- Un son de moins de 3 s reçoit une fenêtre qui le contient en entier, à une place aléatoire.
- Un son plus long reçoit une chaîne de fenêtres, chacune en couvrant au moins `--tau` (1 s).
- Une fenêtre qui contient un son d'une autre classe est rejetée.
- Les fenêtres d'autres sons sont tirées loin de toute étiquette (`--noise-per-file`, `--noise-total`).
- Les étiquettes `Unsure` (désaccords tranchés, chapitre 10) ne donnent pas d'extrait mais
  écartent quand même les fenêtres d'autres sons.
- Une fenêtre tirée deux fois (même nom de fichier) n'est écrite qu'une fois.

```python | Une fenêtre pour un son court (make_training_clips.py: short_window)
start, end, _ = labels[idx]
for _ in range(tries):
    delta = rng.uniform(0, WIN - (end - start))     # ① padding before the call
    win_start = clamp_start(start - delta, rec_len)  # ② inside the recording
    if win_start is None:
        return []
    if win_start > start or win_start + WIN < end:   # ③ call must be inside
        continue
    if has_conflict(win_start, idx, labels, tol):    # ④
        continue
    return [win_start]
return []
```

① Le son tombe à une place aléatoire dans sa fenêtre, pour que le modèle n'apprenne pas
« un son commence toujours à 1 s ».

② Près des bords d'un enregistrement, la fenêtre est ramenée à l'intérieur.

③ Après ce décalage, le son entier doit toujours être dans la fenêtre.

④ Une autre classe qui chevauche de plus de `--foreign-tol` (0,1 s) fait rejeter la fenêtre.

| Fichier | Contient | Écrit par | Lu par |
|---|---|---|---|
| `outputs/clips/<classe>/*.wav` | extraits de 3 s, un dossier par classe | `make_training_clips.py` | `make_folds.py`, `make_generation.py` |
| `outputs/clips/metadata.csv` | enregistrement, étiquette, fenêtre, intervalle du son, type, extrait | `make_training_clips.py` | plis, statistiques des étiquettes |

Aujourd'hui les dossiers contiennent 749 extraits de chant, 633 de cri, 473 de
chevrotement et 184 d'autres sons.

::: warning
Ne redécoupez jamais `outputs/clips` à partir de zéro : les options du premier découpage
ne sont pas enregistrées, si bien qu'un nouveau découpage changerait sans bruit le jeu
d'entraînement de chaque génération. Après une correction d'étiquette (chapitre 10), ne
corrigez que les extraits de cette étiquette.
:::

## En résumé

- `recording_fetch_xc.py` télécharge les enregistrements XC de qualité A/B avec leurs auteurs.
- Les étiquettes sont des fichiers Audacity, un par enregistrement ; seulement Drumming, Song et Call.
- `make_training_clips.py` découpe des fenêtres de 3 s selon des règles fixes et les liste
  dans `metadata.csv`.
- Les extraits d'entraînement ne viennent que des annotations d'entraînement, jamais de
  l'échantillon de test XC.

## Pour aller plus loin

- Le `--help` de `recording_fetch_xc.py`, `annotator.py`, `annotation_tools.py`,
  `make_training_clips.py`, `label_stats.py`.
- Le chapitre 4 entraîne et valide sur ces extraits ; le chapitre 7 explique l'échantillon de test XC.
