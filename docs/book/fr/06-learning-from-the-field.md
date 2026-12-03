---
title: "Apprendre du terrain"
chapter: 6
status: written
sources:
  - code/src/survey/review.py
  - code/src/survey/make_generation.py
---

Le premier modèle, v0 (ou gen 0), a appris les trois sons de la bécassine uniquement sur
des enregistrements Xeno-canto. Ceux-ci sont faits par des ornithologues qui pointent un
micro vers un oiseau. Les enregistreurs du suivi entendent autre chose : le vent, le
bétail, des chevaux, d'autres oiseaux, deux heures chaque soir. Sur le jeu de test aveugle
du suivi, v0 donnait **17,5 fausses alertes par heure** au score 0,5 (HISTORY.md). La
solution : dire au modèle où il se trompe, *sur le terrain*, puis le réentraîner. Chaque
tour donne une nouvelle **génération**.

Dans ce chapitre, vous allez :

- juger des détections dans les files de revue, et savoir à quoi sert chaque file,
- voir comment les verdicts deviennent des extraits d'entraînement de 3 s,
- construire une génération, et en reconstruire une ancienne à l'identique avec `--as-of`,
- apprendre les règles qui tiennent les sites heldout à l'écart de l'entraînement.

## Les files de revue

Une *file* est une liste figée d'éléments à juger. `review.py` la construit à la première
utilisation, l'enregistre dans `data/survey/review/<file>_queue.csv`, et ajoute chaque
verdict à `<file>_judgments.csv`.

| File | Sites | Ce que vous jugez | Sert à |
|---|---|---|---|
| `train` | train | événements de v0, répartis par tranche de score, plus des fenêtres de fond | entraîner gen 1 et les suivantes |
| `train_gen<K>` | train | les événements de gen K, sans ce qui a déjà été jugé | entraîner gen K+1 |
| `test` | heldout | fenêtres de 3 s stratifiées par score v0, **prédiction cachée** | comparer chaque génération (chapitre 7) |
| `audit_*`, `presence_*` | les deux | événements du suivi complet (chapitre 9) | la précision ; les lignes train entraînent aussi |

::: note
Les sites ont été partagés une fois, disque par disque, en 66 sites *train* et 22 sites
*heldout* (chapitre 5). Tout ce qui entraîne un modèle vient des sites train. Les sites
heldout servent seulement à mesurer.
:::

## Juger

Affichez d'abord la file, puis jugez quelques éléments par séance :

```bash | Construire et juger la file train (depuis code/)
python src/survey/review.py --queue train --list   # construit ou affiche
python src/survey/review.py --queue train --n 30   # juge les 30 suivants
```

La fenêtre montre le spectrogramme avec l'élément encadré et le joue à la demande.

| Touche | Verdict |
|---|---|
| `1` `2` `3` | Chevrotement, Chant, Cri |
| `0` ou `n` | Autre son (Noise) |
| `y` ou `Entrée` | la prédiction est juste (files train seulement) |
| `u` | Incertain : retiré de l'entraînement et de l'évaluation |
| `Espace` / `c` | jouer l'élément / le jouer avec son contexte |
| `b` / `q` | revenir (pour corriger un verdict) / quitter, tout est enregistré |

Chaque touche est enregistrée aussitôt : vous pouvez vous arrêter n'importe où. Le dernier
verdict d'un élément l'emporte : revenir avec `b` et taper une autre touche le corrige.

```python | Le dernier verdict l'emporte, et quand il a été donné (review.py)
def load_judgments(path):
    return ({row["item_id"]: row["verdict"] for row in read_dicts(path)}  # ①
            if path.exists() else {})

def judged_at(time_text):
    return (time_text or "").rsplit("@", 1)[-1].strip()[:19]              # ②
```

① Les lignes sont lues dans l'ordre du fichier : une ligne plus récente pour le même
élément remplace la précédente.

② La colonne `time` contient une heure ISO quand vous avez jugé vous-même, et
`<origine>@<heure>` quand un outil a écrit le verdict : `copied:audit_D4@...` (verdict
d'une génération précédente réutilisé), `pack:R01+R02@...` (consensus de l'équipe,
chapitre 10), `disputed:...@`, `arbitrated:...@`. `judged_at()` lit les deux formes.

::: warning
La file `test` est **aveugle** : la fenêtre ne montre jamais la prédiction, et un élément
de test n'est jamais rejugé une fois les résultats connus. Jugez toute la file test ; une
strate de score bas à moitié jugée donne des intervalles très larges.
:::

## Des verdicts aux extraits d'entraînement

`make_generation.py` transforme les verdicts en fenêtres de 3 s sur la grille de BirdNET
(0, 3, 6 s ...) :

- un événement jugé comme une classe (ou comme Autre son) donne ses fenêtres de la
  grille, au plus `generations.max_windows_per_item` (3) : celles que le modèle détecteur
  a le mieux notées, ce qui écarte les trous comblés lors de la fusion des fenêtres ;
- une fenêtre de fond jugée Autre son donne elle-même ;
- Incertain ne donne rien.

```python | Quelles fenêtres de 3 s donne un événement jugé (make_generation.py: windows_of)
offset = float(item.get("offset_s") or 0.0)                          # ①
start, end = float(item["start_s"]) + offset, float(item["end_s"]) + offset
window_indices = list(range(round(start / WIN),
                            max(round(start / WIN) + 1, round(end / WIN))))
if item["kind"] in EVENT_KINDS and len(window_indices) > max_n:      # ②
    scores = raw_scores(raw_dir, item["clip_id"], item["predicted"])
    window_indices = sorted(sorted(
        window_indices, key=lambda index: -scores.get(index, 0.0))[:max_n])
return [index * WIN for index in window_indices]                     # ③
```

① Les éléments d'audit sont des extraits découpés dans un fichier d'une heure ;
`offset_s` les replace sur la grille du fichier, si bien qu'une fenêtre ici est celle que
BirdNET a notée.

② Les événements longs ne gardent que leurs fenêtres les mieux notées.

③ Débuts en secondes ; les extraits sont découpés dans l'audio de la file et écrits dans
`generations/gen_K/survey_clips/<classe>/`.

Les extraits XC (`outputs/clips/`) et ceux du suivi sont ensuite liés (liens physiques)
dans un dossier `train/`, et BirdNET est entraîné avec les hyperparamètres de v0 et la
graine `generations.train_seed`.

| Fichier | Contient | Écrit par | Lu par |
|---|---|---|---|
| `gen_K/survey_clips/metadata.csv` | file, class, item_id, kind, predicted, clip_id, site, start_s | `make_generation.py` | les tests (sites train seulement) |
| `gen_K/info.csv` | date de construction, files utilisées, `as_of`, nombres par classe | `make_generation.py` | le rapport, les reconstructions `--as-of` |
| `gen_K/model.tflite` | le modèle | BirdNET | `evaluate.py`, `detect.py --gen K` |

## Les règles qui protègent les jeux de test

```python | Les verdicts heldout n'entraînent jamais (make_generation.py: main)
if queue_name.startswith(("audit_", "presence_")):                   # ①
    heldout = [item_id for item_id in queue_verdicts
               if queue_rows[item_id]["split"] != "train"]
    heldout_skipped[queue_name] = len(heldout)
    queue_verdicts = {item_id: verdict
                      for item_id, verdict in queue_verdicts.items()
                      if item_id not in heldout}
...
leak = sorted({queue[item_id]["site"] for item_id in verdicts
               if queue[item_id]["split"] != "train"})
if leak:                                                             # ②
    raise SystemExit(f"judgments from non-train sites, refusing: {leak[:5]}")
```

① Les files d'audit et de présence couvrent volontairement les deux partages (leurs
événements heldout deviennent un jeu de test, chapitre 7) ; leurs lignes heldout sont
comptées et écartées.

② Toute autre file contenant un site heldout arrête le script.

Deux autres contrôles tournent à chaque fois : les extraits XC d'un auteur de
l'échantillon de test XC sont refusés, et une fenêtre jugée comme deux classes
différentes dans deux files est écartée avec un avertissement. Toutes ces règles ont des
tests dans `code/tests/` (chapitre 12).

## Construire une génération

```bash | Construire la génération 3 (depuis code/)
python src/survey/make_generation.py --gen 3 --dry-run   # nombres par classe
python src/survey/make_generation.py --gen 3             # découpe, entraîne
```

L'essai à blanc affiche les files lues, les verdicts heldout écartés, et un tableau des
extraits XC et du suivi par classe. Vérifiez-le avant d'entraîner : l'entraînement dure
quelques minutes et le modèle est conservé (`--force` le réentraîne).

![Jeu d'entraînement de chaque génération : extraits XC plus les fenêtres de terrain jugées des sites train](../figures/training.svg)

La génération 1 a ajouté 728 fenêtres de terrain issues de 496 verdicts, surtout des
Autres sons : le modèle a appris à quoi ressemble le terrain. Cela seul a fait passer les
fausses alertes de 17,5 à 0,28 par heure. La génération 3 a ajouté l'audit du suivi
complet de gen 2 (2 233 fenêtres de terrain en tout), ce qui a supprimé les chevaux que
gen 2 prenait pour du chevrotement.

## Reconstruire une génération passée

Des verdicts continuent d'arriver après la construction d'une génération : les réponses
de l'équipe (chapitre 10) ajoutent de nouveaux verdicts à d'anciennes files. Pour
reconstruire exactement le jeu d'entraînement d'une génération passée, donnez l'heure de
sa construction (dans son `info.csv`) :

```bash | Les verdicts tels qu'ils étaient à la construction de gen 3
python src/survey/make_generation.py --gen 3 --dry-run \
    --as-of 2026-11-25T17:35:53
```

::: tip
`code/tests/data/test_reproduce.py` lance cette commande et la compare à
`gen_3/info.csv` ; lancez `pytest` après avoir modifié `make_generation.py`.
:::

## La boucle

Chaque génération apprend des erreurs de la précédente :

```bash | Un tour de boucle (depuis code/)
python src/survey/detect.py --gen 1 --split train          # gen 1, sites train
python src/survey/review.py --queue train --gen 1 --list   # fige train_gen1
python src/survey/review.py --queue train --gen 1          # la juger
python src/survey/make_generation.py --gen 2               # train + train_gen1
python src/survey/evaluate.py --gens 1 2                   # chapitre 7
```

## En résumé

- Les files sont des listes figées ; les verdicts s'ajoutent et le dernier l'emporte.
- Un événement jugé donne au plus trois fenêtres de 3 s de la grille ; Incertain ne donne rien.
- Seuls les verdicts des sites train entraînent ; les lignes heldout sont comptées et écartées.
- `--as-of` reconstruit à l'identique un jeu d'entraînement passé.

## Pour aller plus loin

- `python src/survey/review.py --help` et `python src/survey/make_generation.py --help`.
- Le chapitre 7 compare les générations ; le chapitre 9 explique les files d'audit ; le
  chapitre 10 la seconde écoute de l'équipe.
