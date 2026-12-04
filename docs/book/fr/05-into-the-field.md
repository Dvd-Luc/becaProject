---
title: "Sur le terrain"
chapter: 5
status: written
sources:
  - code/src/survey/sample_clips.py
  - code/src/survey/detect.py
---

Les enregistrements de terrain sont sur quatre disques : 88 sites, deux fichiers d'une
heure chaque soir à partir du coucher du soleil, environ 16 200 fichiers en tout. Avant de
lancer un modèle sur tous (chapitre 8), le projet a pris un petit échantillon équitable :
trois extraits de 20 minutes par site, répartis sur la saison, pour voir ce que fait le
modèle entraîné sur XC sur le terrain et avoir de quoi juger. Ce chapitre prend aussi la
décision la plus importante de tout le projet : quels sites pourront un jour entraîner un
modèle.

Dans ce chapitre, vous allez :

- échantillonner un disque à la fois, et voir comment sites et fichiers sont trouvés,
- partager les sites entre train et heldout, une fois pour toutes,
- découper les extraits de 20 minutes,
- lancer le détecteur et lire ses fenêtres, événements et résumés.

## Un disque à la fois

Les disques ne peuvent pas être branchés ensemble : chaque passage traite un disque,
nommé dans la configuration (`survey.drives` : D1 à D4, chacun avec son point de montage
habituel).

```bash | Échantillonner un disque (depuis code/, le disque branché)
# voir le plan
python src/survey/sample_clips.py --drive D1 --dry-run
# plan une fois, découpe
python src/survey/sample_clips.py --drive D1
# autre point de montage
python src/survey/sample_clips.py --drive D2 --root /mnt/e
```

Les enregistrements sont trouvés avec `survey.audio_globs` (`*/*.wav` et `*/Data/*.wav`,
relatifs à la racine du disque) : le premier dossier est le site. La date et l'heure
viennent du nom du fichier (`survey.filename_pattern`, `..._AAAAMMJJ_HHMMSS.wav`).

## Le partage train / heldout

Les sites de chaque disque sont mélangés avec une graine faite de `survey.split.seed` et
du nom du disque, puis coupés selon les fractions de `survey.split.fractions` (train 0,75,
heldout 0,25) :

```python | Partager les sites d'un disque (sample_clips.py: split_sites)
order = sorted(sites)                                               # ①
random.Random(f"{split_cfg['seed']}-{drive}").shuffle(order)        # ②
split_of, cumulative, start = {}, 0.0, 0
for split_name, fraction in fractions.items():
    cumulative += fraction
    end = round(cumulative * len(order))                            # ③
```

① Trier d'abord rend le mélange indépendant de l'ordre dans lequel le disque liste ses dossiers.

② Le nom du disque fait partie de la graine : chaque disque est partagé seul et aucun
disque n'a besoin de connaître les autres.

③ Des fractions cumulées arrondies : les parties couvrent toujours tous les sites.

Le résultat est 66 sites train et 22 sites heldout, figés dans `plan/<disque>_sites.csv`.

::: warning
Ce partage est le socle de tous les résultats honnêtes de ce livre. Les sites heldout
n'entraînent jamais rien : leurs extraits forment le test du suivi (chapitre 7), leurs
événements d'audit un second jeu de test. Ne changez jamais le partage, sa graine ou ses
fractions, et ne déplacez jamais un site.
:::

## Échantillonner des extraits de 20 minutes

Pour chaque site, la période d'enregistrement est coupée en `survey.sampling.periods` (3)
parties, et un extrait de `clip_minutes` (20) est tiré par partie : un jour au hasard, l'un
de ses fichiers, un décalage au hasard dans ce fichier, le tout avec une graine faite de
`survey.sampling.seed`, du site et de la partie, si bien que le tirage est reproductible.
Cela a donné 264 extraits, environ 88 heures.

| Fichier | Contient | Écrit par | Lu par |
|---|---|---|---|
| `data/survey/plan/<disque>_sites.csv` | les sites du disque et leur partage (figé) | `sample_clips.py` | lui-même, les passages suivants |
| `data/survey/plan/<disque>_manifest.csv` | les extraits tirés du disque (figé) | `sample_clips.py` | lui-même |
| `data/survey/sites.csv` | chaque site de chaque disque traité : disque, fichiers, dates, partage | `sample_clips.py` | presque tous les scripts suivants |
| `data/survey/manifest.csv` | chaque extrait : clip_id, site, partage, partie, disque, fichier source, décalage | `sample_clips.py` | `detect.py`, `review.py` |
| `data/survey/clips/<clip_id>.wav` | les extraits de 20 minutes | `sample_clips.py` | `detect.py`, `review.py` |

Le plan d'un disque est tiré une fois et réutilisé tel quel ; supprimez-le volontairement
pour retirer ce disque. `sites.csv` et `manifest.csv` sont reconstruits à partir de tous
les disques figés après chaque passage.

## Lancer le détecteur

```bash | Détecter sur les extraits (depuis code/)
python src/survey/detect.py --dry-run  # combien d'extraits seraient analysés
python src/survey/detect.py            # analyser, reconstruire les tables
# nouveau seuil, sans modèle
python src/survey/detect.py --post-only --min-conf 0.4
```

Deux étapes. D'abord BirdNET (`detection.model`, v0) note chaque fenêtre de 3 s de chaque
extrait qui n'a pas encore de résultat, environ 25 s par extrait sur le processeur, et
garde toute fenêtre à partir de `raw_min_conf` (0,1). Ensuite, les fenêtres à partir de
`min_conf` (0,5) sont fusionnées en événements :

```python | Les fenêtres deviennent des événements (detect.py: merge_windows)
events = []
for start, end, conf in sorted(windows):
    if events and start - events[-1]["end"] <= gap:     # ①
        event = events[-1]
        event["end"] = max(event["end"], end)
        event["confs"].append(conf)
    else:
        events.append({"start": start, "end": end, "confs": [conf]})
return events
```

① Les fenêtres d'une même classe distantes d'au plus `merge_gap_s` (3 s) forment un seul
événement : une parade de chevrotement qui passe sous le seuil le temps d'une fenêtre
reste un seul événement.

Comme les fenêtres de score bas sont gardées, `--post-only` change le seuil sans relancer
le modèle. Si le modèle, le recouvrement ou `raw_min_conf` changent, les résultats bruts ne
correspondent plus et le script s'arrête (`raw/run_params.csv` les enregistre) ; `--force`
relance tout.

## Événements et résumés

| Fichier (`data/survey/detections/`) | Contient |
|---|---|
| `raw/<clip_id>.BirdNET.results.csv` | chaque fenêtre ≥ `raw_min_conf` : début, fin, classe, confiance |
| `events.csv` | un événement par ligne : les champs de l'extrait, classe, début, fin, fenêtres, meilleur et score moyen |
| `clip_summary.csv` | une ligne par extrait × classe, zéros compris : événements, fenêtres, meilleur score |

`detect.py --gen K` lance la génération K au lieu de v0 et écrit dans
`generations/gen_K/detections/` (chapitre 6). Ce sont ces événements que vous jugez
ensuite.

::: tip
`clip_summary.csv` garde les zéros : un extrait sans chevrotement a une ligne qui le dit.
Les taux par site ou par période n'ont alors besoin d'aucun cas particulier pour « rien
trouvé ».
:::

## En résumé

- Un disque par passage ; sites et dates viennent des dossiers et des noms de fichiers.
- Les sites sont partagés une fois, par disque et avec une graine : 66 train, 22 heldout.
  Ne le changez jamais.
- Trois extraits de 20 minutes par site, figés dans des plans par disque.
- `detect.py` garde les fenêtres brutes ≥ 0,1, puis fusionne les fenêtres ≥ 0,5 en événements.

## Pour aller plus loin

- Le `--help` de `sample_clips.py` et `detect.py`.
- Le chapitre 6 juge ces événements ; le chapitre 7 teste sur les extraits heldout ; le
  chapitre 8 lance un modèle sur tous les enregistrements.
