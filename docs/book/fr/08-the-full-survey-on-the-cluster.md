---
title: "Le suivi complet sur le cluster"
chapter: 8
status: written
sources:
  - code/src/survey/detect_drive.py
  - code/cluster/detect_drive.sbatch
---

Jusqu'ici, les modèles n'ont entendu que des échantillons : 264 extraits de 20 minutes.
Quand une génération est assez bonne, elle tourne sur **tous** les enregistrements :
environ 16 200 fichiers d'une heure sur quatre disques. C'est de l'inférence, pas une
expérience, mais c'est long : des jours par disque sur un portable, quelques heures sur un
nœud du cluster MeSU. Ce chapitre fait les deux et ramène les résultats dans une seule
paire de tables.

Dans ce chapitre, vous allez :

- lancer une génération sur un disque entier, lu sur place,
- comprendre la liste de fichiers figée et pourquoi un calcul peut s'arrêter et reprendre à tout moment,
- copier un disque sur le cluster et le traiter en tâche Slurm,
- reconstruire les tables d'événements et leurs seuils par classe.

## Chaque enregistrement, lu sur place

```bash | Un disque entier sur le portable (depuis code/, le disque branché)
# fichiers, heures, fait / à faire
python src/survey/detect_drive.py --drive D1 --dry-run
python src/survey/detect_drive.py --drive D1 --limit 20  # test de vitesse
python src/survey/detect_drive.py --drive D1             # tout le disque
```

Rien n'est copié : BirdNET lit les fichiers WAV sur le disque et seuls des CSV sont écrits
sur l'ordinateur. Le modèle est `generations/gen_K/model.tflite` avec K =
`drive_detection.gen` (3 aujourd'hui) ; les résultats vont dans `drive_detection.dir`
(`data/survey/full/gen_3/`), si bien que le suivi de chaque génération reste à part.

::: tip
BirdNET tourne uniquement sur le processeur, jusqu'à `threads` fichiers à la fois, chaque
processus prenant environ 1 Go de mémoire. Réglez `threads` et `batch_size` après le test
`--limit 20`. Si un processus meurt faute de mémoire, BirdNET attend indéfiniment : après
`stall_min` minutes sans fichier terminé, le calcul s'arrête ; baissez alors `--threads` et
relancez.
:::

## Des listes de fichiers figées

Au premier passage sur un disque, ses enregistrements sont listés avec les mêmes motifs
de fichiers que `sample_clips.py`, la durée de chaque fichier lue dans son en-tête et le
partage de son site copié depuis `sites.csv`. La liste est figée dans
`files/<disque>_files.csv` et réutilisée. Si les sites trouvés appartiennent à un autre
disque dans `sites.csv`, le calcul s'arrête : ce n'est pas le bon disque.

Un fichier qui a un résultat brut est sauté : vous pouvez arrêter à tout moment (Ctrl-C,
débrancher le disque) et relancer la même commande. Les fichiers en échec sont listés et
réessayés au passage suivant.

## Calculer sur MeSU

Le cluster a besoin de ses propres copies (le chapitre 2 a installé le code et
l'environnement). Pour chaque disque, copiez l'audio depuis le portable, puis soumettez
une tâche depuis le cluster :

```bash | Un disque sur le cluster
# sur le portable, le disque branché (reprend où il s'est arrêté)
rsync -av --partial --prune-empty-dirs --include='*/' --include='*.wav' \
    --exclude='*' <drive root>/ \
    <user>@login.mesu.sorbonne-universite.fr:/scratch/<user>/beca/audio/D4/
# sur le cluster, dans $HOME/becaProject/code
sbatch --export=ALL,DRIVE=D4,EXTRA="--limit 64" cluster/detect_drive.sbatch
# tout le disque
sbatch --export=ALL,DRIVE=D4 cluster/detect_drive.sbatch
# suivre
myqueue; tail -f logs/beca_detect_<jobid>.out
```

Une tâche est un disque sur un nœud « thin » entier : 64 cœurs, 23 heures maximum, qui
lance `detect_drive.py --root $SCRATCH/beca/audio/$DRIVE --threads 64`. Soumettez d'abord
la courte tâche `--limit 64` : son journal donne la vitesse. Une tâche qui atteint sa
limite de temps, ou qui démarre avant la fin de la copie, est simplement soumise à
nouveau ; elle reprend où elle s'était arrêtée. Sur MeSU, le suivi a tourné à environ 2 s
par heure d'audio ; il a utilisé environ 1 300 des 30 000 heures-cœur annuelles du projet.

```bash | Rapatrier les résultats (sur le portable, depuis code/)
REMOTE=<user>@login.mesu.sorbonne-universite.fr
rsync -av $REMOTE:becaProject/code/data/survey/full/gen_3/ \
    data/survey/full/gen_3/
python src/survey/detect_drive.py --post-only
```

::: warning
`$SCRATCH` est purgé après trois mois et jamais sauvegardé. Supprimez
`$SCRATCH/beca/audio/<disque>` une fois ses résultats rapatriés ; les originaux restent sur
les disques. Les changements de code vont du portable à git puis `git pull` sur le
cluster ; le journal de la tâche affiche le commit utilisé.
:::

## Tables et seuils par classe

Chaque passage reconstruit `events.csv` et `file_summary.csv` à partir de tous les disques
déjà traités. Les fenêtres à partir de `drive_detection.min_conf` (0,5) sont fusionnées
comme au chapitre 5 ; puis une classe listée dans `min_event_conf` ne garde un événement
que si sa meilleure fenêtre atteint le seuil de la classe :

```python | Seuils par classe sur les événements (detect.py: post)
for label, label_windows in windows.items():
    for event in merge_windows(label_windows, gap):
        if max(event["confs"]) >= min_event_conf.get(label, min_conf):   # ①
            clip_events.append((label, event))
```

① Les fenêtres sont toujours fusionnées à partir de 0,5 ; seule la meilleure fenêtre de
l'événement est comparée au seuil de la classe. Aujourd'hui les seuils sont cri 0,9 (du
premier audit, où les cris sous 0,9 étaient souvent faux) et chant 0,7 (de l'audit de
gen 3) ; le chevrotement garde 0,5 (chapitre 9).

| Fichier (`drive_detection.dir`) | Contient |
|---|---|
| `files/<disque>_files.csv` | la liste de fichiers figée : file_id, site, split, drive, start, duration_s, rel_path |
| `raw/<file_id>.BirdNET.results.csv` | chaque fenêtre ≥ `raw_min_conf` |
| `raw/run_params.csv` | modèle, recouvrement et `raw_min_conf` des résultats bruts |
| `events.csv` | un événement gardé par ligne, avec son `event_time` absolu (début du fichier + start_s) |
| `file_summary.csv` | une ligne par fichier × classe, zéros et durée du fichier compris |

Le suivi de gen 3 couvre 16 231 fichiers (16 215 h) et garde 10 966 événements : 4 058
cris, 4 066 chevrotements, 2 842 chants (HISTORY.md).

::: note
`--post-only` reconstruit les tables à partir des scores enregistrés : un nouveau seuil
n'a jamais besoin des disques ni du cluster. Un modèle, un recouvrement ou un
`raw_min_conf` différents ne correspondraient plus aux scores enregistrés : le script
s'arrête, et `--force` (ou un autre `drive_detection.dir`) est la porte de sortie.
:::

## En résumé

- `detect_drive.py` lance une génération sur chaque enregistrement d'un disque, lu sur place.
- Les listes de fichiers sont figées par disque ; les calculs reprennent fichier par fichier.
- Sur MeSU, une tâche Slurm traite un disque sur un nœud de 64 cœurs en quelques heures.
- `--post-only` reconstruit les événements avec les seuils par classe à partir des scores enregistrés.

## Pour aller plus loin

- `python src/survey/detect_drive.py --help` ; les commentaires en tête de
  `cluster/detect_drive.sbatch` ; l'étape 11 du README.
- Le chapitre 9 audite ces événements ; le chapitre 11 les montre dans le tableau de bord.
