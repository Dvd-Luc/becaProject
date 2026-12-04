---
title: "Mise en place"
chapter: 2
status: written
sources:
  - code/src/common/config.py
  - code/cluster/requirements.txt
  - pyproject.toml
---

Avant de lancer quoi que ce soit, trois choses doivent être en place : un environnement
Python avec BirdNET, la configuration du projet et son unique règle sur les dossiers, et
les outils qui protègent le projet des erreurs. Si vous traitez des disques entiers, il
vous faut aussi un accès au cluster de calcul MeSU.

Dans ce chapitre, vous allez :

- créer l'environnement virtuel et vérifier qu'il fonctionne,
- savoir ce qui est dans git et ce qui n'y entre jamais,
- comprendre le fichier de configuration et pourquoi toute commande se lance depuis `code/`,
- lancer les tests et installer la garde des commits,
- préparer votre accès au cluster MeSU.

## L'environnement virtuel

Le projet utilise un seul environnement virtuel Python 3.12, `.becavenv/`, à la racine
du dépôt. Il contient `birdnet_analyzer` 2.4, que les scripts appellent par
`python -m birdnet_analyzer.train` et `python -m birdnet_analyzer.analyze`, ainsi que la
pile scientifique et les outils.

```bash | Créer l'environnement (depuis la racine du dépôt)
python3 -m venv .becavenv && source .becavenv/bin/activate
pip install birdnet-analyzer==2.4.* numpy soundfile matplotlib pyyaml \
    requests sounddevice pdoc
pip install pytest ruff pandas jinja2 markdown-it-py mdit-py-plugins \
    weasyprint pypdfium2 openpyxl
```

Activez-le dans chaque nouveau terminal avec `source .becavenv/bin/activate`. Le
téléchargement depuis Xeno-canto demande aussi une clé d'API, sur la page de votre
compte : `export XC_API_KEY="votre_clé"`.

## Ce qui est dans git, et ce qui n'y entre jamais

| Dans git | Jamais dans git |
|---|---|
| code, configuration, documentation, ce livre | audio (`*.wav`, `*.mp3`, `*.flac`) et images |
| fichiers d'étiquettes, files de revue et verdicts | modèles (`*.tflite`) |
| CSV de résultats (comparaisons, audits, métriques) | positions des micros (`code/data/geo/`) |
| plans figés et jeux de test | le tableau de bord et les pages des lots de revue |
| | la table des noms des évaluateurs et les exports reçus |

::: warning
Les modèles ne sont pas dans git : sauvegardez vous-même `models/final/` et
`generations/`. Perdre `gen_K/model.tflite` oblige à réentraîner, et un modèle
réentraîné n'est pas le même modèle.
:::

## Une configuration, une section par étape

Tous les réglages sont dans `code/config/project.yaml`, une section par étape (`survey`,
`detection`, `review`, `generations`, `drive_detection`, `review_packs`, `viz`, ...).
L'annexe B décrit chaque section. Les scripts la lisent par une petite fonction :

```python | Toute la configuration, lue d'un coup (src/common/config.py: load)
def load(path="config/project.yaml"):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))   # ①
```

① Le chemin par défaut, et chaque chemin *contenu* dans le fichier, est relatif au
dossier d'où vous lancez le script. Ce dossier est toujours `code/`.

Les options de la ligne de commande ne font que remplacer un réglage ou choisir un
sous-ensemble (un disque, un partage, une génération). Les scripts d'entraînement du
chapitre 4 sont l'exception : ils prennent tout en options.

::: warning
`annotator.py` refuse les clés inconnues dans ses sections (`viewer`, `annotator`,
`annotator_xc_test`). Une clé ajoutée là doit aussi être ajoutée à sa classe `Config`.
:::

## Tout lancer depuis code/

```bash | Le début de chaque séance
cd becaProject
source .becavenv/bin/activate
cd code
```

Trois conventions valent pour tous les scripts :

- `--dry-run` montre ce qui se passerait sans rien écrire. Lancez-le d'abord.
- Les sorties existantes sont sautées : un traitement arrêté peut être relancé ;
  `--force` les refait.
- Échantillons, plans et jeux de test sont figés en CSV à la première utilisation puis
  réutilisés tels quels. Si leurs réglages changent, le script s'arrête plutôt que de
  mélanger l'ancien et le nouveau.

Chaque script s'explique lui-même : `python src/survey/detect.py --help` affiche sa
docstring, avec des exemples et les fichiers qu'il écrit.

## Tests, lint et garde des commits

```bash | Vérifier le projet (depuis la racine du dépôt)
pytest                          # une ligne de résumé quand tout va bien
ruff check code/src code/tests  # style et bugs courants
# une fois : garder chaque commit
python code/src/tools/check_commit.py --install
```

`pytest` tourne en moins d'une minute et n'affiche qu'une ligne quand tout passe. La garde
des commits fait refuser à git un commit qui publierait le nom d'un évaluateur, des
coordonnées, de l'audio ou d'autres fichiers privés. Le chapitre 12 explique les deux.

## Accès au cluster MeSU

Sur le portable, un disque entier prend des jours ; sur un nœud de 64 cœurs du cluster
MeSU de Sorbonne Université, quelques heures. Le cluster est un autre ordinateur : il lui
faut sa propre copie du code, du modèle, un environnement Python et l'audio.

```bash | Mise en place, une fois (portable, puis nœud de connexion du cluster)
# sur le portable, si vous n'avez pas de clé
ssh-keygen
ssh-copy-id <user>@login.mesu.sorbonne-universite.fr
ssh <user>@login.mesu.sorbonne-universite.fr
# sur le cluster
git clone <URL du dépôt> $HOME/becaProject
module load python/3.12
python -m venv $HOME/becavenv && source $HOME/becavenv/bin/activate
pip install -r $HOME/becaProject/code/cluster/requirements.txt
mkdir -p $HOME/becaProject/code/logs $SCRATCH/beca/audio
```

`cluster/requirements.txt` fixe les versions utilisées sur le portable, pour que les deux
machines calculent les mêmes résultats. Le chapitre 8 couvre la copie d'un disque et le
lancement des calculs.

::: note
Le nœud de connexion sert seulement à la mise en place, aux copies et à soumettre des
calculs : un processus lourd y est tué. Le vrai travail tourne en tâches Slurm
(chapitre 8).
:::

## En résumé

- Un seul environnement virtuel, `.becavenv/`, à la racine du dépôt.
- Code, configuration et CSV de résultats sont dans git ; audio, images, modèles,
  positions et noms n'y sont jamais.
- Un fichier de configuration, une section par étape ; toute commande se lance depuis `code/`.
- `pytest` et la garde des commits protègent le projet ; le cluster a sa propre mise en place.

## Pour aller plus loin

- README, « Setup » et « Configuration » ; l'annexe B pour chaque clé de configuration.
- Le chapitre 8 pour le calcul sur le cluster ; le chapitre 12 pour les tests et la garde.
