---
title: "Garder le projet en bonne santé"
chapter: 12
status: written
sources:
  - code/tests/conftest.py
  - code/src/tools/check_commit.py
  - code/src/tools/project_status.py
  - code/src/tools/make_report.py
---

Une chaîne de recherche se dégrade sans bruit : un seuil change et un jeu de test dérive,
une fonction est copiée et les copies divergent, un nom se glisse dans un commit. Quatre
outils attrapent ces problèmes avant qu'ils ne vous coûtent un résultat : les tests, la
garde des commits, l'outil d'état et le rapport d'avancement. Aucun n'est sophistiqué ;
ils marchent parce qu'ils tournent à chaque fois.

Dans ce chapitre, vous allez :

- lancer les trois niveaux de tests et lire leur sortie,
- installer la garde des commits et savoir ce qu'elle refuse,
- demander à l'outil d'état où en est chaque étape,
- construire le rapport d'avancement, en version complète et partageable,
- voir comment le projet est mené au quotidien avec Claude Code.

## Les niveaux de tests

```bash | Lancer les tests (depuis la racine du dépôt)
pytest             # niveaux unitaire + données : moins d'une minute
# tout le dépôt, pages des lots, événements refaits depuis le brut
pytest -m slow
pytest -m browser  # tableau de bord et pages des lots dans Chrome sans écran
pytest --lf        # seulement ce qui a échoué la dernière fois
```

| Niveau | Données | Vérifie, par exemple |
|---|---|---|
| unitaire | synthétiques, dans un bac à sable temporaire | fusion des événements, plis par auteur, AP pondérée, import des lots (consensus, désaccords, noms), règles du jeu d'audit figé |
| données | vos données locales (sauté si absentes) | comparaisons versionnées reproduites, jeu d'entraînement de gen 3 refait avec `--as-of`, extraits des seuls sites train, aucun auteur du test XC à l'entraînement, file test jamais rejugée |
| lent | données locales, long | tout le dépôt passe la garde des commits ; les 24 pages de lots partagées ne contiennent rien d'identifiant |
| navigateur | Chrome sans écran (`chrome.exe` de Windows depuis WSL) | le tableau de bord se charge, change de langue et exporte ; son test exact concorde avec scipy |

Les tests sont discrets : quand tout passe, toute la sortie tient en une ligne. Une
comparaison qui échoue donne un nombre et au plus cinq différences, et écrit la liste
complète dans `code/tests/_failures/<nom>.txt`.

C'est le bac à sable qui rend les tests unitaires sûrs : une fixture copie la
configuration en déplaçant chaque dossier de données dans un répertoire temporaire, si
bien qu'un test peut lancer les vrais scripts de bout en bout sans toucher à vos données.

```python | Une configuration qui pointe dans un dossier temporaire (conftest.py)
for section, body in cfg.items():
    for key, value in body.items():
        if key in PATH_KEYS and isinstance(value, str) ...:              # ①
            body[key] = str(tmp_path / section / key)                    # ②
```

① Chaque clé qui désigne un dossier ou un fichier de données (`dir`, `labels_dir`,
`metadata_csv`, ...) ; le gabarit et les bibliothèques du tableau de bord restent en place.

② Chacune est déplacée dans le dossier temporaire du test (un fichier garde son nom).

::: tip
Une vérification faite deux fois a sa place dans `code/tests/`, pas dans un script
jetable : la fois suivante, elle tourne toute seule. `code/tests/data/` contient les
vérifications sur données réelles, `code/tests/browser/` celles des pages (avec
`chrome.py: run_probe`, qui charge une page sans écran et renvoie ce qu'une petite sonde
JavaScript a collecté).
:::

## La garde des commits

```bash | Installer la garde (une fois, depuis code/)
python src/tools/check_commit.py --install  # écrit .git/hooks/pre-commit
python src/tools/check_commit.py --all      # auditer chaque fichier versionné
```

Un hook git est un script que git lance lui-même, ici avant chaque commit, quelle que
soit la personne qui commit. La garde refuse l'audio, les images et les modèles, les
fichiers de Claude, `code/data/geo/` (sauf les contours publics des départements), le
tableau de bord et les pages des lots, les PDF du rapport, la table des évaluateurs et les
exports reçus ; elle cherche aussi dans les **lignes ajoutées** le nom d'un évaluateur
(casse, accents et ordre des mots ignorés, signalé par son code seulement) et des colonnes
de coordonnées. Elle ne dit rien quand tout va bien. Une exception voulue :
`git commit --no-verify`.

## Où en est chaque étape ?

```bash | L'outil d'état (depuis code/)
python src/tools/project_status.py  # toutes les sections
# seulement ce qui demande une action
python src/tools/project_status.py --problems
```

Il lit sans jamais écrire : modèles et caches par génération, fichiers analysés par
disque, avancement de l'audit et de la présence, lots revenus et éléments tranchés,
fichiers qui n'existent que localement. Il liste aussi les sorties plus anciennes que
leurs entrées, par exemple le rapport d'audit plus ancien que les derniers verdicts
(« lancez `audit_events.py report` »), ou le tableau de bord plus ancien que son gabarit.
`--problems` n'affiche rien quand il n'y a rien à faire.

## Le rapport d'avancement

```bash | Construire le rapport (depuis code/)
python src/tools/make_report.py --dry-run
python src/tools/make_report.py
```

Il écrit deux PDF dans `results/report/` : `progress_full.pdf` pour vous (noms des sites,
dernières notes de séance) et `progress_share.pdf` à partager, où chaque nom de site et de
commune devient « site 041 (25) » et où la construction s'arrête s'il en reste un. Les
deux contiennent l'état des lieux, les verdicts dans le temps, jeux d'entraînement et
résultats de test par génération, précision de l'audit, la saison, la revue d'équipe, des
exemples de spectrogrammes et HISTORY.md. `metrics.csv` garde quelques chiffres clés par
date de construction, pour que le rapport montre leur évolution ; `examples.csv` fige la
galerie d'exemples. Les deux CSV sont versionnés, pas les PDF.

::: note
`make_report.py --figures DOSSIER` écrit les graphiques en SVG : les figures de ce livre
en viennent.
:::

## Travailler avec Claude Code

Le projet a été mené avec Claude Code, un assistant d'IA qui travaille dans le terminal.
Vous n'en avez pas besoin, mais si vous l'utilisez, ces éléments comptent :

- `CLAUDE.md` (racine du dépôt, hors de git) est lu au début de chaque séance : ce qu'est
  le projet, les règles, les étapes en bref. Le détail des étapes est dans
  `.claude/notes/`, lu quand une étape est touchée.
- Les **skills** sont des dossiers d'instructions lancés par une commande : `/resume`
  (début de séance : dernières entrées du journal, git, état), `/wrap-up` (fin de séance :
  entrée datée du journal, HISTORY.md, le rapport, chapitres périmés du livre), `/commit`
  (commits étiquetés, tests d'abord), `/new-script`, `/run-stage`, et `/book` (ce livre).
- Le journal de séance `.claude/session-log.md` et HISTORY.md racontent ensemble ce qui a
  été fait et pourquoi.

::: warning
`CLAUDE.md`, `.claude/` et les skills de `~/.claude/` sont locaux, hors de git. Si vous
reprenez le projet sur un autre ordinateur, copiez-les, ou partez de HISTORY.md, du README
et de ce livre.
:::

## En résumé

- `pytest` en moins d'une minute, une ligne quand tout va bien ; `-m slow` et `-m browser`
  pour les longues vérifications.
- La garde des commits tient noms, positions et fichiers lourds hors de git.
- `project_status.py --problems` dit ce qui est périmé ; `make_report.py` montre l'avancement.
- HISTORY.md est le registre ; le rapport et ce livre sont construits à partir du dépôt.

## Pour aller plus loin

- Le `--help` de `check_commit.py`, `project_status.py`, `make_report.py` ; la docstring de
  `code/tests/conftest.py` ; le README, « Tests, commit guard, status, report and book ».
