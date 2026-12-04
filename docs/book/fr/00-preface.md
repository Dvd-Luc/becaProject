---
title: "Préface"
chapter: 0
status: written
sources: []      # an overview: README.md and HISTORY.md change every session, so not tracked
---

Ce livre est le manuel de becaProject : une chaîne de traitement de recherche qui
retrouve la bécassine des marais (*Gallinago gallinago*) dans une saison d'enregistrements
de terrain. Des enregistreurs installés sur 88 sites ont écouté deux heures chaque soir de
mars à juin, soit environ 16 200 heures d'audio, bien trop pour tout écouter. Un
classificateur BirdNET, réentraîné pour trois sons de la bécassine (**chevrotement**,
**chant** et **cri**), écoute à notre place, et des personnes vérifient ce qu'il dit.

Vous reprenez le projet, ou vous le rejoignez. Vous devez savoir lancer chaque étape,
comprendre pourquoi elle est construite ainsi, et la modifier sans casser les résultats
déjà acquis. Ce livre vous guide dans l'ordre où le travail a été fait.

Dans cette préface, vous allez :

- voir toute la chaîne sur une page,
- apprendre les conventions des chapitres,
- découvrir les trois règles qui protègent les résultats.

## La chaîne sur une page

Les étapes sont reliées par des fichiers, pas par le code : chaque script lit les
fichiers écrits par le précédent et écrit les siens, si bien qu'on peut relancer une
étape seule.

| Étape | Script | Ce qu'elle produit | Chapitre |
|---|---|---|---|
| Téléchargement | `recording_fetch_xc.py` | enregistrements Xeno-canto + métadonnées | 3 |
| Annotation | `annotator.py` | fichiers d'étiquettes Audacity | 3 |
| Extraits | `make_training_clips.py` | extraits d'entraînement de 3 s par classe | 3 |
| Plis | `make_folds.py` | plis de validation croisée groupés par auteur | 4 |
| Suivi | `sample_clips.py` | plans par disque, sites train / heldout, extraits de 20 min | 5 |
| Détection | `detect.py` | fenêtres BirdNET, événements, résumés | 5 |
| Revue | `review.py` | verdicts sur les détections | 6 |
| Générations | `make_generation.py` | un modèle réentraîné sur les verdicts de terrain | 6 |
| Évaluation | `evaluate.py` | comparaisons sur trois jeux de test | 7 |
| Suivi complet | `detect_drive.py` | tous les enregistrements analysés (cluster) | 8 |
| Audit | `audit_events.py` | précision des événements du suivi complet | 9 |
| Revue d'équipe | `make_review_packs.py`, `import_verdicts.py` | deux réponses à l'aveugle par élément | 10 |
| Tableau de bord | `build_viz.py` | une page locale pour explorer la saison | 11 |

Le chapitre 1 présente l'oiseau et le suivi, le chapitre 2 prépare votre machine, et le
chapitre 12 montre les outils qui gardent le projet en bonne santé (tests, garde des
commits, outil d'état et rapport d'avancement). L'annexe A décrit chaque format de
fichier, l'annexe B la configuration.

## Conventions

- Les **commandes** se lancent depuis `code/`, avec l'environnement virtuel actif
  (`source ../.becavenv/bin/activate`). Tous les chemins des commandes et de la
  configuration sont relatifs à `code/`.
- **Essayer d'abord** : la plupart des scripts acceptent `--dry-run`, qui montre ce qui se
  passerait sans rien écrire. Lancez-le avant la vraie commande.
- **Reprise** : les scripts sautent les sorties déjà présentes ; `--force` les refait. Les
  échantillons et les plans sont figés en CSV à la première utilisation puis réutilisés
  tels quels.
- Les **chiffres** viennent de `HISTORY.md` le jour où le chapitre a été écrit. HISTORY.md
  est le registre de ce qui a été fait ; en cas d'écart, c'est lui qui a raison.
- **Encadrés** : une *Note* donne le contexte, une *Astuce* un moyen plus rapide ou plus
  sûr, un *Attention* ce qui abîmerait les résultats ou la confidentialité.
- Le livre existe en anglais et en français ; les deux disent la même chose.

## Trois règles qui protègent les résultats

::: warning
**Les positions des micros ne quittent jamais cet ordinateur.** Les enregistreurs sont sur
des sites de nidification de la bécassine. Les positions ne sont jamais affichées,
versionnées ni envoyées en ligne : le dossier des données géographiques, le tableau de bord
et les pages de revue restent hors de git.
:::

::: warning
**Les sites heldout et les jeux de test restent aveugles.** Les sites sont partagés une
fois pour toutes entre *train* et *heldout*. Seuls les verdicts des sites train peuvent
entraîner un modèle ; les sites heldout et les jeux de test servent seulement à mesurer.
Un élément de test n'est jamais rejugé une fois les résultats connus.
:::

::: warning
**Les noms des évaluateurs n'entrent jamais dans git.** Les membres de l'équipe
apparaissent sous des codes (R01, R02 ...) ; la table qui relie codes et noms reste sur
l'ordinateur portable.
:::

La garde des commits du chapitre 12 refuse un commit qui enfreint la première ou la
troisième règle ; les tests vérifient la deuxième.

## Où chercher d'autre

- `README.md` : la référence, étape par étape, avec toutes les options.
- `HISTORY.md` : ce qu'est chaque modèle et chaque jeu de données, et tous les résultats.
- Le `--help` de chaque script : son mode d'emploi (usage, ce qu'il lit et écrit).
- Le rapport d'avancement (`results/report/progress_full.pdf`) : où en sont les choses.

## Garder ce livre à jour

Chaque chapitre liste les fichiers qu'il explique. Quand l'un d'eux change, le chapitre
est signalé comme *périmé* en fin de séance de travail, et `/book <chapitre>` dans Claude
Code le met à jour, d'abord en anglais, puis en français.

## En résumé

- La chaîne est une suite de scripts reliés par des fichiers ; chaque étape se relance seule.
- Lancez les commandes depuis `code/`, essayez `--dry-run` d'abord, et fiez-vous à
  HISTORY.md pour les chiffres.
- Ne sortez jamais positions ni noms de l'ordinateur, et ne laissez jamais des données
  heldout entraîner un modèle.
