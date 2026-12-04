---
title: "Auditer les détections"
chapter: 9
status: written
sources:
  - code/src/survey/audit_events.py
---

Le suivi complet (chapitre 8) a produit environ onze mille événements. Certains sont
faux, et personne ne peut tous les écouter. L'audit en écoute un échantillon aléatoire,
choisi pour que les réponses se ramènent à tous les événements : combien des
chevrotements sont vraiment du chevrotement, à quels scores, sur quels sites. Une
seconde étape, le contrôle de présence, pose une question plus simple, site par site :
la classe est-elle là ?

Dans ce chapitre, vous allez :

- tirer un échantillon aléatoire stratifié d'événements et le figer,
- découper les extraits audio et les juger à l'aveugle,
- transformer les verdicts en précision pondérée avec des intervalles par bootstrap sur les sites,
- faire le contrôle de présence, site par site.

## Strates et tailles d'échantillon

Les événements diffèrent beaucoup d'une classe, d'un site et d'un score à l'autre : on
**stratifie** donc l'échantillon : les événements sont groupés, et un nombre fixe est tiré
au hasard dans chaque groupe.

```bash | Tirer l'échantillon d'audit d'un disque (depuis code/)
# strates, populations
python src/survey/audit_events.py sample --drive D1 --dry-run
python src/survey/audit_events.py sample --drive D1  # tirer et figer
```

`review.audit_strata` choisit les groupes. Par défaut, `site_bin` croise classe × site ×
tranche de score (`review.audit_bins` : 0,5 ; 0,7 ; 0,9 ; 1,0), avec
`audit_per_site_bin` événements chacune, pour que chaque site soit entendu à des scores
bas et élevés. `bin` (classe × tranche) a servi pour le premier disque, D4 ;
`--per-stratum N` remplace le nombre pour un disque. Une strate plus petite est prise en
entier. Le tirage a pour graine `review.seed` et le disque.

L'échantillon et les populations des strates sont figés dans `audit_<disque>_queue.csv`
et `audit_<disque>_strata.csv`. Si les événements changent sous un échantillon figé
(autre seuil, autre modèle), le script s'arrête ; `--force` refait le tirage, et seulement
tant que rien n'est jugé.

::: note
Chaque génération a ses propres files d'audit : `audit_<disque>` pour gen 2,
`audit_gen<K>_<disque>` ensuite. À partir de gen 3, un événement tiré qu'un audit d'une
génération précédente a déjà jugé (même fichier et classe, début à moins de 1,5 s) reçoit
ce verdict par copie, marqué `copied:<file>@<heure>` : le même audio, déjà jugé à l'aveugle.
:::

## Découper les extraits

```bash | Découper l'audio des événements en file (là où est l'audio)
# test
python src/survey/audit_events.py cut --drive D1 --root /mnt/d --limit 3
python src/survey/audit_events.py cut --drive D1 --root /mnt/d
```

Chaque événement est écrit en petit extrait WAV avec `review.context_s` (10 s) de chaque
côté, dans `drive_detection.dir/audit/snippets/`. Lancez-le là où est l'audio : sur le
portable avec le disque branché, ou sur le cluster avec `--root $SCRATCH/beca/audio/<disque>`.
Le premier découpage prend aussi les candidats du contrôle de présence (plus bas) : un
disque n'est nécessaire qu'une fois.

## Juger à l'aveugle

```bash | Juger l'échantillon d'audit (depuis code/)
python src/survey/review.py --queue audit --drive D1
```

La fenêtre ne montre ni la classe prédite ni le score : vous dites ce que vous entendez,
avec les mêmes touches qu'au chapitre 6. Les verdicts vont dans
`audit_<disque>_judgments.csv`.

::: warning
L'audit couvre les sites train **et** heldout. Ses verdicts heldout mesurent ; seuls ses
verdicts des sites train peuvent un jour entraîner un modèle, et `make_generation.py`
l'impose (chapitre 6). Les événements heldout de gen 2 forment aussi le troisième jeu de
test (chapitre 7).
:::

## Précision pondérée et bootstrap par site

Un événement est juste quand le verdict est sa classe prédite ; Incertain est écarté.
Chaque strate compte pour sa population, pas pour le nombre d'événements jugés :

```python | Précision pondérée par population (audit_events.py: precision)
correct, judged = Counter(), Counter()
for item in items:
    key = (item["drive"], item["stratum"])
    judged[key] += 1
    correct[key] += item["verdict"] == item["predicted"]
used = [key for key in keys if judged[key]]                             # ①
total = sum(population[key] for key in used)
return sum(population[key] * correct[key] / judged[key]                 # ②
           for key in used) / total, missing
```

① Les strates sans verdict utilisable sont écartées des poids, et comptées comme `missing`.

② Une strate de 1 000 événements dont 8 jugés compte 1 000 fois sa précision : le
résultat estime la précision de *tous* les événements, pas celle de l'échantillon.

L'intervalle à 95 % vient d'un bootstrap qui tire au hasard des **sites** à l'intérieur de
chaque disque (`review.audit_boot`, 1 000 tirages) : les erreurs se concentrent par site
(la plupart des faux chevrotements de gen 2 étaient des hennissements de chevaux sur
quelques sites ; 13 des 24 premières erreurs de cri venaient d'un seul enregistreur) :
ce sont les sites, pas les événements, qui sont les unités indépendantes.

```bash | Le rapport (depuis code/)
python src/survey/audit_events.py report  # tous les sites
# sites heldout seulement
python src/survey/audit_events.py report --split heldout
```

Il écrit la précision par classe × tranche, par classe, par classe sur les événements que
le suivi garde (« kept ») et sur tous (`results/survey/audit_full_gen<K>.csv`), ainsi que
jugés et justes par site (intervalles de Wilson), la confusion entre classe prédite et
verdict, et le statut de présence de chaque site.

![Audit de gen 3 : précision par classe et tranche de score, sites train en creux, heldout pleins](../figures/audit_precision.svg)

Pour gen 3, la précision de tous les événements gardés était de 0,947 [0,915 ; 0,963], et
0,937 [0,871 ; 0,964] sur les sites heldout. Le chant entre 0,5 et 0,7 était surtout autre
chose (0,39 sur les sites train) : c'est pourquoi le suivi ne garde le chant qu'à partir de
0,7 (chapitre 8).

::: tip
Dès qu'une génération s'est entraînée sur des verdicts d'audit des sites train, sa
précision sur ces sites est optimiste : elle a déjà entendu ces sons. Donnez le chiffre
heldout (`--split heldout`).
:::

## Présence par site

La précision dit combien de fois un événement est juste. Elle ne dit pas si l'oiseau est
sur un site donné : un site peut reposer sur un ou deux événements. Le contrôle de
présence tranche, pour les classes de `review.presence_labels` (chevrotement, chant) :

```bash | Le contrôle de présence (depuis code/)
python src/survey/audit_events.py presence --drive D1 --dry-run
python src/survey/audit_events.py presence --drive D1
python src/survey/review.py --queue presence --drive D1
```

Pour chaque site et classe ayant des événements mais pas encore de verdict qui confirme,
les meilleurs événements non jugés sont mis en file, jusqu'à `presence_per_site` (5) par
site. Un site devient **present** (au moins un événement confirmé), **not confirmed**
(tous les événements jugés étaient autre chose) ou **not judged**. Un site et une classe
confirmés par une génération précédente restent présents et ne sont plus jamais mis en
file. Les statuts sont dans `results/survey/presence_full_gen<K>.csv`.

| Fichier | Contient | Écrit par | Lu par |
|---|---|---|---|
| `audit_<disque>_queue.csv` (ou `audit_gen<K>_...`) | l'échantillon figé, avec les décalages des extraits | `audit_events.py sample` | `review.py`, `report`, les lots |
| `audit_<disque>_strata.csv` | type, strate, population, tirés | `sample` | `report`, le tableau de bord |
| `presence_<disque>_queue.csv` | le contrôle de présence figé | `presence` | `review.py`, `report` |
| `audit_full_gen<K>*.csv` | précision, comptes par site, confusion | `report` | HISTORY.md, tableau de bord, rapport |

## En résumé

- L'audit est un échantillon aléatoire stratifié d'événements, figé par disque et par génération.
- Les extraits sont découpés une fois là où est l'audio ; le jugement est aveugle.
- La précision est pondérée par la population des strates, avec des intervalles par bootstrap sur les sites.
- Le contrôle de présence confirme chaque classe site par site.

## Pour aller plus loin

- `python src/survey/audit_events.py --help` ; l'étape 12 du README.
- Le chapitre 10 ajoute une seconde paire d'oreilles à ces verdicts ; le chapitre 11
  montre précision et présence dans le tableau de bord.
