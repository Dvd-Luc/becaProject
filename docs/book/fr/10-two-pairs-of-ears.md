---
title: "Deux paires d'oreilles"
chapter: 10
status: written
sources:
  - code/src/survey/make_review_packs.py
  - code/src/survey/import_verdicts.py
  - code/src/survey/viz_assets/review_pack.html
---

Jusqu'ici, chaque verdict venait d'une seule personne. En décembre 2026, des râles d'eau
ont été entendus parmi les événements étiquetés chant : une confusion qu'une seule
personne peut répéter cent fois sans s'en apercevoir. La réponse a été une seconde écoute,
indépendante, par l'équipe : chaque événement d'audit de la génération actuelle, les
anciens verdicts de chant et les annotations XC de chant, chacun jugé à l'aveugle par
**deux personnes différentes**, sans rien à installer. Ce chapitre construit ces lots de
revue et rapatrie les réponses.

Dans ce chapitre, vous allez :

- construire les lots et comprendre comment deux séries partagent leurs éléments,
- voir ce que voit un évaluateur, et ce qui reste caché,
- importer les réponses : consensus, désaccords et arbitrage,
- mesurer l'accord entre évaluateurs,
- garder les noms des évaluateurs hors de git.

## Ce qui va dans les lots

| Source | Éléments | Pourquoi |
|---|---|---|
| `audit` | chaque événement des files d'audit de la génération actuelle, jugé ou non | la précision avec deux jugements |
| `recheck` | les éléments du suivi que vous avez étiquetés chant dans les autres files (jamais la file test) | le doute sur les râles d'eau |
| `xc` | les annotations XC étiquetées chant (intervalle ± `review.context_s`) | les étiquettes d'entraînement elles-mêmes |

Les trois sont mélangées : un évaluateur ne peut pas les distinguer. En tout, 2 331
éléments (2 025 d'audit, 185 chants du suivi, 121 chants XC) sont partis dans 24 lots
d'environ 195 : 4 662 jugements.

## Lots, séries et conflits

```bash | Construire les lots (depuis code/)
# lots, tailles, partages
python src/survey/make_review_packs.py --dry-run
# figer les lots, écrire les pages
python src/survey/make_review_packs.py
```

Deux séries (`review_packs.copies` : 2) contiennent chacune chaque élément une fois :
A01, A02, ... et B01, B02, .... Les deux sont découpées dans un même ordre mélangé, la
série B décalée d'un demi-lot :

```python | Deux séries depuis un même ordre mélangé (make_review_packs.py: build_series)
keys = sorted(keys)
random.Random(seed).shuffle(keys)                                   # ①
n_packs = ceil(len(keys) / per_pack)
for k in range(copies):
    letter = chr(ord(first_letter) + k)
    shift = round(k * per_pack / copies) % max(1, len(keys))        # ②
    order = keys[shift:] + keys[:shift]
    for j in range(n_packs):
        chunk = order[j * per_pack:(j + 1) * per_pack]
        random.Random(f"{seed}-{letter}{j + 1:02d}").shuffle(chunk)  # ③
        packs[f"{letter}{j + 1:02d}"] = chunk
```

① Un seul mélange avec graine (`review.seed`) : les lots se reconstruisent à l'identique.

② La série B commence un demi-lot plus loin : chaque lot B partage environ la moitié de
ses éléments avec exactement deux lots A, et deux lots d'une même série ne partagent rien.

③ Chaque lot est encore mélangé, pour que les éléments partagés ne soient pas dans le même ordre.

Chaque page nomme les deux lots avec lesquels elle partage des éléments, et la feuille
d'inscription (`suivi_lots.xlsx`) signale un évaluateur qui prendrait les deux. Les lots
sont figés dans `review_packs.dir/<lot>.csv` ; `--force` les redécoupe, et seulement tant
qu'aucune réponse n'est revenue.

## Ce que voit un évaluateur

Chaque lot est **un seul fichier HTML**, audio compris, qui s'ouvre hors ligne par
double-clic sur un ordinateur ou un téléphone. Il montre l'extrait, son spectrogramme et
l'intervalle à juger, sous un numéro d'élément du lot. Les réponses sont Chevrotement,
Chant, Cri, Autre son, Râle d'eau et Incertain, avec les touches `1` à `6` ; la page les
garde dans le navigateur et exporte un petit CSV.

::: warning
Les pages sont aveugles exprès : jamais l'identifiant de l'élément, le site, la date, la
classe prédite, le score ou votre verdict précédent, et jamais une position. La
correspondance entre élément du lot et événement reste dans le CSV figé sur votre
ordinateur. Un test vérifie les 24 pages partagées (chapitre 12).
:::

## Importer les réponses

```bash | Importer les exports reçus (depuis code/)
cp verdicts_A01.csv data/survey/review/packs/received/
python src/survey/import_verdicts.py \
    data/survey/review/packs/received/verdicts_*.csv --dry-run
python src/survey/import_verdicts.py \
    data/survey/review/packs/received/verdicts_*.csv
```

Chaque ligne est vérifiée contre son lot figé et écrite dans le journal d'import
(`verdicts_log.csv`). La première réponse d'un élément attend. La seconde, d'une autre
personne, tranche :

```python | Consensus ou désaccord (import_verdicts.py: main)
values = {stored_of(answer["verdict"]) for answer in mine}          # ①
if len(values) == 1:
    entry["status"], consensus = "agreed", values.pop()             # ②
    ...  # appended to the item and its linked event: pack:<A>+<B>@<time>
else:
    entry["status"] = "disputed"                                    # ③
    ...  # Unsure appended: disputed:<A>+<B>@<time>
```

① Un râle d'eau est enregistré comme Autre son (Noise) : la liste des classes ne grandit pas.

② L'accord l'emporte, quel qu'ait été votre verdict. Pour un élément XC, une étiquette
changée est réécrite dans son fichier d'étiquettes et consignée dans `corrections.csv`.

③ Un désaccord rend l'élément Incertain : tous les scripts l'écartent jusqu'à l'arbitrage.

Une seconde réponse signée du nom de la première (casse et accents ignorés) est consignée
comme `same reviewer` et n'est pas comptée. Réimporter les mêmes fichiers n'ajoute rien.

::: note
Un verdict copié de gen 2 (chapitre 9) porte sur le même audio : l'événement de gen 2 est
*lié* à l'élément de gen 3 et reçoit le même consensus.
:::

## Compléments et arbitrage

```bash | À la fin (depuis code/)
python src/survey/make_review_packs.py --refill --dry-run
python src/survey/make_review_packs.py --refill
python src/survey/make_review_packs.py --arbitration --arbiter "NOM"
```

`--refill` place les éléments qui n'ont toujours pas deux réponses différentes, une fois
tous leurs lots revenus, dans de nouveaux lots (C01, ...), chacun nommant qui ne doit pas
le prendre. `--arbitration` rassemble les désaccords dans une page pour l'arbitre, **non**
aveugle : elle montre les deux réponses. Son export repasse par `import_verdicts.py` comme
les autres et est enregistré comme `arbitrated:<code>@<heure>`.

## L'accord entre évaluateurs

Chaque import affiche, et écrit dans `packs/agreement.csv`, l'accord par paire
d'évaluateurs et global : la part de réponses identiques (intervalle de Wilson à 95 %) et
le kappa de Cohen, accord corrigé du hasard (bootstrap sur les éléments,
`review_packs.boot` tirages). Après les 9 premiers lots : 284 éléments avec deux réponses,
96 % d'accord [93 ; 98], kappa 0,94 [0,91 ; 0,97], 12 désaccords. Et 11 de vos 64
étiquettes de chant ont été entendues comme un autre son par les deux évaluateurs.

## Codes des évaluateurs et confidentialité

Les noms des évaluateurs n'entrent jamais dans git. Chaque nom saisi reçoit un code
(R01, R02, ...) dans `packs/reviewers.csv`, ignoré par git comme `packs/received/` (les
exports tels que reçus). Chaque fichier versionné contient des codes ; seuls les pages, la
feuille d'inscription et la console montrent les noms. La garde des commits refuse un nom
qui passerait (chapitre 12).

| Fichier | Contient | Dans git |
|---|---|---|
| `packs/<lot>.csv` | le lot figé : élément, file, événement lié, découpe audio | oui |
| `packs/verdicts_log.csv` | chaque réponse importée, statut, code de l'évaluateur | oui |
| `packs/agreement.csv` | accord et kappa par paire | oui |
| `packs/reviewers.csv` | code ↔ nom | **non** |
| `packs/received/` | les exports tels que reçus | **non** |
| `results/survey/review_packs/*.html` | les pages partagées | **non** (audio inclus) |

## En résumé

- Chaque élément est jugé à l'aveugle par deux personnes différentes, dans deux séries de lots décalées.
- L'accord l'emporte sur votre verdict ; un désaccord devient Incertain jusqu'à l'arbitrage.
- Accord et kappa mesurent la reproductibilité des verdicts.
- Les noms restent sur le portable ; git ne voit que des codes.

## Pour aller plus loin

- Le `--help` de `make_review_packs.py` et `import_verdicts.py` ; l'étape 12 du README,
  « Review packs ».
- Le chapitre 9 pour les files d'audit que les lots rejugent ; le chapitre 12 pour les
  tests qui rejouent tout cet import dans un bac à sable.
