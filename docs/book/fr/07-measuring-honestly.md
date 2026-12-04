---
title: "Mesurer honnêtement"
chapter: 7
status: written
sources:
  - code/src/survey/evaluate.py
  - code/src/tools/annotation_tools.py
---

Le chapitre 6 a produit une nouvelle génération. Est-elle meilleure ? « Meilleure » cache
trois questions différentes, et aucun jeu de test ne répond à toutes : le chant et le
chevrotement de la bécassine sont rares sur les sites du suivi, si bien qu'un jeu de test
de terrain en contient trop peu pour mesurer le rappel, tandis que les enregistrements
Xeno-canto sont pleins de bécassines mais ne ressemblent pas au terrain. Le projet garde
donc **trois jeux de test**, chacun figé, aucun jamais utilisé pour l'entraînement, et
`evaluate.py` note chaque génération sur exactement les mêmes éléments.

Dans ce chapitre, vous allez :

- savoir à quelle question répond chaque jeu de test, et pourquoi il est construit ainsi,
- comparer des générations et lire le résultat,
- voir comment les résultats sont pondérés et comment leurs intervalles sont calculés,
- apprendre la règle la plus importante : décider ce que « meilleur » veut dire avant de regarder.

## Trois jeux de test, trois questions

| Jeu de test | Éléments | Question | Option du script |
|---|---|---|---|
| Test du suivi | 361 fenêtres de 3 s jugées, issues des 22 sites heldout | Combien de fausses alertes sur le terrain ? | `--testset survey` (par défaut) |
| Test XC | 78 enregistrements Xeno-canto de 60 auteurs jamais utilisés pour l'entraînement | Reconnaît-il les classes chez de nouveaux auteurs ? | `--testset xc` |
| Audit heldout | 150 événements d'audit de gen 2, sur 17 sites heldout | Lesquels des événements de terrain de gen 2 garde-t-il, et sont-ils justes ? | `--testset audit` |

::: note
Le rappel sur le terrain ne peut pas être mesuré : quand les fenêtres de test ont été
tirées, le chevrotement n'était confirmé que sur 2 des 66 sites train et le chant sur 4
(HISTORY.md). Le test XC mesure donc la reconnaissance, le test du suivi mesure les fausses
alertes (qui n'ont pas besoin de bécassines présentes), et l'audit heldout mesure ce qui
arrive aux vraies détections de terrain.
:::

## Le test aveugle du suivi

`review.py --queue test` (chapitre 6) l'a tiré sur les sites heldout : des fenêtres de 3 s
sur la grille de BirdNET, stratifiées par le meilleur score de v0 dans la fenêtre
(`review.test_bins` : 0 ; 0,1 ; 0,35 ; 0,5 ; 0,7 ; 1,0 ; `review.test_per_bin` : 80 par
tranche), jugées sans voir la prédiction. Les fenêtres de score bas sont bien plus
nombreuses que celles de score élevé : chaque fenêtre jugée en représente donc beaucoup,
la population de sa strate divisée par le nombre de fenêtres jugées dans celle-ci.

```python | Chaque fenêtre jugée représente sa strate (evaluate.py: load_survey)
population = {row["stratum"]: int(row["population"])
              for row in read_dicts(review_dir / "test_strata.csv")}
n_judged = Counter(item["stratum"] for item in items)
weights = np.array([population[item["stratum"]] / n_judged[item["stratum"]]
                    for item in items])                                  # ①
...
hours = sum(population.values()) * WIN / 3600                           # ②
```

① Sans ces poids, les rares fenêtres de score élevé compteraient autant que la masse des
fenêtres calmes, et tous les taux seraient fortement biaisés.

② Toutes les fenêtres heldout, jugées ou non, donnent les heures d'audio derrière le jeu de
test (environ 22 h) : les fausses alertes sont comptées par heure de cet audio.

Pour chaque classe, et pour « n'importe quel son de bécassine », `evaluate.py` donne la
précision moyenne (AP), la précision et le rappel aux seuils de
`generations.eval_thresholds` (0,35 ; 0,5 ; 0,7), et les **fausses alertes par heure** :
les fenêtres pondérées jugées comme *autre chose* qu'une classe mais notées au moins *t*
pour elle. Les intervalles viennent d'un bootstrap qui retire les fenêtres au hasard à
l'intérieur de leur strate.

![Fausses alertes par heure au score 0,5, toutes classes, sur le test du suivi](../figures/false_alarms.svg)

C'est l'entraînement sur le terrain qui a rendu le modèle utilisable : les fausses alertes
à 0,5 sont passées de 17,5 par heure (v0) à 0,28 (gen 1), 0,05 (gen 2) et 0,20 (gen 3).

::: warning
Le test du suivi contient 16 fenêtres de cri, 2 de chant et aucune de chevrotement. Son AP
du chant repose sur deux fenêtres et ne veut rien dire ; n'en lisez que le cri et les
fausses alertes.
:::

## Le test XC : des auteurs inconnus

Un modèle peut apprendre le micro et le site d'un auteur plutôt que l'oiseau. Pour mesurer
la reconnaissance sur des sources jamais entendues, le test XC prend des enregistrements
pas encore annotés, d'auteurs absents de toutes les annotations d'entraînement.

```bash | Tirer et annoter l'échantillon de test XC (depuis code/)
python src/tools/annotation_tools.py sample-test \
    --csv data/xc_gallinago_gallinago/metadata.csv \
    --labels-dir data/annotation_labels --dry-run           # voir le tirage
python src/tools/annotation_tools.py sample-test \
    --csv data/xc_gallinago_gallinago/metadata.csv \
    --labels-dir data/annotation_labels                     # le figer
python src/tools/annotator.py --section annotator_xc_test   # l'annoter
```

Le tirage (section `xc_test` de la configuration) remplit trois strates selon l'étiquette
XC `type` : `drum` (jusqu'à 25), `song` (30) et `random` (30). Ces étiquettes sont souvent
fausses : elles ne font qu'enrichir l'échantillon, la vérité est votre annotation. Au plus
`max_per_recordist` (2) enregistrements viennent d'un même auteur, et les auteurs ayant
plus de `max_recordist_recordings` (10) enregistrements non annotés sont écartés, car tous
les enregistrements d'un auteur de test sont perdus pour l'entraînement. L'échantillon et
ses réglages sont figés dans `data/xc_test/sample.csv` et `sample_settings.json` : un
réglage modifié arrête le script, `--force` refait le tirage.

Chaque enregistrement annoté est découpé en une grille de fenêtres de 3 s. Une fenêtre est
positive pour une classe quand une étiquette de cette classe en couvre assez :

```python | Quand une fenêtre est positive pour une classe (evaluate.py: load_xc)
for start, end, label in labels:
    shared = overlap(win_start, win_start + WIN, start, end)
    if shared >= min(TAU, end - start) - 1e-9:          # ①
        positive.add(label)
    elif shared > 0:                                    # ②
        partial.add(label)
```

① La règle de `make_training_clips.py` : au moins 1 s du son (`TAU`), ou le son entier
s'il est plus court.

② Un recouvrement plus faible est ambigu : la fenêtre est écartée pour cette classe
seulement, ni positive ni négative.

Les fenêtres ne sont pas pondérées, et le bootstrap retire au hasard des **auteurs** avec
toutes leurs fenêtres, car les fenêtres d'un même enregistrement ne sont pas indépendantes.

![Précision moyenne sur le test XC par classe, avec intervalles à 95 % sur les auteurs](../figures/xc_ap.svg)

Sur 727 fenêtres (250 positives pour le chevrotement, 216 pour le chant, 75 pour le cri),
gen 3 a gardé le cri et le chevrotement au niveau de gen 2 et amélioré le chant de +0,034
[+0,003 ; +0,095].

::: warning
Les enregistrements du test XC ne vont jamais dans `data/annotation_labels/` : ils sont
annotés dans `data/xc_test/labels/`. L'annotateur normal saute tous les auteurs de test
(`annotator.exclude_csv`), et `make_generation.py` refuse les extraits XC de l'un d'eux.
Gardez-le ainsi, sinon le test ne mesure plus rien.
:::

## Les événements d'audit heldout

L'audit du suivi complet (chapitre 9) a jugé un échantillon aléatoire des événements de
gen 2 sur tous les sites. Ses événements heldout forment un troisième jeu de test : de
vraies détections de terrain, jugées à l'aveugle, sur lesquelles aucun modèle ne s'est
entraîné. Une génération **garde** un événement si sa meilleure fenêtre dans l'événement
atteint le seuil de l'événement ; pour chaque classe, on obtient la part des vrais
événements gardés, la part des faux événements écartés et la précision des événements
gardés. Gen 2 est la référence : elle les garde tous par construction, et ses scores
recalculés égalent ceux du suivi (le script affiche ce contrôle).

Ce jeu est figé, et la raison est une leçon. Au début, il était reconstruit à chaque
exécution à partir des seuils actuels du suivi et des derniers verdicts. Quand le seuil du
chant dans le suivi est passé à 0,7 et que le consensus de l'équipe a rejugé un
événement, le jeu de test a changé sans bruit (chant : 32 vrais / 14 faux événements sont
devenus 19 / 5), et les résultats antérieurs ne se reproduisaient plus. Il est désormais
figé à la première utilisation :

```python | Le jeu d'audit heldout est figé (evaluate.py: load_audit)
if frozen_path.exists() and not args.force:
    frozen = (json.loads(settings_path.read_text(encoding="utf-8"))
              if settings_path.exists() else {})
    if {key: frozen.get(key) for key in settings} != settings:      # ①
        raise SystemExit(...)
    rows = read_dicts(frozen_path)                                    # ②
else:
    rows = freeze_audit_test(review_dir, settings)                    # ③
```

① Les réglages (`generations.audit_test` : seuils chevrotement 0,5, chant 0,5, cri 0,9,
et `as_of`, l'heure de l'évaluation de gen 3) doivent être ceux avec lesquels il a été figé.

② Chaque exécution relit alors les mêmes 150 événements, verdicts et poids depuis
`data/survey/review/audit_testset.csv`.

③ Seule la première exécution, ou `--force`, le tire des files d'audit de gen 2, en ne
gardant que les verdicts donnés jusqu'à `as_of`.

Gen 3 a gardé 97,8 % des vrais événements de cri, tous les vrais chevrotements et 99 % des
vrais chants, et a écarté 18 des 20 faux chevrotements (surtout des chevaux) : la
précision des chevrotements gardés est passée de 0,648 à 0,990.

::: warning
`evaluate.py --testset audit --force` crée un **nouveau** jeu de test. Ne le faites que
volontairement, réévaluez toutes les générations dessus, et consignez le changement dans
HISTORY.md.
:::

## Comparer des générations

```bash | Comparer les générations 2 et 3 sur les trois jeux de test (depuis code/)
python src/survey/evaluate.py --gens 2 3 --dry-run        # sans rien écrire
python src/survey/evaluate.py --gens 2 3                  # test du suivi
python src/survey/evaluate.py --gens 2 3 --testset xc
python src/survey/evaluate.py --gens 2 3 --testset audit
```

La première génération listée sert de référence : chaque autre reçoit une **différence
appariée** avec elle, calculée sur les mêmes tirages bootstrap, avec son propre intervalle.
Si cet intervalle exclut 0, l'écart est probablement réel.

| Fichier | Contient | Écrit par | Lu par |
|---|---|---|---|
| `results/survey/compare.csv` | gen, class, metric, n_pos, value, lo, hi, diff_vs_gen*N*, diff_lo, diff_hi | `evaluate.py` | vous, HISTORY.md, le rapport |
| `results/survey/compare_xc.csv` | idem, test XC | `evaluate.py --testset xc` | idem |
| `results/survey/compare_audit.csv` | gen, class, metric, n_true, n_false, value, lo, hi, diff... | `evaluate.py --testset audit` | idem |
| `generations/gen_K/{test,xc,audit}_scores.csv` | les scores du modèle pour chaque fenêtre de test | `evaluate.py` (BirdNET) | les exécutions suivantes (cache) |

::: tip
Les scores sont mis en cache par génération : ajouter une génération plus tard ne coûte
qu'un passage de BirdNET sur les fenêtres de test. Ajoutez-la simplement après `--gens`.
Supprimez un fichier de cache pour refaire les scores.
:::

## Des règles fixées avant les résultats

Un jeu de test n'est honnête que si vous décidez ce que « meilleur » veut dire **avant** de
voir les chiffres. Les règles de gen 3 ont été écrites dans HISTORY.md avant son
entraînement : l'adopter seulement si (1) aucune classe n'a une AP XC nettement plus basse
que gen 2, (2) les fausses alertes par heure du test du suivi ne sont pas plus élevées,
(3) sur l'audit heldout, au moins 90 % des vrais événements de chaque classe sont gardés
et au moins la moitié des 20 faux chevrotements sont écartés.

Gen 3 a satisfait les règles 1 et 3 et manqué la règle 2 (0,20 fausse alerte par heure
contre 0,05 ; l'intervalle de la différence contient 0). Elle a quand même été adoptée,
et l'écart et ses raisons sont consignés dans HISTORY.md. C'est tout l'intérêt de fixer
les règles d'abord : un écart devient une décision visible et argumentée, au lieu d'une
réinterprétation silencieuse.

## En résumé

- Trois jeux de test figés répondent à trois questions : fausses alertes sur le terrain
  (test du suivi), reconnaissance chez des auteurs inconnus (test XC), et sort des vrais
  événements de terrain (audit heldout).
- Les fenêtres du suivi sont pondérées par strate ; celles du test XC ne le sont pas, et
  leur bootstrap tire des auteurs ; celui de l'audit tire des sites.
- Les générations sont comparées sur des éléments identiques, avec différences appariées
  et intervalles.
- Écrivez les règles d'adoption dans HISTORY.md avant d'entraîner la génération suivante.

## Pour aller plus loin

- `python src/survey/evaluate.py --help` et
  `python src/tools/annotation_tools.py --help`.
- Le chapitre 6 construit les générations ; le chapitre 9 explique l'audit dont vient le
  troisième jeu de test ; le chapitre 12 montre les tests qui vérifient que ces résultats
  se reproduisent toujours.
