# Bécassine des marais : apprendre du terrain, mesurer ce qu’on peut croire

Notes d’orateur pour une communication d’environ 15 min devant des chercheurs et chercheuses
en bioacoustique (méthode et évaluation d’abord, écologie en complément). Diaporama : artifact
privé « Bécassine des marais : du modèle Xeno-canto au suivi de terrain »
(https://claude.ai/artifact/38XjSBVTuTMxP4c7cd4Uaz), exportable en PowerPoint ou PDF ; chaque
diapo contient aussi ses notes (vue orateur).

Chiffres tirés de `HISTORY.md` et de `code/results/survey/*.csv` au 2026-12-08. Deux chiffres
bougent encore : la réécoute en équipe (diapo 9) et l’audit gén. 3 (diapo 7). Voir
[Le jour même](#le-jour-même).

Version équipe / labo (20 min, autre public) : [presentation_2026-12.fr.md](presentation_2026-12.fr.md).

---

## Déroulé (~15 min)

| # | Diapo | Durée | Démo |
|---|---|---|---|
| 1 | Titre | 0,5 min | |
| 2 | 88 sites, 16 215 heures | 1 min | |
| 3 | Point de départ : BirdNET réentraîné sur Xeno-canto | 1 min | |
| 4 | 17,5 fausses alarmes par heure | 0,5 min | |
| 5 | La boucle : écouter les erreurs, réentraîner | 1 min | **Démo 1** (~1 min) |
| 6 | Ce que chaque génération change | 1,5 min | |
| 7 | Un audit à l’aveugle | 2 min | |
| 8 | Une erreur que Xeno-canto ne montre pas | 1 min | |
| 9 | Deux oreilles par son | 1 min | **Démo 2** (~1 min) |
| 10 | Ce que montrent les détections | 1 min | |
| 11 | Limites | 1 min | |
| 12 | Quatre habitudes transposables | 1 min | |
| 13 | Merci, questions | | |

En retard : sauter la diapo 8 (dire une phrase sur les chevaux à la diapo 7) ou la démo 1.

---

## Le message

*« Un détecteur qui marche sur Xeno-canto peut faire 17,5 fausses alarmes par heure sur le
terrain. On l’a corrigé en écoutant ses erreurs à l’aveugle, et surtout on a mesuré ce qu’on peut
croire de ses détections : un audit aléatoire stratifié, des sites jamais entraînés, deux oreilles
par son. »*

## Notes par diapo

1. **Titre.** Se présenter ; annoncer le fil : partir d’un modèle Xeno-canto, mesurer l’écart avec
   le terrain, le combler par l’écoute à l’aveugle, mesurer honnêtement la précision.
2. **Données.** 88 sites, 4 disques, du coucher du soleil à +2 h (deux fichiers d’une heure par
   soir) : 16 231 fichiers, 16 215 h. Trois sons : chevrotement (rectrices en vol de parade),
   chant (« tic-ka » répété, posé), cri de vol. Pas de carte : sites de reproduction.
3. **Départ.** BirdNET pré-entraîné + notre classifieur sur ses plongements. 115 enregistrements
   Xeno-canto annotés en boîtes, découpés en extraits de 3 s. Validation croisée **groupée par
   enregistreur** (sinon des extraits d’un même enregistrement sont des deux côtés). Test
   Xeno-canto : 78 enregistrements de 60 enregistreurs absents de l’entraînement, annotés à
   l’aveugle. AP = aire sous la courbe précision-rappel.
4. **L’écart.** 17,5 fausses alarmes par heure (jeu de test terrain : fenêtres de 3 s tirées sur
   les sites de test, jugées à l’aveugle) ; sur 16 215 h, environ 280 000 fausses détections. Les
   sons trompeurs (hennissements, râle d’eau, canards, insectes) n’existent pas dans un test
   Xeno-canto.
5. **La boucle.** Détections sur les sites d’entraînement + fenêtres de fond au hasard → verdicts à
   l’aveugle → extraits d’entraînement de la génération suivante. Répartition des sites faite une
   fois pour toutes, au hasard par disque : 66 d’entraînement, 22 de test. → **Démo 1**.
6. **Générations.** 17,5 → 0,28 fausses alarmes / h dès la gén. 1 (728 fenêtres de terrain),
   environ 60 fois moins ; AP Xeno-canto stable. Règles d’adoption écrites avant chaque
   entraînement ; la gén. 3 n’a pas tenu la règle 2 (0,05 → 0,20, IC de la différence incluant 0),
   adoptée pour ce qu’elle corrigeait (diapo 8), écart consigné. Ce test mesure les fausses
   alarmes ; le rappel se mesure sur Xeno-canto (chevrotement et chant rares dans les fenêtres de
   test terrain : 0 et 2).
7. **Audit.** Gén. 3 sur tout le suivi (cluster MeSU, ~2 s de calcul par heure d’audio) : 10 966
   événements gardés (cri ≥ 0,9, chevrotement ≥ 0,5, chant ≥ 0,7). Tirage aléatoire par
   classe × site × classe de score, jugé sans voir la prédiction, précision pondérée par la taille
   des strates, IC par rééchantillonnage des **sites**. Sites de test rapportés à part : c’est le
   chiffre à citer. Chant entre 0,5 et 0,7 surtout faux (0,39) → seuil 0,7 choisi sur les sites
   d’entraînement ; les sites de test (0,18) confirment après coup. Provisoire : 991 / 2 025 jugés.
8. **Chevaux.** Audit gén. 2 : chevrotements excellents dans le Doubs et le Jura, mais sur
   quelques sites du Massif central surtout des hennissements. Gén. 3 entraînée sur les verdicts des
   sites d’entraînement ; sur les sites de test : précision des chevrotements gardés 0,65 → 0,99,
   18 fausses détections sur 20 retirées, toutes les vraies gardées. Le spectrogramme montre « un
   autre son pris pour un chevrotement » : ne pas dire que c’est un cheval.
9. **Équipe.** 2 331 extraits (audit gén. 3 + sons étiquetés chant), 24 lots, deux réponses
   indépendantes à l’aveugle dans des pages hors ligne ; deux personnes d’accord remplacent mon
   verdict ; désaccords arbitrés. L’accord donne aussi un plafond à la « vérité » utilisée
   ailleurs. → **Démo 2**. Si des membres de l’équipe jugent encore et sont dans la salle, ne pas
   dire dans quel sens vont les corrections.
10. **Résultats.** Présence confirmée à l’écoute : chevrotement 35 sites, chant 50 (gén. 3 ; « non
    confirmé » ≠ absent). La moitié des événements gardés tombe dans les 33 (cri) à 45 min
    (chevrotement) après le coucher du soleil, à l’intérieur de la fenêtre de 2 h enregistrée.
    Soirées partagées chant + chevrotement : ×1,19 [1,11 ; 1,36] par rapport à l’attendu (par site
    et par période de deux semaines), plus que le témoin chevrotement + cri.
11. **Limites.** Rappel terrain non mesurable ; une classe par fenêtre (les deux sons trouvés dans
    2 % des fenêtres mixtes du test XC ; second passage d’écoute : 4,6 % [0 ; 9,3] des boîtes
    chevrotement cachaient du chant, sous le seuil de 10 % fixé avant) ; précision provisoire ; un ou
    deux oiseaux hors de portée.
12. **Habitudes.** Tester sur ce qu’on déploie ; écouter à l’aveugle ; tirer au hasard, stratifier,
    pondérer, IC par site ; écrire les règles avant les résultats et consigner les écarts.
13. **Merci.** Nommer les écouteurs et écouteuses seulement avec leur accord, et pas dans une
    version partagée des diapos.

---

## Démos

**Préparation (la veille, depuis `code/`)** : le dossier de démo existe déjà (2026-12-03).

```bash
source ../.becavenv/bin/activate
python src/tools/make_demo.py --force     # remet la démo à zéro (mêmes extraits, verdicts effacés)
```

Tout reste dans `code/results/survey/review_packs/demo/` (ignoré par git). Corrigés
(`answers.csv`) sur **votre** écran seulement : ils contiennent les noms de sites. Répéter une
fois avec le son de la salle ; faire une capture de secours de chaque démo.

### Démo 1 : écoute à l’aveugle (diapo 5)

```bash
python src/survey/review.py --queue audit --drive DEMO --dir results/survey/review_packs/demo/review --n 3
```

- Espace : écouter ; **c** : avec le contexte ; répondre **1** chevrotement, **2** chant, **3** cri,
  **0** bruit ; **q** : fermer.
- Dire : *« Je ne vois pas ce que le modèle a prédit : je dis ce que j’entends. »*
- **Attention, public extérieur** : le titre de la fenêtre affiche le nom du site (commune et
  département). À régler avant la présentation (démo anonymisée, ou une capture recadrée à la
  place de la démo). Ne pas lancer `--list` (montre les classes prédites).

### Démo 2 : page de lot (diapo 9)

Ouvrir `code/results/survey/review_packs/demo/DEMO.html` dans une fenêtre de navigation privée.

- Montrer le cadre blanc (le son à juger), écouter (Espace), répondre (touches 1 à 6, dont râle
  d’eau), ← pour revenir.
- Dire : *« Ni site, ni date, ni prédiction, ni réponse antérieure : juste le son. Deux personnes
  jugent chaque extrait. »*
- Ne pas exporter ni importer les verdicts de démo.

---

## Le jour même

Depuis `code/`, avec les fichiers de lots reçus copiés dans `data/survey/review/packs/received/` :

```bash
python src/survey/import_verdicts.py data/survey/review/packs/received/verdicts_*.csv --dry-run
```

- Diapo 9 : lots rendus, extraits à deux réponses, accord (IC de Wilson) et kappa (IC bootstrap).
  `--dry-run` n’écrit rien.
- Diapo 7 : si les lots ont été importés entre-temps, `python src/survey/audit_events.py report
  --dry-run` affiche la précision à jour (sans rien écrire) ; sinon garder les chiffres du
  2026-12-08 et dire « provisoire ».

## Deux règles

1. **Aucune position, aucune carte, aucun nom de site** sur une diapo ou une démo : sites de
   reproduction d’une espèce sensible. Les régions (Doubs, Jura, Massif central) suffisent.
2. **Aucun nom d’écouteur ou d’écouteuse** dans une version partagée des diapos.

## Questions probables

| Question | Réponse courte |
|---|---|
| Pourquoi des seuils différents par classe ? | La précision par classe de score n’est pas la même : cri ≥ 0,9, chant ≥ 0,7, chevrotement ≥ 0,5, chacun choisi sur les verdicts des sites d’entraînement. |
| L’écoute n’est-elle pas orientée par le modèle ? | Prédiction cachée pendant le jugement, extraits tirés au hasard dans des strates, et deux écouteurs indépendants sur la réécoute. |
| Transférable à d’autres espèces ? | La boucle, l’audit et la double écoute sont génériques ; le point de départ (annotations Xeno-canto) est propre à l’espèce. |
| Coût humain ? | De 250 à un millier de verdicts par génération, plus la réécoute en équipe (2 331 extraits × 2 réponses). |
| Pourquoi pas un modèle multi-étiquette pour chant + chevrotement ? | Une parade dure plus de 3 s : le son manqué apparaît dans les fenêtres voisines, et la co-occurrence se lit à l’échelle de la soirée. Un classifieur ne compte pas les individus. |
| Rappel sur le terrain ? | Non mesurable avec des fenêtres tirées au hasard (trop peu de chevrotement et de chant) ; mesuré sur des enregistreurs Xeno-canto inconnus. |
