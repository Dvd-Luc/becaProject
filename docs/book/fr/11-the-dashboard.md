---
title: "Le tableau de bord"
chapter: 11
status: written
sources:
  - code/src/survey/build_viz.py
  - code/src/survey/viz_assets/viz_page.html
---

Des milliers d'événements, 88 sites, une saison entière : les résultats ne prennent sens
que si l'on peut s'y déplacer. Le tableau de bord est une page web locale qui contient
chaque événement du suivi complet actuel et recalcule ses cartes, graphiques et tests
dans le navigateur quand vous changez les seuils. C'est aussi le fichier le plus sensible
du projet : il contient les positions des micros.

Dans ce chapitre, vous allez :

- construire la page et savoir pourquoi elle ne quitte jamais votre ordinateur,
- choisir les seuils dans la page et lire la fiabilité de chaque site,
- lire les vues de la saison, de la soirée et de la présence,
- comprendre les tests de co-occurrence du chant et du chevrotement,
- exporter des données et des rapports.

## Une page locale

```bash | Construire le tableau de bord (depuis code/)
python src/survey/build_viz.py --dry-run  # comptes et contrôles, n'écrit rien
python src/survey/build_viz.py            # results/survey/viz/full_gen3.html
# sans le panneau chant et chevrotement
python src/survey/build_viz.py --no-overlap
```

Le script lit les tables du suivi complet (chapitre 8), les résultats d'audit
(chapitre 9) et les positions des micros (fichiers GeoPackage listés dans
`viz.sources`), et écrit **un seul fichier HTML autonome** : données, code de la page,
bibliothèque d3 et contours des départements sont dedans, si bien qu'il s'ouvre par
double-clic, hors ligne, sans serveur. Chaque vue s'exporte en SVG, PNG et CSV. La page
est en français par défaut, avec un sélecteur FR | EN en haut.

::: warning
Les positions des micros sont sensibles : ce sont des sites de nidification de la
bécassine. Les GeoPackage et la page sont ignorés par git, le script n'affiche jamais une
position, et la page ne doit jamais être envoyée nulle part, pas même sur un partage
privé. Les fonds de carte IGN facultatifs ne sont chargés en ligne que si vous en
choisissez un ; l'IGN voit alors quelles tuiles sont affichées, jamais les positions.
:::

## Des seuils choisis dans la page

La page contient chaque événement à 0,5, reconstruit à partir des scores bruts sans les
seuils de classe : c'est **vous** qui choisissez le seuil par classe (0,5, 0,7 ou 0,9, les
tranches de l'audit). Elle s'ouvre avec `viz.thresholds` (chevrotement 0,7, les autres aux
seuils du suivi) ; un point marque les seuils du suivi et « Seuils par défaut » revient aux
valeurs d'ouverture. Chaque vue est recalculée aussitôt.

Pour chaque seuil, la page montre la précision auditée de cette classe et de cette
tranche, sites heldout d'abord (`audit_full_gen<K>_{train,heldout}.csv`), et compte
combien des détections affichées ont été vérifiées à l'oreille et combien étaient justes.

## Quelle fiabilité pour un site ?

Les événements d'un site ne valent que par sa précision, et la plupart des sites ont peu
de verdicts. La page l'estime par site × classe × tranche de score à partir des verdicts
d'audit aléatoires de la génération actuelle, sous forme d'une loi bêta a posteriori
centrée sur la précision globale de l'audit pour cette classe et cette tranche, valant 2
pseudo-verdicts : un site avec 2 verdicts est tiré vers la valeur globale, un site avec 30
parle pour lui-même. Les **détections réelles estimées** = événements × précision, sommés
sur les tranches au-dessus du seuil, avec un intervalle à 95 % par tirages à graine fixe.
La carte bascule entre toutes les détections et les détections réelles estimées.

Un site est signalé **peu fiable** (✕) quand sa précision est sous 0,5 avec au moins 3
verdicts. Le panneau « Fiabilité » montre la précision par tranche (train et heldout), par
site, et ce qu'étaient réellement les fausses détections.

## Saison, soirée et présence

- **Saison par site** : quand chaque classe a été entendue sur chaque site, avec zoom ; la
  vue d'ensemble donne le taux hebdomadaire global et, par site, des points par soirée ou
  un taux glissant sur 7 jours. Cliquer une soirée l'ajoute à une liste à réécouter,
  exportée en CSV d'enregistrements et de détections.
- **Temps depuis le coucher du soleil** : les enregistreurs enregistrent deux fichiers
  d'une heure à partir du coucher du soleil, si bien qu'un événement se place à son heure
  moins le début du premier fichier de la soirée. Aucune correction d'horloge n'est
  nécessaire (la plupart des horloges sont restées en UTC+1 après le changement d'heure de
  mars) : les fichiers qui commencent avant midi ou durent moins de 30 minutes sont des
  tests d'installation, écartés, et un fichier seul est placé en premier ou second fichier
  d'après les soirées voisines.
- **Présence et activité par site**, groupées par département : le statut de présence du
  chapitre 9, ou une grille d'événements par heure, par mois ou par semaine.

![La saison dans le rapport d'avancement : événements gardés par heure enregistrée, par semaine, tous sites confondus](../figures/weekly.svg)

## Chant et chevrotement ensemble

Le chant et le chevrotement apparaissent-ils les mêmes soirs plus souvent que le hasard
ne le voudrait ? Le test naïf trompe : toutes les classes culminent les mêmes semaines, si
bien que sur toute la saison tout semble lié. La page compare les soirées partagées
observées au nombre attendu **à l'intérieur de strates site × période** (1, 2 ou 4
semaines), avec un test de type Mantel–Haenszel et un bootstrap par grappes sur les sites,
et prend chevrotement + cri comme témoin.

Avec des périodes de 2 semaines, chevrotement et chant ont partagé 223 soirées contre
187,3 attendues (rapport 1,19 [1,11 ; 1,36]), davantage que chevrotement et cri (différence
+0,12 [+0,04 ; +0,28]). Site par site, pour les 27 sites où les deux sont confirmés à
l'oreille et aucun n'est peu fiable, un test exact combine une loi hypergéométrique par
période :

```javascript | Loi nulle exacte des soirées partagées sur un site (viz_page.html: sharedNull)
function sharedNull(strata, a, b) {
  let dist = [1], expected = 0, observed = 0;
  strata.forEach(s => {
    dist = convolve(dist, hypergeom(s.n, s.cnt[a], s.cnt[b]));       // ①
    expected += s.cnt[a] * s.cnt[b] / s.n;
    observed += s.both[`${a}|${b}`] || 0; });
  return {O: observed, E: expected, /* ratio, 2.5 and 97.5 % quantiles, */
          p: Math.min(1, dist.slice(observed)
                               .reduce((x, y) => x + y, 0))};          // ②
}
```

① Dans chaque période, les soirées de la classe *b* sont placées au hasard parmi les
soirées enregistrées ; les lois de chaque période sont convoluées en une seule pour la saison.

② La valeur p unilatérale : la probabilité d'au moins autant de soirées partagées. La page
applique ensuite Benjamini–Hochberg entre sites (valeurs q).

Un test de `code/tests/browser/` compare cette fonction à scipy (chapitre 12).

::: note
La proximité dans le temps au sein d'une soirée est testée par randomisation, en prenant
les heures de l'autre classe dans **une autre soirée du même site**. Une loi nulle plus
simple, qui faisait tourner les heures sur les deux heures, donnait 100 % de faux positifs
en simulation, parce que toutes les classes culminent au même moment après le coucher du
soleil.
:::

## Exports et rapports

Le panneau « Export & rapport » filtre les sites par critères et exporte un CSV, un
GeoJSON ou un rapport imprimable en français ou en anglais, avec des coordonnées exactes,
arrondies à environ 1 km ou 10 km, ou absentes.

::: warning
Un export avec coordonnées fait sortir des positions de la page : ne le partagez qu'avec
des personnes qui y ont droit, et préférez des coordonnées arrondies ou absentes.
:::

## En résumé

- Une page autonome, construite localement, jamais envoyée : elle contient les positions.
- Les seuils se choisissent dans la page ; précision et fiabilité suivent.
- La fiabilité d'un site rapproche les sites peu jugés de la précision globale de l'audit.
- Les tests de co-occurrence travaillent dans des strates site × période, avec des tests exacts par site.

## Pour aller plus loin

- `python src/survey/build_viz.py --help` (la description complète de chaque panneau) ;
  l'étape 13 du README.
- Le chapitre 9 pour les chiffres d'audit qu'utilise la page ; le chapitre 12 pour les
  tests dans le navigateur.
