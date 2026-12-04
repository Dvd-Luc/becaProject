---
title: "The dashboard"
chapter: 11
status: written
sources:
  - code/src/survey/build_viz.py
  - code/src/survey/viz_assets/viz_page.html
---

Thousands of events, 88 sites, a whole season: the results only make sense when you can
move through them. The dashboard is one local web page that holds every event of the
current full survey and recomputes its maps, charts and tests in the browser as you
change the thresholds. It is also the project's most sensitive file: it holds the
microphone positions.

In this chapter you will:

- build the page and know why it never leaves your computer,
- choose thresholds in the page and read how reliable each site is,
- read the season, the evening and the presence views,
- understand the Song and Drumming co-occurrence tests,
- export data and reports.

## One local page

```bash | Building the dashboard (from code/)
python src/survey/build_viz.py --dry-run  # counts and checks, writes nothing
python src/survey/build_viz.py            # results/survey/viz/full_gen3.html
# without the Song & Drumming panel
python src/survey/build_viz.py --no-overlap
```

The script reads the full-survey tables (chapter 8), the audit results (chapter 9) and the
microphone positions (GeoPackages listed in `viz.sources`), and writes **one
self-contained HTML file**: data, page code, the d3 library and the département outlines
are all inside, so it opens by double-click, offline, with no server. Each view has SVG,
PNG and CSV exports. The page is in French by default, with an FR | EN switch at the top.

::: warning
The microphone positions are sensitive: these are snipe breeding sites. The GeoPackages
and the page are gitignored, the script never prints a position, and the page must never
be uploaded anywhere, not even to a private share. The optional IGN base maps are loaded
online only when you pick one; IGN then sees which tiles are viewed, never the positions.
:::

## Thresholds chosen in the page

The page holds every event at 0.5, rebuilt from the raw scores with the class floors
ignored, so **you** choose the threshold per class (0.5, 0.7 or 0.9, the audit bins).
It opens with `viz.thresholds` (Drumming 0.7, the others at the survey's floors); a dot
marks the survey floors and « Seuils par défaut » returns to the opening values. Every
view is recomputed at once.

For each threshold, the page shows the audited precision of that class and bin, heldout
sites first (`audit_full_gen<K>_{train,heldout}.csv`), and counts how many of the shown
detections were checked by ear and how many were right.

## How reliable is a site?

A site's events are only as good as its precision, and most sites have few verdicts. The
page estimates it per site × class × score bin from the random audit verdicts of the
current generation, as a Beta posterior centred on the audit's overall precision for that
class and bin, worth 2 pseudo-verdicts: a site with 2 verdicts is pulled toward the
overall value, a site with 30 speaks for itself. **Estimated real detections** = events ×
precision, summed over the bins at or above the threshold, with a 95 % interval from
seeded draws. The map switches between all detections and estimated real ones.

A site is flagged **unreliable** (✕, « peu fiable ») when its precision is below 0.5 with
at least 3 verdicts. The « Fiabilité » panel shows precision by bin (train vs heldout),
per site, and what the false detections actually were.

## Season, evening and presence

- **Season per site**: when each class was heard at each site, zoomable; the season
  overview gives the pooled weekly rate and, per site, dots per evening or a 7-day
  rolling rate. Clicking an evening adds it to a review list, exported as a CSV of
  recordings and detections to listen to.
- **Time from sunset**: the recorders record two one-hour files from sunset, so an event
  lies at its time minus the evening's first file start. That needs no clock correction
  (most recorder clocks stayed on UTC+1 after the March time change): files starting
  before noon or shorter than 30 minutes are set-up tests and left out, and a lone file
  is placed as first or second file from the neighbouring evenings.
- **Presence and activity per site**, grouped by département: the presence status of
  chapter 9, or a grid of events per hour by month or week.

![The season in the progress report: kept events per recorded hour, by week, all sites pooled](../figures/weekly.svg)

## Song and Drumming together

Do Song and Drumming occur on the same evenings more than chance would make them? The
naive test is misleading: every class peaks in the same weeks, so over the whole season
everything looks linked. The page compares observed shared evenings with the number
expected **within site × period strata** (1, 2 or 4 weeks), with a Mantel–Haenszel-type
test and a cluster bootstrap over sites, and uses Drumming + Call as a control.

With 2-week periods, Drumming and Song shared 223 evenings against 187.3 expected (ratio
1.19 [1.11, 1.36]), more than Drumming and Call did (difference +0.12 [+0.04, +0.28]).
Site by site, for the 27 sites where both are confirmed by ear and neither is unreliable,
an exact test combines one hypergeometric distribution per period:

```javascript | Exact null of shared evenings at one site (viz_page.html: sharedNull)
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

① In each period, class *b*'s evenings are placed at random among the recorded ones;
the per-period distributions are convolved into one for the whole season.

② The one-sided p-value: the chance of at least as many shared evenings. The page then
applies Benjamini–Hochberg across sites (q values).

A test in `code/tests/browser/` checks this function against scipy (chapter 12).

::: note
Closeness in time within an evening is tested by randomisation, with the other class's
times taken from **another evening of the same site**. A simpler null that rotated times
over the two hours gave 100 % false positives in simulations, because every class peaks
at the same time after sunset.
:::

## Exports and reports

The « Export & rapport » panel filters sites by criteria and exports a CSV, a GeoJSON or
a printable report in French or English, with coordinates exact, rounded to about 1 km or
10 km, or left out.

::: warning
An export with coordinates carries positions out of the page: share one only with people
entitled to them, and prefer rounded or no coordinates.
:::

## Summary

- One self-contained page, built locally, never uploaded: it holds positions.
- Thresholds are chosen in the page; precision and reliability follow them.
- Site reliability shrinks sparse sites toward the audit's overall precision.
- Co-occurrence tests work within site × period strata, with exact per-site tests.

## Going further

- `python src/survey/build_viz.py --help` (the full description of every panel);
  README step 13.
- Chapter 9 for the audit numbers the page uses; chapter 12 for the browser tests.
