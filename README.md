# 12yd

Predicts which side (L / C / R) a penalty kicker will aim for, so a goalkeeper can choose the side to dive.
Uses **TabPFN** (a Tabular Foundation Model) on per-player penalty history.

## Collecting data

This is a study, and the dataset is not published. Nothing collected
goes into git: new data lands in `data/private/`, which is ignored, and
the workflow has no commit step. The tracked `data/*.jsonl` files predate
that decision.

A season listing already marks the matches that went to penalties, so
the collector fetches those matches and no others:

```bash
uv run scripts/scraper.py shootouts --pilot --dry-run \
  --matches-path data/private/matches.jsonl \
  --state-path data/private/scrape_state.jsonl
uv run scripts/scraper.py shootouts --pilot \
  --matches-path data/private/matches.jsonl \
  --state-path data/private/scrape_state.jsonl
```

The pilot is 18 competitions over two seasons, and it exists to measure
how many shootouts carry a shotmap, by competition and round, before
anyone commits to six seasons of the core. Matches without a shotmap are
stored anyway, with the shootout events and the lineup, because the gap
sits in small-team cup ties and dropping them would hide the selection
bias. `--tier 1 --seasons-back 7` is the fuller run, and `history` walks
whole seasons of the leagues the kickers play in, keeping only matches
with a penalty.

Every run skips what is already collected or already checked, so an
interrupted run resumes where it stopped. Requests go out at one per
second across threads, with a disk cache that revalidates by ETag, and a
second 429 stops the run instead of insisting. `upcoming` lists future
knockout fixtures with both team ids, which is where a pre-match sheet
for a goalkeeper would start; lineups only appear close to kickoff, so a
probable squad has to come from each team's recent collected lineups.

Which competitions matter, and why, lives in
`src/twelveyards/fotmob/coverage.py`. The old scraper had no such list,
which is how it ended up with 3,500 Championship matches and no national
cup.
