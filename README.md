# 12yd

Predicts which side (L / C / R) a penalty kicker will aim for, so a goalkeeper can choose the side to dive.
Uses **TabPFN** (a Tabular Foundation Model) on per-player penalty history.

## Collecting data

This is a study, and the dataset is not published. Nothing collected
goes into git: new data lands in `data/private/`, which is ignored, and
the workflow has no commit step. The tracked `data/*.jsonl` files predate
that decision.

FotMob's terms do not allow automated collection without written
consent, and as of 2026-12-19 this project does not have it. So
collection is off by default: every command that talks to FotMob refuses
to run until the caller names the consent it relies on, with
`--fotmob-consent "<date and where the consent is filed>"`. The check
happens before a client is built, and `--dry-run` is not an exception,
because a dry run still lists seasons over the network. The code cannot
verify the reference and does not pretend to. It only makes sure
collecting is a decision someone states, rather than something that
happens by inertia because a command was lying around.

A season listing already marks the matches that went to penalties, so
the collector fetches those matches and no others. The pilot (18
competitions, two seasons each) measured how many shootouts carry a
shotmap, by competition and round. Matches without a shotmap are stored
anyway, with the shootout events and the lineup, because the gap sits in
small-team cup ties and dropping them would hide the selection bias.

### The full run, once FotMob says yes

Six seasons of the core cups and knockouts, then the leagues the
kickers play in, walked whole and kept only where a match had a
penalty. Both commands need `--tier 1` said out loud, because the
default is tiers 1 and 2 together, which is a much larger run than the
one priced below.

Price it first. The dry runs list seasons and count what would follow,
without fetching a match, but listing is still a request, so they wait
for the yes too:

```bash
CONSENT="<date and where FotMob's written consent is filed>"

uv run scripts/scraper.py shootouts --tier 1 --seasons-back 6 --dry-run \
  --fotmob-consent "$CONSENT" \
  --matches-path data/private/matches.jsonl \
  --state-path data/private/scrape_state.jsonl

uv run scripts/scraper.py history --tier 1 --seasons-back 6 --dry-run \
  --fotmob-consent "$CONSENT" \
  --matches-path data/private/matches.jsonl \
  --state-path data/private/scrape_state.jsonl
```

Then collect, in that order, because the shootouts are the target and
the history only supports them:

```bash
uv run scripts/scraper.py shootouts --tier 1 --seasons-back 6 \
  --timeout-minutes 60 \
  --fotmob-consent "$CONSENT" \
  --matches-path data/private/matches.jsonl \
  --state-path data/private/scrape_state.jsonl

uv run scripts/scraper.py history --tier 1 --seasons-back 6 \
  --timeout-minutes 360 \
  --fotmob-consent "$CONSENT" \
  --matches-path data/private/matches.jsonl \
  --state-path data/private/scrape_state.jsonl
```

What it should cost, from the research rather than from a measurement:
roughly 700 to 1,000 requests for the core shootouts, counting the
season listings, and about 15,000 match pages for the history leagues.
At the default one request per second that is well under an hour for
the shootouts and around four hours for the history, before cache hits
and retries move it either way. Nobody has measured this run, and the
dry runs above are what turn the estimate into a planned count. The
timeouts are ceilings, not promises: a run that hits one stops starting
new work, and rerunning the same command resumes where it stopped.

Every run skips what is already collected or already checked, so an
interrupted run resumes where it stopped. Requests go out at one per
second across threads, with a disk cache that revalidates by ETag, and a
second 429 stops the run instead of insisting. `upcoming` lists future
knockout fixtures with both team ids, which is where a pre-match sheet
for a goalkeeper would start; lineups only appear close to kickoff, so a
probable squad has to come from each team's recent collected lineups.

One local repair is worth knowing about. The pilot recorded shootouts
without a shotmap twice, so its state file has more lines than matches,
and counting lines inflates it. The cause is fixed and tested.
`uv run scripts/scraper.py dedupe-state data/private/scrape_state.jsonl`
removes the exact duplicate lines when you ask it to, and nothing else:
a match that errored on one run and was stored on the next keeps both
lines. It touches no network, so it needs no consent.

Which competitions matter, and why, lives in
`src/twelveyards/fotmob/coverage.py`. The old scraper had no such list,
which is how it ended up with 3,500 Championship matches and no national
cup.
