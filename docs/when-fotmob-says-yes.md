# When FotMob says yes

1. File the consent and note its date. Create the `HF_TOKEN` Actions
   secret (write access to the private `couto/12yd` dataset).
2. Run the `collect` workflow manually, or locally:

   ```bash
   uv run --python 3.13 scripts/dataset.py pull
   uv run --python 3.13 scripts/scraper.py shootouts \
     --matches-path data/private/matches.jsonl \
     --state-path data/private/scrape_state.jsonl \
     --seasons-back 6 --timeout-minutes 120 \
     --fotmob-consent "<date and where the consent is filed>"
   uv run --python 3.13 scripts/scraper.py history \
     --matches-path data/private/matches.jsonl \
     --state-path data/private/scrape_state.jsonl \
     --seasons-back 6 --timeout-minutes 180 \
     --fotmob-consent "<date and where the consent is filed>"
   uv run --python 3.13 scripts/dataset.py push
   ```

   Estimated cost, from the research pricing, not measured: roughly
   700-1,000 requests for the shootout core and about 15,000 match
   pages for six seasons of history leagues, near four hours at the
   one-request-per-second pace. Runs resume from the state file.
3. Re-measure on the locked ruler: same split by whole shootout and
   by time, same centre rule, same bootstrap by shootout, foot prior
   and Dirichlet recomputed first, relational arm second, kickers
   with and without history reported separately. The ruler and the
   pilot numbers live with the model notes; a gain above 0.05 log
   loss is leakage until proven otherwise.
