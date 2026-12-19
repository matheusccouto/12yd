"""
Scraper CLI: shootouts first, then the leagues the kickers play in.

`shootouts` lists a season, keeps the fixtures the listing already marks
`afterpenalties`, and fetches only those matches. `history` walks whole
seasons of the kickers' leagues and keeps the matches with a penalty in
them. Both skip anything already collected or already checked, so an
interrupted run resumes where it stopped, and both write down what they
could not get instead of swallowing it.

Every command that talks to FotMob refuses to run until the caller names
the written consent it relies on, with `--fotmob-consent`. FotMob's terms
do not allow automated collection without that consent, so collecting has
to be a decision someone states, not something that happens by inertia.
"""

import json
import logging
import re
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import click
import httpx

from twelveyards.fotmob.client import (
    SHOTMAP_FLOOR,
    Fixture,
    FotMob,
    RateLimitedError,
    parse_fixtures,
    parse_league,
)
from twelveyards.fotmob.coverage import (
    ALL,
    HISTORY,
    PILOT_IDS,
    SHOOTOUTS,
    Competition,
    select,
)
from twelveyards.fotmob.models import Match

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

DATA = Path(__file__).parent.parent / "data"
# Checked and found empty is a result, and it should not be paid for again.
SETTLED = {"stored", "no_penalty", "no_shotmap", "missing"}


@dataclass
class Summary:
    """What a run brought in, what it could not, and what it cost."""

    competitions: int = 0
    seasons: int = 0
    fixtures_seen: int = 0
    planned: int = 0
    skipped_known: int = 0
    matches_stored: int = 0
    matches_refreshed: int = 0
    shootouts: int = 0
    shootouts_with_coordinates: int = 0
    shootout_kicks: int = 0
    penalties: int = 0
    no_shotmap: int = 0
    no_penalty: int = 0
    failures: list[str] = field(default_factory=list)
    strata: dict[str, int] = field(default_factory=dict)

    def report(self, client: FotMob, dry_run: bool = False) -> str:  # noqa: FBT001, FBT002
        """Render the short summary a run ends with."""
        stats = client.stats
        lines = [
            f"competitions {self.competitions}, seasons {self.seasons}, "
            f"fixtures listed {self.fixtures_seen}",
            f"matches planned {self.planned}, skipped as known {self.skipped_known}",
        ]
        if dry_run:
            lines.append(
                f"dry run: {self.planned} match requests would follow, "
                f"{stats.sent} listing requests sent, {stats.cache_hits} from cache",
            )
        else:
            lines += [
                f"matches stored {self.matches_stored} "
                f"(refreshed {self.matches_refreshed}), penalties {self.penalties}",
                f"shootouts {self.shootouts}, with coordinates "
                f"{self.shootouts_with_coordinates}, kicks {self.shootout_kicks}",
                f"without shotmap {self.no_shotmap}, without penalty {self.no_penalty}",
                f"requests sent {stats.sent} ({stats.revalidations} revalidations), "
                f"cache hits {stats.cache_hits}, retries {stats.retries}",
            ]
            if self.shootouts:
                lines.append(
                    f"requests per shootout {stats.sent / self.shootouts:.2f}",
                )
        if self.strata and not dry_run:
            lines.append("by competition and coverage:")
            lines += [f"  {name}: {n}" for name, n in sorted(self.strata.items())]
        if self.failures:
            lines.append(f"failures {len(self.failures)}:")
            lines += [f"  {failure}" for failure in self.failures[:20]]
        return "\n".join(lines)


@dataclass(frozen=True)
class Plan:
    """How one collection run should behave."""

    shootouts_only: bool = True
    seasons_back: int = 7
    season: str | None = None
    since: datetime = SHOTMAP_FLOOR
    deadline: datetime = field(
        default_factory=lambda: datetime.now(tz=UTC) + timedelta(minutes=60),
    )
    workers: int = 4
    dry_run: bool = False
    refresh_known: bool = False


class Store:
    """matches.jsonl plus the state file that remembers empty answers."""

    def __init__(self, matches_path: Path, state_path: Path) -> None:
        """Load what is already collected and what was already checked."""
        self.matches_path = matches_path
        self.state_path = state_path
        self.known: set[int] = set()
        self.checked: dict[int, str] = {}
        self.refreshed: dict[int, Match] = {}
        for row in _read_jsonl(matches_path):
            self.known.add(int(row["id"]))
        for row in _read_jsonl(state_path):
            if row.get("kind") == "match":
                self.checked[int(row["id"])] = str(row["result"])

    def is_settled(self, match_id: int) -> bool:
        """Whether this match needs no request."""
        return match_id in self.known or self.checked.get(match_id) in SETTLED

    def record(self, entry: dict[str, Any]) -> None:
        """Append one state line, flushed, so a kill loses nothing."""
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        with self.state_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
            f.flush()
        if entry.get("kind") == "match":
            self.checked[int(entry["id"])] = str(entry["result"])

    def save(self, match: Match) -> bool:
        """Append a new match, or hold a refreshed one for the rewrite."""
        if match.id in self.known:
            self.refreshed[match.id] = match
            return False
        self.matches_path.parent.mkdir(parents=True, exist_ok=True)
        with self.matches_path.open("a", encoding="utf-8") as f:
            f.write(match.model_dump_json() + "\n")
            f.flush()
        self.known.add(match.id)
        return True

    def apply_refreshes(self) -> int:
        """Rewrite matches.jsonl so the richer version of a match wins."""
        if not self.refreshed:
            return 0
        lines = []
        # Untouched rows keep their exact bytes, so a refresh of ninety
        # shootouts does not rewrite seventeen thousand lines.
        for line in self.matches_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            match = self.refreshed.pop(int(json.loads(line)["id"]), None)
            lines.append(match.model_dump_json() if match else line)
        lines += [match.model_dump_json() for match in self.refreshed.values()]
        self.refreshed.clear()
        temporary = self.matches_path.with_suffix(".tmp")
        temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
        temporary.replace(self.matches_path)
        return len(lines)


def _read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def season_years(season: str) -> tuple[int, int]:
    """First and last year a season label mentions."""
    years = [int(y) for y in re.findall(r"(?:19|20)\d\d", season)]
    return (min(years), max(years)) if years else (0, 0)


def recent_seasons(seasons: list[str], count: int, since: datetime) -> list[str]:
    """Return the newest seasons that can still hold a match at or after `since`."""
    usable = [s for s in seasons if season_years(s)[1] >= since.year]
    return sorted(usable, key=lambda s: season_years(s)[::-1], reverse=True)[:count]


def _wanted(fixture: Fixture, since: datetime, shootouts_only: bool) -> bool:  # noqa: FBT001
    if not fixture.finished or fixture.start_at < since:
        return False
    return fixture.after_penalties if shootouts_only else True


def collect(
    client: FotMob,
    store: Store,
    competitions: list[Competition],
    plan: Plan,
) -> Summary:
    """Collect competitions in coverage order, newest season first."""
    summary = Summary()
    for competition in competitions:
        if datetime.now(tz=UTC) > plan.deadline:
            summary.failures.append(
                "time budget spent, the tail was left for next time",
            )
            break
        try:
            page = client.get_league_page(competition.id)
        except RateLimitedError:
            raise
        except Exception as error:  # noqa: BLE001
            summary.failures.append(f"{competition.name} ({competition.id}): {error}")
            store.record(
                {
                    "kind": "competition",
                    "id": competition.id,
                    "result": "error",
                    "detail": str(error),
                    "at": _now(),
                },
            )
            continue
        summary.competitions += 1
        seasons = (
            [plan.season]
            if plan.season
            else recent_seasons(
                parse_league(page).seasons,
                plan.seasons_back,
                plan.since,
            )
        )
        for name in seasons:
            if datetime.now(tz=UTC) > plan.deadline:
                break
            _season(client, store, competition, name, page, summary, plan)
    return summary


def _season(  # noqa: PLR0913
    client: FotMob,
    store: Store,
    competition: Competition,
    name: str,
    page: dict[str, Any],
    summary: Summary,
    plan: Plan,
) -> None:
    """List one season and fetch what the plan wants from it."""
    try:
        # The league page already carried one season's fixtures.
        fixtures = (
            parse_fixtures(page)
            if name == (page.get("details") or {}).get("selectedSeason")
            else client.list_fixtures(competition.id, name)
        )
    except RateLimitedError:
        raise
    except Exception as error:  # noqa: BLE001
        summary.failures.append(f"{competition.name} {name}: {error}")
        return
    summary.seasons += 1
    summary.fixtures_seen += len(fixtures)
    todo = []
    for fixture in fixtures:
        if not _wanted(fixture, plan.since, plan.shootouts_only):
            continue
        if store.is_settled(fixture.id) and not (
            plan.refresh_known and fixture.id in store.known
        ):
            summary.skipped_known += 1
        else:
            todo.append(fixture)
    summary.planned += len(todo)
    if not plan.dry_run:
        _fetch(client, store, competition, name, todo, summary, plan)


def _fetch(  # noqa: PLR0913
    client: FotMob,
    store: Store,
    competition: Competition,
    season: str,
    fixtures: list[Fixture],
    summary: Summary,
    plan: Plan,
) -> None:
    """Fetch matches in fixture order, with the rate limit doing the pacing."""
    for start in range(0, len(fixtures), plan.workers * 4):
        if datetime.now(tz=UTC) > plan.deadline:
            return
        batch = fixtures[start : start + plan.workers * 4]
        with ThreadPoolExecutor(max_workers=plan.workers) as executor:
            results = list(executor.map(lambda f: _one(client, f), batch))
        for fixture, match, error in results:
            if isinstance(error, RateLimitedError):
                raise error
            entry: dict[str, Any] = {
                "kind": "match",
                "id": fixture.id,
                "league_id": competition.id,
                "season": season,
                "after_penalties": fixture.after_penalties,
                "home": fixture.home_name,
                "away": fixture.away_name,
                "round": fixture.round,
                "at": _now(),
            }
            if error is not None:
                missing = isinstance(error, httpx.HTTPStatusError) and (
                    error.response.status_code == 404  # noqa: PLR2004
                )
                entry |= {
                    "result": "missing" if missing else "error",
                    "detail": str(error),
                }
                summary.failures.append(
                    f"match {fixture.id} {competition.name}: {error}",
                )
                store.record(entry)
                continue
            assert match is not None  # noqa: S101
            entry["coverage_level"] = match.coverage_level
            stratum = f"{competition.name} / {match.coverage_level or 'unknown'}"
            summary.strata[stratum] = summary.strata.get(stratum, 0) + 1
            if not match.penalties and not match.shootout_kicks:
                entry["result"] = "no_shotmap" if plan.shootouts_only else "no_penalty"
                summary.no_shotmap += plan.shootouts_only
                summary.no_penalty += not plan.shootouts_only
                if not plan.shootouts_only:
                    # History drops empty matches, so this is their only
                    # record. A shootout is stored below even without a
                    # shotmap, and the record at the end is its one line.
                    store.record(entry)
                    continue
            elif not match.penalties:
                entry["result"] = "no_shotmap"
                summary.no_shotmap += 1
            else:
                entry["result"] = "stored"
            new = store.save(match)
            summary.matches_stored += new
            summary.matches_refreshed += not new
            summary.penalties += len(match.penalties)
            if match.has_shootout:
                summary.shootouts += 1
                summary.shootout_kicks += len(match.shootout_kicks) or sum(
                    p.period == "PenaltyShootout" for p in match.penalties
                )
                summary.shootouts_with_coordinates += any(
                    p.period == "PenaltyShootout" for p in match.penalties
                )
            store.record(entry)


def _one(
    client: FotMob,
    fixture: Fixture,
) -> tuple[Fixture, Match | None, Exception | None]:
    try:
        return fixture, client.get_match(fixture.id), None
    except Exception as error:  # noqa: BLE001
        return fixture, None, error


def _now() -> str:
    return datetime.now(tz=UTC).isoformat()


def _client(cache_dir: Path, rate: float, cache_hours: float) -> FotMob:
    return FotMob(
        cache_dir=cache_dir,
        cache_hours=cache_hours,
        requests_per_second=rate,
    )


@click.group()
def cli() -> None:
    """FotMob scraper, aimed at shootouts."""


def _fotmob_consent(command: Callable[..., None]) -> Callable[..., None]:
    """Add the consent switch every network command carries."""
    return click.option(
        "--fotmob-consent",
        default=None,
        metavar="REFERENCE",
        help=(
            "Reference to FotMob's written consent for automated "
            "collection, such as its date and where it is filed. "
            "Without it the command refuses to make any request."
        ),
    )(command)


def _require_consent(consent: str | None) -> None:
    """
    Refuse to contact FotMob unless the caller names written consent.

    The code cannot verify the reference, and it does not pretend to.
    What it can do is keep collection off by default, so nobody collects
    six months from now just because a command was lying around. Call
    this before building a client, so a refusal costs no request at all.
    """
    if consent and consent.strip():
        return
    msg = (
        "Refusing to contact FotMob: this run named no written consent. "
        "FotMob's terms do not allow automated collection without it. "
        "Once that consent exists, rerun with "
        "--fotmob-consent '<date and where the consent is filed>'. "
        "--dry-run is not an exception, because a dry run still lists "
        "seasons over the network."
    )
    raise click.ClickException(msg)


def _options(command: Callable[..., None]) -> Callable[..., None]:
    options = [
        _fotmob_consent,
        click.option(
            "--matches-path",
            type=click.Path(path_type=Path),
            default=DATA / "matches.jsonl",
        ),
        click.option(
            "--state-path",
            type=click.Path(path_type=Path),
            default=DATA / "scrape_state.jsonl",
        ),
        click.option(
            "--cache-dir",
            type=click.Path(path_type=Path),
            default=DATA / "fotmob_cache",
        ),
        click.option(
            "--cache-hours",
            type=float,
            default=24.0,
            help="How long a cached response is fresh.",
        ),
        click.option(
            "--rate",
            type=float,
            default=1.0,
            help="Requests per second, across threads.",
        ),
        click.option(
            "--workers",
            type=int,
            default=4,
            help="Threads. The rate still paces them.",
        ),
        click.option(
            "--timeout-minutes",
            type=int,
            default=60,
            help="Stop starting new work after this.",
        ),
        click.option(
            "--seasons-back",
            type=int,
            default=7,
            help="Newest seasons per competition.",
        ),
        click.option(
            "--season",
            default=None,
            help="One season label, instead of the newest ones.",
        ),
        click.option(
            "--since",
            default=SHOTMAP_FLOOR.date().isoformat(),
            help="Ignore matches before this date.",
        ),
        click.option("--tier", "tiers", type=int, multiple=True, default=(1, 2)),
        click.option(
            "--competition",
            "competition_ids",
            type=int,
            multiple=True,
            help="Competition id from coverage.py. Repeatable.",
        ),
        click.option(
            "--dry-run",
            is_flag=True,
            help="List seasons and price the run, fetch no match.",
        ),
        click.option(
            "--pilot",
            is_flag=True,
            help="The 18 pilot competitions, two seasons each.",
        ),
        click.option(
            "--refresh-known",
            is_flag=True,
            help="Re-fetch known matches for the richer schema.",
        ),
    ]
    for option in reversed(options):
        command = option(command)
    return command


def _run(
    competitions: tuple[Competition, ...],
    *,
    shootouts_only: bool,
    options: dict[str, Any],
) -> None:
    _require_consent(options["fotmob_consent"])
    client = _client(options["cache_dir"], options["rate"], options["cache_hours"])
    store = Store(options["matches_path"], options["state_path"])
    if options["pilot"]:
        chosen = select(SHOOTOUTS, ids=PILOT_IDS)
        options["seasons_back"] = 2
    else:
        chosen = select(
            competitions,
            tuple(options["tiers"]),
            tuple(options["competition_ids"]),
        )
    plan = Plan(
        shootouts_only=shootouts_only,
        seasons_back=options["seasons_back"],
        season=options["season"],
        since=datetime.fromisoformat(options["since"]).replace(tzinfo=UTC),
        deadline=datetime.now(tz=UTC) + timedelta(minutes=options["timeout_minutes"]),
        workers=options["workers"],
        dry_run=options["dry_run"],
        refresh_known=options["refresh_known"],
    )
    try:
        summary = collect(client, store, chosen, plan)
    except RateLimitedError as error:
        store.apply_refreshes()
        click.echo(f"Stopped: {error}. What was collected is saved; rerun to resume.")
        raise click.exceptions.Exit(2) from error
    store.apply_refreshes()
    click.echo(summary.report(client, dry_run=plan.dry_run))


@cli.command()
@_options
def shootouts(**options: Any) -> None:  # noqa: ANN401
    """Fetch only the matches a season listing marks afterpenalties."""
    _run(SHOOTOUTS, shootouts_only=True, options=options)


@cli.command()
@_options
def history(**options: Any) -> None:  # noqa: ANN401
    """Walk the kickers' leagues whole, keeping matches with a penalty."""
    _run(HISTORY, shootouts_only=False, options=options)


@cli.command()
@click.argument(
    "output_path",
    type=click.Path(path_type=Path),
    default=DATA / "seasons.jsonl",
)
@click.option(
    "--cache-dir",
    type=click.Path(path_type=Path),
    default=DATA / "fotmob_cache",
)
@click.option("--cache-hours", type=float, default=24.0)
@click.option("--rate", type=float, default=1.0)
@click.option("--timeout-minutes", type=int, default=15)
@_fotmob_consent
def seasons(  # noqa: PLR0913
    output_path: Path,
    cache_dir: Path,
    cache_hours: float,
    rate: float,
    timeout_minutes: int,
    fotmob_consent: str | None,
) -> None:
    """
    Refresh the catalog for the competitions in coverage.py, with country.

    The old command enumerated a translation mapping that does not know
    Premier League exists, and it swallowed every league that failed.
    This one asks for the competitions we chose and names the failures.
    """
    _require_consent(fotmob_consent)
    client = _client(cache_dir, rate, cache_hours)
    deadline = datetime.now(tz=UTC) + timedelta(minutes=timeout_minutes)
    catalog = {
        (int(row["league_id"]), str(row["season"])): row
        for row in _read_jsonl(output_path)
    }
    failures, refreshed = [], 0
    for competition in ALL:
        if datetime.now(tz=UTC) > deadline:
            failures.append("time budget spent before the whole list")
            break
        try:
            league = client.get_league(competition.id)
        except RateLimitedError:
            raise
        except Exception as error:  # noqa: BLE001
            failures.append(f"{competition.name} ({competition.id}): {error}")
            continue
        refreshed += 1
        for season in league.seasons:
            catalog[competition.id, season] = {
                "league_id": competition.id,
                "league_name": league.name,
                "country": league.country,
                "gender": league.gender,
                "season": season,
            }
    output_path.write_text(
        "".join(json.dumps(row) + "\n" for row in catalog.values()),
        encoding="utf-8",
    )
    click.echo(
        f"competitions refreshed {refreshed}/{len(ALL)}, catalog rows {len(catalog)}, "
        f"requests sent {client.stats.sent}, cache hits {client.stats.cache_hits}",
    )
    for failure in failures:
        click.echo(f"  failed: {failure}", err=True)


@cli.command()
@click.option(
    "--cache-dir",
    type=click.Path(path_type=Path),
    default=DATA / "fotmob_cache",
)
@click.option("--cache-hours", type=float, default=24.0)
@click.option("--rate", type=float, default=1.0)
@click.option("--days", type=int, default=30, help="How far ahead to look.")
@click.option("--tier", "tiers", type=int, multiple=True, default=(1, 2))
@click.option("--competition", "competition_ids", type=int, multiple=True)
@_fotmob_consent
def upcoming(  # noqa: PLR0913
    cache_dir: Path,
    cache_hours: float,
    rate: float,
    days: int,
    tiers: tuple[int, ...],
    competition_ids: tuple[int, ...],
    fotmob_consent: str | None,
) -> None:
    """
    List future knockout fixtures, which is where a keeper's sheet starts.

    A listing knows the match id, the date, the round and both team ids
    weeks ahead. It does not know the lineup, and neither does anyone
    else until about an hour before kickoff, so the probable squad has
    to come from each team's recent collected lineups, where team_id,
    starter and substitutions are now stored.
    """
    _require_consent(fotmob_consent)
    client = _client(cache_dir, rate, cache_hours)
    now = datetime.now(tz=UTC)
    rows = []
    for competition in select(SHOOTOUTS, tiers, competition_ids):
        try:
            fixtures = parse_fixtures(client.get_league_page(competition.id))
        except RateLimitedError:
            raise
        except Exception as error:  # noqa: BLE001
            click.echo(f"  failed: {competition.name}: {error}", err=True)
            continue
        rows += [
            (fixture.start_at, competition.name, fixture)
            for fixture in fixtures
            if not fixture.finished
            and now <= fixture.start_at <= now + timedelta(days=days)
        ]
    for when, name, fixture in sorted(
        rows, key=lambda row: (row[0], row[1], row[2].id),
    ):
        click.echo(
            f"{when:%Y-%m-%d %H:%M}  {name} round {fixture.round}  "
            f"{fixture.home_name} ({fixture.home_id}) v "
            f"{fixture.away_name} ({fixture.away_id})  match {fixture.id}",
        )
    click.echo(
        f"{len(rows)} fixtures, requests sent {client.stats.sent}, "
        f"cache hits {client.stats.cache_hits}",
    )


@cli.command()
@click.argument(
    "matches_path",
    type=click.Path(exists=True, path_type=Path),
    default=DATA / "matches.jsonl",
)
@click.argument(
    "output_path",
    type=click.Path(path_type=Path),
    default=DATA / "players.jsonl",
)
@click.option(
    "--cache-dir",
    type=click.Path(path_type=Path),
    default=DATA / "fotmob_cache",
)
@click.option("--cache-hours", type=float, default=24.0)
@click.option("--rate", type=float, default=1.0)
@click.option("--workers", type=int, default=4)
@click.option("--timeout-minutes", type=int, default=60)
@_fotmob_consent
def players(  # noqa: PLR0913
    matches_path: Path,
    output_path: Path,
    cache_dir: Path,
    cache_hours: float,
    rate: float,
    workers: int,
    timeout_minutes: int,
    fotmob_consent: str | None,
) -> None:
    """Fetch profiles for kickers and keepers we do not have yet."""
    _require_consent(fotmob_consent)
    client = _client(cache_dir, rate, cache_hours)
    deadline = datetime.now(tz=UTC) + timedelta(minutes=timeout_minutes)
    wanted = {
        int(person)
        for row in _read_jsonl(matches_path)
        for penalty in row.get("penalties", [])
        for person in (penalty.get("player_id"), penalty.get("keeper_id"))
        if person and int(person) > 0
    }
    known = {int(row["id"]) for row in _read_jsonl(output_path)}
    todo = sorted(wanted - known)
    failures, stored = [], 0
    with output_path.open("a", encoding="utf-8") as f:
        for start in range(0, len(todo), workers * 4):
            if datetime.now(tz=UTC) > deadline:
                failures.append("time budget spent, the rest resume next run")
                break
            batch = todo[start : start + workers * 4]
            with ThreadPoolExecutor(max_workers=workers) as executor:
                results = list(executor.map(lambda pid: _player(client, pid), batch))
            for player_id, player, error in results:
                if isinstance(error, RateLimitedError):
                    raise error
                if error is not None:
                    failures.append(f"player {player_id}: {error}")
                    continue
                assert player is not None  # noqa: S101
                f.write(player.model_dump_json() + "\n")
                f.flush()
                stored += 1
    click.echo(
        f"players stored {stored} of {len(todo)} planned, "
        f"requests sent {client.stats.sent}, cache hits {client.stats.cache_hits}",
    )
    for failure in failures[:20]:
        click.echo(f"  failed: {failure}", err=True)


@cli.command("dedupe-state")
@click.argument("state_path", type=click.Path(exists=True, path_type=Path))
def dedupe_state(state_path: Path) -> None:
    """
    Remove exact duplicate lines from a state file. Local, no network.

    A bug recorded shootouts without a shotmap twice, once on the way
    through and once at the end, with the same timestamp on both lines.
    Resume never noticed, because reading collapses by match id, but
    counting lines inflated the pilot. Only exact duplicates go: a match
    that errored on one run and was stored on the next keeps both lines,
    because that history is real.
    """
    lines = [
        line
        for line in state_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    kept = list(dict.fromkeys(lines))
    if len(kept) != len(lines):
        temporary = state_path.with_suffix(".tmp")
        temporary.write_text("\n".join(kept) + "\n", encoding="utf-8")
        temporary.replace(state_path)
    click.echo(
        f"{len(lines)} lines, {len(lines) - len(kept)} exact duplicates "
        f"removed, {len(kept)} kept",
    )


def _player(client: FotMob, player_id: int) -> tuple[int, Any, Exception | None]:
    try:
        return player_id, client.get_player(player_id), None
    except Exception as error:  # noqa: BLE001
        return player_id, None, error


if __name__ == "__main__":
    cli()
