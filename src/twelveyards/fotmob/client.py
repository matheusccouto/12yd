"""
HTTP client for FotMob Next.js data routes.

The client asks for as little as it can. A season listing already marks
the matches that went to penalties, so a shootout run fetches those
matches and no others, and the caller skips anything already collected
before it gets here. What does go out goes out slowly: one request per
second across all threads by default, an honest User-Agent, a disk cache
that revalidates with ETag, backoff with jitter on transient errors, and
a hard stop when the source says 429 twice. FotMob's terms do not allow
automated collection without written consent, which was already true of
the scraper this replaces; the least this code can do is ask for an order
of magnitude less than that one did, and never ask twice.
"""

import gzip
import hashlib
import json
import logging
import random
import re
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlencode

import httpx

from .models import (
    League,
    Match,
    Penalty,
    Period,
    Player,
    Position,
    Round,
    Score,
    ShootoutKick,
    Shot,
    Status,
    Substitution,
    Team,
)

USER_AGENT: str = "12yd/0.1 (+https://github.com/matheusccouto/12yd; personal research)"
HTTP_TIMEOUT_SECONDS: float = 20.0
FLOOR_DATETIME = datetime(2016, 1, 1, tzinfo=UTC)
# The shotmap has a floor around 2020/2021 in the well covered
# competitions and later elsewhere, whatever the catalog lists.
SHOTMAP_FLOOR = datetime(2020, 7, 1, tzinfo=UTC)
MAX_ATTEMPTS = 3

logger = logging.getLogger(__name__)


class RateLimitedError(Exception):
    """The source asked us to stop, so the run stops."""


@dataclass
class Stats:
    """What a run cost the source."""

    requests: int = 0
    revalidations: int = 0
    cache_hits: int = 0
    retries: int = 0

    @property
    def sent(self) -> int:
        """Requests that actually left the machine."""
        return self.requests + self.revalidations


@dataclass(frozen=True)
class Fixture:
    """
    One match as a season listing describes it, before fetching it.

    Future fixtures come through here too, with ids and both teams,
    which is what a pre-match sheet needs to start from.
    """

    id: int
    start_at: datetime
    finished: bool
    after_penalties: bool
    home_name: str
    away_name: str
    home_id: int | None = None
    away_id: int | None = None
    round: str | None = None


class _RateLimiter:
    """Space requests evenly, across threads, without bursts."""

    def __init__(self, per_second: float) -> None:
        self._interval = 1.0 / per_second if per_second > 0 else 0.0
        self._lock = threading.Lock()
        self._next_at = 0.0

    def wait(self) -> None:
        """Block until this thread's slot."""
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_at)
            self._next_at = slot + self._interval
        if slot > now:
            time.sleep(slot - now)


class FotMob:
    """FotMob client with a disk cache and a global rate limit."""

    def __init__(
        self,
        cache_dir: Path | None = Path("data/fotmob_cache"),
        cache_hours: float = 24.0,
        requests_per_second: float = 1.0,
        timeout: float = HTTP_TIMEOUT_SECONDS,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Create a client. cache_hours is how long a response is fresh."""
        self.stats = Stats()
        self._cache_dir = cache_dir
        self._cache_seconds = cache_hours * 3600
        self._limiter = _RateLimiter(requests_per_second)
        self._build_id: str | None = None
        self._build_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._rate_limited = 0
        self._http = httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            transport=transport,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        )

    @property
    def build_id(self) -> str:
        """
        Fetch buildId from the homepage once per client.

        The old regex required the script tag to end right after the type
        attribute, and the homepage now carries crossorigin too, so the
        scraper raised here on every run.
        """
        with self._build_lock:
            if self._build_id is not None:
                return self._build_id
            response = self._send("https://www.fotmob.com/")
            match = re.search(
                r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>',
                response.text,
                re.DOTALL,
            )
            if match is None:
                msg = "Could not find __NEXT_DATA__ on the FotMob homepage"
                raise RuntimeError(msg)
            self._build_id = str(json.loads(match.group(1))["buildId"])
            return self._build_id

    def get(self, path: str, params: dict[str, str] | None = None) -> dict[str, Any]:
        """
        Fetch a Next.js JSON route, from cache when it is still fresh.

        The cache key leaves buildId out, so a FotMob deploy does not
        throw the cache away. A stale entry revalidates with its ETag and
        usually comes back 304 with no body.
        """
        query = f"?{urlencode(params)}" if params else ""
        key = f"{path}.json{query}"
        cached = self._read_cache(key)
        if cached and time.time() - cached[0] < self._cache_seconds:
            with self._stats_lock:
                self.stats.cache_hits += 1
            return cast("dict[str, Any]", json.loads(cached[2]))

        url = f"https://www.fotmob.com/_next/data/{self.build_id}/{key}"
        headers = {"If-None-Match": cached[1]} if cached and cached[1] else None
        response = self._send(url, headers=headers, allow_304=cached is not None)
        if response.status_code == 304 and cached:  # noqa: PLR2004
            self._write_cache(key, cached[1], cached[2])
            return cast("dict[str, Any]", json.loads(cached[2]))
        self._write_cache(key, response.headers.get("etag"), response.content)
        return cast("dict[str, Any]", response.json())

    def _send(
        self,
        url: str,
        headers: dict[str, str] | None = None,
        allow_304: bool = False,  # noqa: FBT001, FBT002
    ) -> httpx.Response:
        """Send one request, slowly, with backoff and a 429 hard stop."""
        last_error: Exception | None = None
        for attempt in range(MAX_ATTEMPTS):
            self._limiter.wait()
            try:
                response = self._http.get(url, headers=headers)
            except httpx.RequestError as error:
                last_error = error
                self._back_off(attempt)
                continue
            with self._stats_lock:
                if response.status_code == 304:  # noqa: PLR2004
                    self.stats.revalidations += 1
                else:
                    self.stats.requests += 1
            if response.status_code == 429:  # noqa: PLR2004
                self._rate_limited += 1
                if self._rate_limited > 1:
                    msg = "FotMob returned 429 twice; stopping instead of insisting"
                    raise RateLimitedError(msg)
                wait = _retry_after(response) or 60.0
                logger.warning("429 from FotMob, waiting %.0fs as asked", wait)
                time.sleep(wait)
                continue
            if response.status_code >= 500:  # noqa: PLR2004
                last_error = httpx.HTTPStatusError(
                    f"{response.status_code} for {url}",
                    request=response.request,
                    response=response,
                )
                self._back_off(attempt, _retry_after(response))
                continue
            if allow_304 and response.status_code == 304:  # noqa: PLR2004
                return response
            response.raise_for_status()
            return response
        raise last_error or RuntimeError(f"Gave up on {url}")

    def _back_off(self, attempt: int, retry_after: float | None = None) -> None:
        with self._stats_lock:
            self.stats.retries += 1
        time.sleep(retry_after or (2**attempt) + random.uniform(0, 1))  # noqa: S311

    def _cache_path(self, key: str) -> Path | None:
        if self._cache_dir is None:
            return None
        digest = hashlib.sha256(key.encode()).hexdigest()[:32]
        return self._cache_dir / f"{digest}.json.gz"

    def _read_cache(self, key: str) -> tuple[float, str | None, bytes] | None:
        path = self._cache_path(key)
        if path is None or not path.exists():
            return None
        try:
            entry = json.loads(gzip.decompress(path.read_bytes()))
        except (OSError, ValueError):
            return None
        if entry.get("key") != key:
            return None
        return entry["stored_at"], entry.get("etag"), entry["body"].encode()

    def _write_cache(self, key: str, etag: str | None, body: bytes) -> None:
        path = self._cache_path(key)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "key": key,
            "etag": etag,
            "stored_at": time.time(),
            "body": body.decode(),
        }
        path.write_bytes(gzip.compress(json.dumps(entry).encode()))

    def get_league_page(
        self,
        league_id: int,
        season: str | None = None,
    ) -> dict[str, Any]:
        """Fetch a league page, which carries seasons and fixtures together."""
        params = {"season": season} if season else None
        return cast(
            "dict[str, Any]",
            self.get(f"leagues/{league_id}", params)["pageProps"],
        )

    def get_league(self, league_id: int) -> League:
        """Get details and available seasons for a league."""
        return parse_league(self.get_league_page(league_id))

    def list_fixtures(self, league_id: int, season: str) -> list[Fixture]:
        """List a season's fixtures. One request names every shootout in it."""
        return parse_fixtures(self.get_league_page(league_id, season))

    def get_match(self, match_id: int) -> Match:
        """Get a match. A match without a shotmap is still a match."""
        return parse_match(self.get(f"match/{match_id}")["pageProps"])

    def get_player(self, player_id: int) -> Player:
        """Get a player's profile, which is where the preferred foot lives."""
        return parse_player(player_id, self.get(f"players/{player_id}")["pageProps"])


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("retry-after")
    if not value:
        return None
    try:
        return min(float(value), 600.0)
    except ValueError:
        return None


def parse_league(data: dict[str, Any]) -> League:
    """Parse league details out of a league page."""
    return League(
        id=int(data["details"]["id"]),
        name=data["details"]["name"],
        seasons=[str(s) for s in data["allAvailableSeasons"]],
        country=data["details"].get("country"),
        gender=data["details"].get("gender"),
    )


def _id_of(team: dict[str, Any] | None) -> int | None:
    return int(team["id"]) if team and team.get("id") else None


def parse_fixtures(data: dict[str, Any]) -> list[Fixture]:
    """Parse the fixture list, keeping the afterpenalties mark."""
    fixtures = []
    for match in (data.get("fixtures") or {}).get("allMatches") or []:
        status = match.get("status") or {}
        if not status.get("utcTime"):
            continue
        fixtures.append(
            Fixture(
                id=int(match["id"]),
                start_at=datetime.fromisoformat(status["utcTime"]),
                finished=bool(status.get("finished")),
                after_penalties=(status.get("reason") or {}).get("longKey")
                == "afterpenalties",
                home_name=(match.get("home") or {}).get("name") or "",
                away_name=(match.get("away") or {}).get("name") or "",
                home_id=_id_of(match.get("home")),
                away_id=_id_of(match.get("away")),
                round=str(match["round"]) if match.get("round") is not None else None,
            ),
        )
    return fixtures


def parse_player(player_id: int, data: dict[str, Any]) -> Player:
    """Parse a player profile."""
    player = data.get("data") or {}
    info = {
        item.get("translationKey"): item
        for item in player.get("playerInformation") or []
    }
    foot = ((info.get("preferred_foot") or {}).get("value") or {}).get("key")
    height = ((info.get("height_sentencecase") or {}).get("value") or {}).get(
        "numberValue",
    )
    # Market value and club are today's, so they stay out: using them on a
    # 2021 shootout is looking at the future. Height does not change.
    return Player(
        id=int(player.get("id") or player_id),
        name=player.get("name") or f"Player {player_id}",
        position=Position(id=(player.get("primaryTeam") or {}).get("positionId")),
        age=player.get("age"),
        market_value=None,
        kicking_foot=foot,
        country_code=(info.get("country_sentencecase") or {}).get("countryCode"),
        height_cm=int(height) if height else None,
    )


def _lineup(
    content: dict[str, Any],
) -> tuple[list[Player], dict[str, Any], dict[str, Any]]:
    lineup = content.get("lineup") or {}
    home, away = lineup.get("homeTeam") or {}, lineup.get("awayTeam") or {}
    players = [
        Player(
            id=int(p["id"]),
            name=p["name"],
            age=p.get("age"),
            position=Position(id=p.get("usualPlayingPositionId")),
            market_value=p.get("marketValue"),
            team_id=int(team["id"]) if team.get("id") else None,
            starter=starter,
            match_position_id=p.get("positionId"),
            shirt_number=str(p["shirtNumber"]) if p.get("shirtNumber") else None,
            country_code=p.get("countryCode"),
        )
        for team in (home, away)
        for starter, group in ((True, "starters"), (False, "subs"))
        for p in team.get(group) or []
    ]
    return players, home, away


def _substitutions(events: list[dict[str, Any]]) -> list[Substitution]:
    substitutions = []
    for event in events:
        if event.get("type") != "Substitution":
            continue
        swap = event.get("swap") or [{}, {}]
        coming = swap[0] if len(swap) > 0 else {}
        going = swap[1] if len(swap) > 1 else {}
        substitutions.append(
            Substitution(
                time=event.get("time"),
                is_home=bool(event.get("isHome")),
                player_in_id=int(coming["id"]) if coming.get("id") else None,
                player_in_name=coming.get("name"),
                player_out_id=int(going["id"]) if going.get("id") else None,
                player_out_name=going.get("name"),
            ),
        )
    return substitutions


def parse_match(data: dict[str, Any]) -> Match:
    """
    Parse a match page, keeping what the response already carried.

    Penalty order is the shotmap array order. Sorting by penalty id
    breaks two good shootouts to fix one bad one, so nothing here sorts.
    """
    content = data.get("content") or {}
    general = data["general"]
    header = (data.get("header") or {}).get("status") or {}
    players, home, away = _lineup(content)

    penalties = [
        Penalty(
            id=int(shot["id"]),
            player_id=int(shot["playerId"]),
            team_id=int(shot["teamId"]),
            period=shot["period"],
            shot=Shot(
                x=shot["onGoalShot"]["x"],
                y=shot["onGoalShot"]["y"],
                zoom=shot["onGoalShot"]["zoomRatio"],
            ),
            outcome=shot["eventType"],
            shot_type=shot.get("shotType"),
            keeper_id=shot.get("keeperId"),
            goal_crossed_y=shot.get("goalCrossedY"),
            goal_crossed_z=shot.get("goalCrossedZ"),
            is_on_target=shot.get("isOnTarget"),
            expected_goals_on_target=shot.get("expectedGoalsOnTarget"),
        )
        for shot in (content.get("shotmap") or {}).get("shots") or []
        if shot.get("situation") == "Penalty" and shot.get("onGoalShot")
    ]
    with_coordinate = {p.player_id for p in penalties if p.period == "PenaltyShootout"}

    events = ((content.get("matchFacts") or {}).get("events")) or {}
    shootout_kicks = [
        ShootoutKick(
            sequence=index,
            player_id=(event.get("player") or {}).get("id"),
            player_name=(event.get("player") or {}).get("name"),
            is_home=bool(event.get("isHome")),
            scored=event.get("type") == "Goal",
            score_after_home=(event.get("penShootoutScore") or [None, None])[0],
            score_after_away=(event.get("penShootoutScore") or [None, None])[1],
            has_coordinate=(event.get("player") or {}).get("id") in with_coordinate,
        )
        for index, event in enumerate(
            events.get("penaltyShootoutEvents") or [],
            start=1,
        )
    ]

    reason = header.get("reason") or {}
    return Match(
        id=int(general["matchId"]),
        league_id=int(general.get("parentLeagueId") or 0),
        home_team=Team(
            id=int(general["homeTeam"]["id"]),
            name=general["homeTeam"]["name"],
        ),
        away_team=Team(
            id=int(general["awayTeam"]["id"]),
            name=general["awayTeam"]["name"],
        ),
        round=Round(
            match=general.get("matchRound"),
            league=general.get("leagueRoundName"),
        ),
        start_at=general["matchTimeUTCDate"],
        status=Status(
            started=bool(header.get("started")),
            finished=bool(header.get("finished")),
            cancelled=bool(header.get("cancelled", False)),
            awarded=bool(header.get("awarded", False)),
            period=Period(
                slug=reason.get("longKey") or "",
                name=reason.get("long") or "",
            ),
        ),
        score=Score(label=header.get("scoreStr")),
        penalties=penalties,
        players=players,
        country_code=general.get("countryCode"),
        coverage_level=general.get("coverageLevel"),
        home_formation=home.get("formation"),
        away_formation=away.get("formation"),
        home_red_cards=header.get("numberOfHomeRedCards"),
        away_red_cards=header.get("numberOfAwayRedCards"),
        substitutions=_substitutions(events.get("events") or []),
        shootout_kicks=shootout_kicks,
    )
