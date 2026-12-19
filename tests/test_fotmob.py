"""
Tests for the FotMob client, offline and synthetic.

The old tests hit the live site, so they never ran in CI and nobody
noticed when a markup change broke build_id. These build invented
responses by hand, because the study is private and no real payload
belongs in the repo. The shapes were checked against the source on
2026-12-19, where one FA Cup season listed 123 fixtures and marked 18
of them afterpenalties, and only 8 of those 18 carried a shotmap.
"""

from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.synthetic import league_page, match_page, player_page
from twelveyards.fotmob.client import (
    FotMob,
    RateLimitedError,
    parse_fixtures,
    parse_league,
    parse_match,
    parse_player,
)

HOME = (
    '<script id="__NEXT_DATA__" type="application/json" '
    'crossorigin="anonymous">{"buildId": "abc"}</script>'
)


def client_with(handler: Any, tmp_path: Path, cache_hours: float = 24.0) -> FotMob:  # noqa: ANN401
    """Build a client whose transport is a function, with no pacing."""
    return FotMob(
        cache_dir=tmp_path / "cache",
        requests_per_second=0,
        transport=httpx.MockTransport(handler),
        cache_hours=cache_hours,
    )


def test_shootout_match_keeps_what_the_response_carried() -> None:
    """Test a shootout: keeper, foot, lineup, substitutions and order."""
    match = parse_match(match_page())

    assert match.coverage_level == "xG"
    assert len(match.penalties) == 5
    assert [k.sequence for k in match.shootout_kicks] == [1, 2, 3, 4]
    assert all(k.has_coordinate for k in match.shootout_kicks)

    # The shotmap names the keeper who faced each kick.
    shootout = [p for p in match.penalties if p.period == "PenaltyShootout"]
    assert {p.keeper_id for p in shootout} == {1000, 2000}
    assert shootout[0].shot_type == "RightFoot"

    keepers = [p for p in match.players if p.position.id == 0 and p.starter]
    assert [(p.name, p.team_id) for p in keepers] == [
        ("Alpha Keeper", 10),
        ("Beta Keeper", 20),
    ]
    # A keeper brought on at 110 is exactly the case inference gets wrong.
    assert match.substitutions[0].player_in_name == "Alpha Reserve Keeper"
    assert match.substitutions[0].time == 110
    assert match.away_red_cards == 1


def test_match_without_shotmap_is_still_recorded() -> None:
    """Test a lower-coverage cup tie, where the old scraper returned None."""
    match = parse_match(match_page(coverage="lower"))

    assert match.coverage_level == "lower"
    assert match.penalties == []
    assert len(match.shootout_kicks) == 4
    assert not any(k.has_coordinate for k in match.shootout_kicks)
    assert match.has_shootout


def test_listing_marks_shootouts_and_keeps_future_fixtures() -> None:
    """Test the afterpenalties mark, and the future fixture a sheet needs."""
    fixtures = parse_fixtures(league_page())

    assert [f.after_penalties for f in fixtures] == [True, False, False]
    future = [f for f in fixtures if not f.finished]
    assert len(future) == 1
    assert (future[0].home_id, future[0].away_id, future[0].round) == (10, 20, "3")
    assert parse_league(league_page()).country == "ENG"


def test_player_profile() -> None:
    """Test foot and height, without today's market value."""
    player = parse_player(1001, player_page())

    assert player.kicking_foot == "right"
    assert player.height_cm == 183
    assert player.country_code == "BRA"
    assert player.market_value is None


def test_build_id_survives_extra_attributes(tmp_path: Path) -> None:
    """Test the regex that a crossorigin attribute used to break."""
    client = client_with(lambda _: httpx.Response(200, text=HOME), tmp_path)

    assert client.build_id == "abc"


def test_cache_serves_fresh_and_revalidates_stale(tmp_path: Path) -> None:
    """Test that a repeat costs nothing fresh, and a 304 when stale."""
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if request.url.path == "/":
            return httpx.Response(200, text=HOME)
        if request.headers.get("if-none-match") == 'W/"x"':
            return httpx.Response(304)
        return httpx.Response(200, json={"pageProps": {}}, headers={"etag": 'W/"x"'})

    client = client_with(handler, tmp_path)
    assert client.get("leagues/132", {"season": "2024/2025"}) == {"pageProps": {}}
    assert client.get("leagues/132", {"season": "2024/2025"}) == {"pageProps": {}}
    assert client.stats.cache_hits == 1

    stale = client_with(handler, tmp_path, cache_hours=0)
    assert stale.get("leagues/132", {"season": "2024/2025"}) == {"pageProps": {}}
    assert stale.stats.revalidations == 1
    assert calls[-1].headers["user-agent"].startswith("12yd/")


def test_second_429_stops_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that the client waits as asked once, then gives up."""
    waits = []
    monkeypatch.setattr("twelveyards.fotmob.client.time.sleep", waits.append)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/":
            return httpx.Response(200, text=HOME)
        return httpx.Response(429, headers={"retry-after": "30"})

    client = client_with(handler, tmp_path)
    with pytest.raises(RateLimitedError):
        client.get("match/1")
    assert waits == [30.0]
