"""Tests for the directed collection, the state file and the old data."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pytest
from click.testing import CliRunner

from scripts import scraper
from scripts.predict import FEATURES, prepare_features
from scripts.scraper import (
    Plan,
    Store,
    Summary,
    cli,
    collect,
    recent_seasons,
    season_years,
)
from tests.synthetic import match_page
from twelveyards.fotmob.client import Fixture, FotMob, Stats, parse_match
from twelveyards.fotmob.coverage import HISTORY, SHOOTOUTS, Competition, select
from twelveyards.fotmob.models import Match

CUP = Competition(132, "FA Cup", "ENG", 1, "test")


def fixture(match_id: int, shootout: bool = True, year: int = 2025) -> Fixture:  # noqa: FBT001, FBT002
    """Make one listed fixture."""
    return Fixture(
        id=match_id,
        start_at=datetime(year, 1, 12, tzinfo=UTC),
        finished=True,
        after_penalties=shootout,
        home_name="Home",
        away_name="Away",
        round="3",
    )


class FakeClient:
    """A FotMob that answers from fixtures and counts what it was asked."""

    def __init__(self, fixtures: list[Fixture], matches: dict[int, str]) -> None:
        """Answer one season listing and the matches named by fixture file."""
        self.stats = Stats()
        self.fixtures = fixtures
        self.matches = matches
        self.asked: list[int] = []

    def get_league_page(
        self,
        league_id: int,
        season: str | None = None,  # noqa: ARG002
    ) -> dict[str, Any]:
        """Return a league page with two seasons."""
        self.stats.requests += 1
        return {
            "details": {
                "id": league_id,
                "name": "FA Cup",
                "country": "ENG",
                "gender": "male",
                "selectedSeason": "2025/2026",
            },
            "allAvailableSeasons": ["2025/2026", "2024/2025", "2010/2011"],
            "fixtures": {"allMatches": []},
        }

    def list_fixtures(self, league_id: int, season: str) -> list[Fixture]:  # noqa: ARG002
        """Return the canned listing."""
        self.stats.requests += 1
        return self.fixtures

    def get_match(self, match_id: int) -> Match:
        """Parse the canned match, or fail the way a bad page would."""
        self.stats.requests += 1
        self.asked.append(match_id)
        name = self.matches[match_id]
        if name == "error":
            msg = "boom"
            raise RuntimeError(msg)
        empty = name == "empty"
        match = parse_match(match_page(coverage="xG" if name == "full" else "lower"))
        update = {"id": match_id, "shootout_kicks": []} if empty else {"id": match_id}
        return match.model_copy(update=update)


def run(
    client: FakeClient,
    store: Store,
    *,
    shootouts_only: bool = True,
    dry_run: bool = False,
    refresh_known: bool = False,
) -> Summary:
    """Collect the cup with test defaults."""
    plan = Plan(
        shootouts_only=shootouts_only,
        season="2024/2025",
        deadline=datetime.now(tz=UTC) + timedelta(minutes=5),
        workers=2,
        dry_run=dry_run,
        refresh_known=refresh_known,
    )
    return collect(cast("FotMob", client), store, [CUP], plan)


def test_only_shootouts_are_fetched_and_failures_are_written_down(
    tmp_path: Path,
) -> None:
    """Test the whole point: the listing decides, and nothing vanishes."""
    client = FakeClient(
        [
            fixture(1),
            fixture(2),
            fixture(3, shootout=False),
            fixture(4),
            fixture(5, year=2018),
        ],
        {1: "full", 2: "lower", 4: "error"},
    )
    store = Store(tmp_path / "matches.jsonl", tmp_path / "state.jsonl")
    summary = run(client, store)

    assert sorted(client.asked) == [1, 2, 4]
    assert summary.shootouts == 2
    assert summary.shootouts_with_coordinates == 1
    assert summary.no_shotmap == 1
    assert len(summary.failures) == 1
    state = [
        json.loads(line) for line in (tmp_path / "state.jsonl").read_text().splitlines()
    ]
    assert {row["id"]: row["result"] for row in state} == {
        1: "stored",
        2: "no_shotmap",
        4: "error",
    }
    assert len((tmp_path / "matches.jsonl").read_text().splitlines()) == 2


def test_rerun_resumes_instead_of_refetching(tmp_path: Path) -> None:
    """Test that settled matches cost nothing and errors get another try."""
    store = Store(tmp_path / "matches.jsonl", tmp_path / "state.jsonl")
    fixtures = [fixture(1), fixture(2), fixture(4)]
    run(
        FakeClient(
            fixtures,
            {1: "full", 2: "lower", 4: "error"},
        ),
        store,
    )

    again = FakeClient(fixtures, {4: "full"})
    summary = run(again, Store(tmp_path / "matches.jsonl", tmp_path / "state.jsonl"))

    assert again.asked == [4]
    assert summary.skipped_known == 2


def test_history_keeps_penalty_matches_and_settles_the_rest(tmp_path: Path) -> None:
    """Test whole-season collection without storing empty matches."""
    client = FakeClient(
        [fixture(1, shootout=False), fixture(2, shootout=False)],
        {1: "full", 2: "empty"},
    )
    store = Store(tmp_path / "matches.jsonl", tmp_path / "state.jsonl")
    summary = run(client, store, shootouts_only=False)

    assert summary.matches_stored == 1
    assert store.is_settled(2)


def test_refresh_replaces_the_match_and_leaves_other_lines_alone(
    tmp_path: Path,
) -> None:
    """Test re-fetching known shootouts for the richer schema."""
    matches = tmp_path / "matches.jsonl"
    matches.write_text(
        '{"id":1,"old":true}\n{"id": 9, "untouched": 1}\n',
        encoding="utf-8",
    )
    store = Store(matches, tmp_path / "state.jsonl")
    summary = run(
        FakeClient([fixture(1)], {1: "full"}),
        store,
        refresh_known=True,
    )
    store.apply_refreshes()

    lines = matches.read_text(encoding="utf-8").splitlines()
    assert summary.matches_refreshed == 1
    assert json.loads(lines[0])["coverage_level"] == "xG"
    assert lines[1] == '{"id": 9, "untouched": 1}'


def test_dry_run_prices_the_run(tmp_path: Path) -> None:
    """Test that a dry run lists and counts without fetching a match."""
    client = FakeClient([fixture(1), fixture(2)], {})
    summary = run(
        client,
        Store(tmp_path / "m.jsonl", tmp_path / "s.jsonl"),
        dry_run=True,
    )

    assert client.asked == []
    assert summary.planned == 2
    assert "2 match requests would follow" in summary.report(
        cast("FotMob", client),
        dry_run=True,
    )


def test_season_selection() -> None:
    """Test newest usable seasons, across the labels FotMob uses."""
    assert season_years("2024 Qatar") == (2024, 2024)
    seasons = ["2010/2011", "2025/2026", "2019/2020", "2024/2025", "2020/2021"]
    since = datetime(2020, 7, 1, tzinfo=UTC)
    assert recent_seasons(seasons, 2, since) == ["2025/2026", "2024/2025"]
    assert "2010/2011" not in recent_seasons(seasons, 9, since)


def test_coverage_is_explicit_and_ordered() -> None:
    """Test that cups come first and the missing leagues are named."""
    assert SHOOTOUTS[0].name == "EFL Cup"
    assert {c.id for c in HISTORY} >= {47, 55, 87, 53, 54, 268}
    assert len({c.id for c in SHOOTOUTS + HISTORY}) == len(SHOOTOUTS) + len(HISTORY)
    assert [c.id for c in select(SHOOTOUTS, ids=(132,))] == [132]


def test_predict_reads_old_new_and_shotmap_less_rows(tmp_path: Path) -> None:
    """Test that the richer schema does not break feature preparation."""
    new = parse_match(match_page())
    empty = parse_match(match_page(coverage="lower"))
    old = json.loads(new.model_dump_json())
    old["id"] = 123
    old["start_at"] = "2024-06-12T15:00:00Z"
    for key in (
        "country_code",
        "coverage_level",
        "home_formation",
        "away_formation",
        "home_red_cards",
        "away_red_cards",
        "substitutions",
        "shootout_kicks",
    ):
        old.pop(key)
    for penalty in old["penalties"]:
        for key in (
            "shot_type",
            "keeper_id",
            "goal_crossed_y",
            "goal_crossed_z",
            "is_on_target",
            "expected_goals_on_target",
        ):
            penalty.pop(key)
    for player in old["players"]:
        for key in (
            "team_id",
            "starter",
            "match_position_id",
            "shirt_number",
            "country_code",
            "height_cm",
        ):
            player.pop(key)

    path = tmp_path / "matches.jsonl"
    path.write_text(
        "\n".join([json.dumps(old), new.model_dump_json(), empty.model_dump_json()])
        + "\n",
        encoding="utf-8",
    )
    train, predict = prepare_features(path)

    assert len(train) == 5  # the 2025 kicks, now with history
    assert set(FEATURES) <= set(train.columns)
    assert not predict.empty


def test_shootout_without_shotmap_or_events_records_state_once(
    tmp_path: Path,
) -> None:
    """
    Test the pilot's counting bug stays fixed.

    A shootout with no shotmap and no shootout events was recorded on
    the way through and again at the end, so the state file held 553
    lines for 377 matches. Reading collapses by id, which hid it from
    resume and from every test that built a dict from the lines.
    """
    client = FakeClient([fixture(1), fixture(2)], {1: "empty", 2: "full"})
    store = Store(tmp_path / "matches.jsonl", tmp_path / "state.jsonl")
    summary = run(client, store)

    lines = (tmp_path / "state.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["result"] for line in lines] == [
        "no_shotmap",
        "stored",
    ]
    assert summary.no_shotmap == 1
    # The empty shootout is still stored, because dropping small-team
    # cup ties would hide the selection bias.
    assert summary.matches_stored == 2
    assert store.is_settled(1)


def _no_client(*_args: object) -> None:
    msg = "a client was built without consent"
    raise AssertionError(msg)


@pytest.mark.parametrize(
    "label",
    ["shootouts", "shootouts-dry-run", "history", "seasons", "upcoming", "players"],
)
def test_network_commands_refuse_without_consent(
    label: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that collection is off by default, dry runs included."""
    monkeypatch.setattr(scraper, "_client", _no_client)
    matches = tmp_path / "matches.jsonl"
    matches.write_text("", encoding="utf-8")
    commands = {
        "shootouts-dry-run": ["shootouts", "--dry-run"],
        "seasons": ["seasons", str(tmp_path / "seasons.jsonl")],
        "players": ["players", str(matches), str(tmp_path / "players.jsonl")],
    }
    args = commands.get(label, [label])

    result = CliRunner().invoke(cli, args)
    blank = CliRunner().invoke(cli, [*args, "--fotmob-consent", "  "])

    assert result.exit_code != 0
    assert "no written consent" in result.output
    assert "--fotmob-consent" in result.output
    assert blank.exit_code != 0


def test_a_named_consent_lets_the_run_through(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that the switch opens on an explicit reference, and only then."""
    client = FakeClient([fixture(1)], {1: "full"})
    monkeypatch.setattr(scraper, "_client", lambda *_args: client)

    result = CliRunner().invoke(
        cli,
        [
            "shootouts",
            "--fotmob-consent",
            "invented reference for this test",
            "--competition",
            "132",
            "--season",
            "2024/2025",
            "--matches-path",
            str(tmp_path / "matches.jsonl"),
            "--state-path",
            str(tmp_path / "state.jsonl"),
        ],
    )

    assert result.exit_code == 0, result.output
    assert client.asked == [1]
    assert "matches stored 1" in result.output


def test_dedupe_state_removes_only_exact_duplicates(tmp_path: Path) -> None:
    """Test the local repair for the pilot's state file, on invented rows."""
    duplicate = json.dumps(
        {"kind": "match", "id": 1, "result": "no_shotmap", "at": "2026-01-01"},
    )
    errored = json.dumps(
        {"kind": "match", "id": 2, "result": "error", "at": "2026-01-01"},
    )
    stored = json.dumps(
        {"kind": "match", "id": 2, "result": "stored", "at": "2026-01-02"},
    )
    competition = json.dumps(
        {"kind": "competition", "id": 132, "result": "error", "at": "2026-01-01"},
    )
    state = tmp_path / "scrape_state.jsonl"
    rows = [duplicate, errored, duplicate, stored, competition, ""]
    state.write_text("\n".join(rows) + "\n", encoding="utf-8")

    result = CliRunner().invoke(cli, ["dedupe-state", str(state)])

    assert result.exit_code == 0, result.output
    assert "1 exact duplicates removed, 4 kept" in result.output
    # Match 2 keeps both lines: an error and then a success is history,
    # not a duplicate.
    assert state.read_text(encoding="utf-8").splitlines() == [
        duplicate,
        errored,
        stored,
        competition,
    ]
    # A clean file is left alone.
    again = CliRunner().invoke(cli, ["dedupe-state", str(state)])
    assert "0 exact duplicates removed" in again.output
