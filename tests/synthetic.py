"""
Invented FotMob-shaped responses, written by hand.

No real payload belongs in this repo: the study is private and the
dataset is not for publication, so the tests build the smallest
structure the parser reads and fill it with made-up teams.
"""

from typing import Any


def player(pid: int, name: str, position: int, starter: bool = True) -> dict[str, Any]:  # noqa: FBT001, FBT002
    """Make one lineup player."""
    return {
        "id": pid,
        "name": name,
        "age": 27,
        "usualPlayingPositionId": position,
        "positionId": 11 if position == 0 else 85,
        "shirtNumber": "1" if position == 0 else "9",
        "countryCode": "BRA",
        "marketValue": 1000000.0 if starter else None,
    }


def team(team_id: int, name: str, keeper: str) -> dict[str, Any]:
    """Make a lineup with a starting keeper and one on the bench."""
    return {
        "id": team_id,
        "name": name,
        "formation": "4-3-3",
        "starters": [
            player(team_id * 100, keeper, 0),
            player(team_id * 100 + 1, f"{name} Striker", 3),
        ],
        "subs": [
            player(team_id * 100 + 50, f"{name} Reserve Keeper", 0, starter=False),
        ],
    }


def shot(
    pid: int,
    team_id: int,
    keeper: int,
    period: str,
    outcome: str = "Goal",
) -> dict[str, Any]:
    """Make one penalty shot."""
    return {
        "id": pid * 10,
        "eventType": outcome,
        "teamId": team_id,
        "playerId": pid,
        "period": period,
        "situation": "Penalty",
        "shotType": "RightFoot",
        "keeperId": keeper,
        "goalCrossedY": 36.0,
        "goalCrossedZ": 0.2,
        "isOnTarget": True,
        "expectedGoalsOnTarget": 0.8,
        "onGoalShot": {"x": 0.3, "y": 0.05, "zoomRatio": 1},
    }


def match_page(coverage: str = "xG") -> dict[str, Any]:
    """Make a shootout, with or without a shotmap."""
    kicks = [
        (1001, 10, True, "Goal", [1, 0]),
        (2001, 20, False, "MissedPenalty", [1, 0]),
        (1002, 10, True, "Goal", [2, 0]),
        (2002, 20, False, "Goal", [2, 1]),
    ]
    shots = [shot(1001, 10, 2000, "SecondHalf")]
    shots += [
        shot(
            pid,
            team_id,
            2000 if is_home else 1000,
            "PenaltyShootout",
            "Goal" if kind == "Goal" else "AttemptSaved",
        )
        for pid, team_id, is_home, kind, _ in kicks
    ]
    return {
        "general": {
            "matchId": "999",
            "parentLeagueId": 132,
            "countryCode": "ENG",
            "coverageLevel": coverage,
            "matchRound": "3",
            "leagueRoundName": "3",
            "homeTeam": {"id": 10, "name": "Alpha"},
            "awayTeam": {"id": 20, "name": "Beta"},
            "matchTimeUTCDate": "2025-01-12T15:00:00.000Z",
        },
        "header": {
            "status": {
                "started": True,
                "finished": True,
                "cancelled": False,
                "awarded": False,
                "scoreStr": "1 - 1",
                "numberOfHomeRedCards": 0,
                "numberOfAwayRedCards": 1,
                "reason": {"longKey": "afterpenalties", "long": "Pen 2 - 1"},
            },
        },
        "content": {
            "shotmap": {"shots": shots if coverage == "xG" else []},
            "lineup": {
                "homeTeam": team(10, "Alpha", "Alpha Keeper"),
                "awayTeam": team(20, "Beta", "Beta Keeper"),
            },
            "matchFacts": {
                "events": {
                    "events": [
                        {
                            "type": "Substitution",
                            "time": 110,
                            "isHome": True,
                            "swap": [
                                {"id": "1050", "name": "Alpha Reserve Keeper"},
                                {"id": "1000", "name": "Alpha Keeper"},
                            ],
                        },
                    ],
                    "penaltyShootoutEvents": [
                        {
                            "type": kind,
                            "isHome": is_home,
                            "player": {"id": pid, "name": f"Player {pid}"},
                            "penShootoutScore": score,
                        }
                        for pid, _, is_home, kind, score in kicks
                    ],
                },
            },
        },
    }


def league_page() -> dict[str, Any]:
    """Make a season listing with a shootout, a plain match and a future one."""

    def fixture(
        fid: int,
        when: str,
        reason: str | None,
        *,
        finished: bool,
    ) -> dict[str, Any]:
        return {
            "id": str(fid),
            "round": "3",
            "home": {"id": "10", "name": "Alpha"},
            "away": {"id": "20", "name": "Beta"},
            "status": {
                "utcTime": when,
                "finished": finished,
                "started": finished,
                "reason": {"longKey": reason} if reason else None,
            },
        }

    return {
        "details": {
            "id": 132,
            "name": "Example Cup",
            "country": "ENG",
            "gender": "male",
            "selectedSeason": "2025/2026",
        },
        "allAvailableSeasons": ["2025/2026", "2024/2025", "2010/2011"],
        "fixtures": {
            "allMatches": [
                fixture(999, "2025-01-12T15:00:00Z", "afterpenalties", finished=True),
                fixture(1000, "2025-01-13T15:00:00Z", "finished", finished=True),
                fixture(1001, "2027-01-08T19:30:00Z", None, finished=False),
            ],
        },
    }


def player_page() -> dict[str, Any]:
    """Make a player profile."""
    return {
        "data": {
            "id": 1001,
            "name": "Alpha Striker",
            "age": 27,
            "primaryTeam": {"positionId": 3},
            "playerInformation": [
                {"translationKey": "preferred_foot", "value": {"key": "right"}},
                {
                    "translationKey": "height_sentencecase",
                    "value": {"numberValue": 183},
                },
                {
                    "translationKey": "country_sentencecase",
                    "value": {"key": None},
                    "countryCode": "BRA",
                },
                {"translationKey": "transfer_value", "value": {"numberValue": 5000000}},
            ],
        },
    }
