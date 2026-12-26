"""
Competitions worth collecting, in the order they should be collected.

This list is the selection. The old scraper had none: it walked the
translation mapping in whatever order the mapping came back, with a time
budget, and the first 21 leagues that produced anything became the
universe. That is how the project ended up with 3,500 Championship
matches, 2 shootouts from them, and no national cup at all.

Tier 1 is the core measured on 2026-12-19, where one season of each
competition was listed and the `afterpenalties` fixtures were counted:
91 shootouts from ten competitions, against 90 in the whole existing
dataset. Tier 2 is the same kind of competition without a measurement
yet. History leagues are the leagues the kickers actually play in; they
are collected whole, and only for the in-match penalties in them.

Ids come from data/seasons.jsonl, except the ones marked below. Those
were checked against the source on 2026-12-19, because the enumeration
the old scraper used does not contain Premier League, Serie A, LaLiga or
Coupe de France at all, and it dropped Ligue 1, the German Bundesliga
and Copa del Rey silently when a league page failed.

Women's competitions are deliberately not here yet. They convert well
below the men's rate in the current data, so mixing them into the same
target is a product decision, not a scraper decision.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Competition:
    """One competition to collect, and why it is on the list."""

    id: int
    name: str
    country: str
    tier: int
    reason: str


SHOOTOUTS: tuple[Competition, ...] = (
    # Tier 1: measured, one season each, shootouts per season in the reason.
    Competition(
        133,
        "EFL Cup",
        "ENG",
        1,
        "24 shootouts in 2023/2024, 25.8% of matches",
    ),
    Competition(9067, "Copa do Brasil", "BRA", 1, "12 in 2024"),
    Competition(
        10615,
        "Conference League Qualification",
        "INT-2",
        1,
        "12 in 2023/2024",
    ),
    # 138 is not in seasons.jsonl; the old catalog lost it silently.
    Competition(138, "Copa del Rey", "ESP", 1, "11 in 2023/2024"),
    Competition(209, "DFB Pokal", "GER", 1, "7 in 2023/2024"),
    Competition(141, "Coppa Italia", "ITA", 1, "6 in 2023/2024"),
    Competition(132, "FA Cup", "ENG", 1, "5 in 2023/2024, 18 in 2024/2025"),
    Competition(10611, "Champions League Qualification", "INT-2", 1, "5 in 2023/2024"),
    Competition(
        299,
        "Copa Sudamericana",
        "INT-2",
        1,
        "5 in 2024, same players as Libertadores",
    ),
    Competition(
        10618,
        "Copa Libertadores Qualification",
        "INT-2",
        1,
        "4 in 2024, 13.3% of matches",
    ),
    # Already collected, kept here so new seasons arrive and so the
    # shootouts we have can be re-fetched with the richer schema.
    Competition(45, "Copa Libertadores", "INT-2", 1, "26 of the 90 shootouts we have"),
    Competition(73, "Europa League", "INT-2", 1, "13 of the 90"),
    Competition(10216, "Conference League", "INT-2", 1, "10 of the 90"),
    Competition(
        42,
        "Champions League",
        "INT-2",
        1,
        "6 of the 90, the kickers the product scores",
    ),
    Competition(77, "World Cup", "INT", 1, "9 of the 90"),
    Competition(50, "EURO", "INT", 1, "7 of the 90"),
    Competition(44, "Copa America", "INT", 1, "12.5% of matches in 2024"),
    # Tier 2: same shape, not measured yet. A dry run prices them.
    # 134 is not in seasons.jsonl and not in the enumeration either.
    Competition(134, "Coupe de France", "FRA", 2, "the missing big national cup"),
    Competition(10613, "Europa League Qualification", "INT-2", 2, "pure knockout"),
    Competition(10623, "Copa Sudamericana Qualification", "INT-2", 2, "pure knockout"),
    Competition(10043, "Leagues Cup", "INT-2", 2, "group draws go to penalties"),
    Competition(9305, "Copa Argentina", "ARG", 2, "single-match cup"),
    Competition(10244, "Paulista A1", "BRA", 2, "knockout ties decided on penalties"),
    Competition(9429, "Copa do Nordeste", "BRA", 2, "knockout"),
    Competition(9091, "Copa Chile", "CHI", 2, "national cup"),
    Competition(9490, "Copa Colombia", "COL", 2, "national cup"),
    Competition(151, "Turkish Cup", "TUR", 2, "national cup"),
    Competition(137, "Scottish Cup", "SCO", 2, "national cup"),
    Competition(
        142,
        "EFL Trophy",
        "ENG",
        2,
        "draws go to penalties, coverage may be thin",
    ),
    Competition(
        10077,
        "Supercopa do Brasil",
        "BRA",
        2,
        "one match, sometimes penalties",
    ),
    Competition(297, "CONCACAF Champions Cup", "INT-2", 2, "continental knockout"),
    Competition(526, "CAF Champions League", "INT-2", 2, "continental knockout"),
    Competition(525, "AFC Champions League Elite", "INT-2", 2, "continental knockout"),
    Competition(78, "FIFA Club World Cup", "INT-2", 2, "knockout"),
    Competition(10195, "World Cup Qualification UEFA", "INT", 2, "playoffs"),
    Competition(9806, "UEFA Nations League A", "INT", 2, "finals and playoffs"),
    Competition(9807, "UEFA Nations League B", "INT", 2, "playoffs"),
    Competition(9808, "UEFA Nations League C", "INT", 2, "playoffs"),
    Competition(9821, "CONCACAF Nations League", "INT", 2, "knockout"),
    Competition(298, "CONCACAF Gold Cup", "INT", 2, "knockout"),
    Competition(290, "Asian Cup", "INT", 2, "knockout"),
    Competition(66, "Summer Olympics", "INT", 2, "knockout"),
    Competition(288, "EURO U21", "INT", 2, "knockout, young kickers"),
)

# In-match penalties only. A kicker's history has to come from the
# competitions we collect: the player page lists clubs and appearances
# but no match and no coordinate, and most shootout kickers were never
# their team's taker, so there is often nothing to recover. Scraping
# their leagues shares the matches between kickers, which per-player
# backfill does not.
HISTORY: tuple[Competition, ...] = (
    # 47, 55 and 87 are not in seasons.jsonl or in the old enumeration.
    # 53 and 54 were dropped from the catalog silently.
    Competition(
        47,
        "Premier League",
        "ENG",
        1,
        "where FA Cup and EFL Cup kickers play",
    ),
    Competition(
        268,
        "Serie A",
        "BRA",
        1,
        "Brasileirao, where Libertadores kickers play",
    ),
    Competition(87, "LaLiga", "ESP", 1, "Copa del Rey kickers"),
    Competition(55, "Serie A", "ITA", 1, "Coppa Italia kickers"),
    Competition(
        54,
        "Bundesliga",
        "GER",
        1,
        "the German one; 38 in the data is Austrian",
    ),
    Competition(53, "Ligue 1", "FRA", 1, "Coupe de France kickers"),
    Competition(
        112,
        "Liga Profesional",
        "ARG",
        1,
        "Libertadores and Sudamericana kickers",
    ),
    Competition(57, "Eredivisie", "NED", 2, "already partly collected"),
    Competition(40, "First Division A", "BEL", 2, "already partly collected"),
    Competition(
        48,
        "Championship",
        "ENG",
        2,
        "EFL Cup early rounds are full of these players",
    ),
    Competition(273, "Liga de Primera", "CHI", 2, "South American kickers"),
    Competition(130, "MLS", "USA", 2, "Leagues Cup kickers"),
    Competition(230, "Liga MX", "MEX", 2, "Leagues Cup kickers"),
    Competition(536, "Saudi Pro League", "KSA", 2, "well paid penalty takers"),
)

ALL: tuple[Competition, ...] = SHOOTOUTS + HISTORY

# The approved pilot: the measured core plus Coupe de France, two
# seasons each, one of them recent. It exists to measure shotmap yield
# by competition and round before anyone commits to six seasons, and
# small-team cups stay in, with the matches that have no shotmap
# recorded rather than dropped.
PILOT_IDS: tuple[int, ...] = (*(c.id for c in SHOOTOUTS if c.tier == 1), 134)


def select(
    competitions: tuple[Competition, ...],
    tiers: tuple[int, ...] = (1, 2),
    ids: tuple[int, ...] = (),
) -> list[Competition]:
    """Pick competitions by tier, or by id when ids are given."""
    if ids:
        by_id = {c.id: c for c in ALL}
        unknown = [i for i in ids if i not in by_id]
        if unknown:
            msg = f"Competition ids not in coverage.py: {unknown}"
            raise ValueError(msg)
        return [by_id[i] for i in ids]
    return [c for c in competitions if c.tier in tiers]
