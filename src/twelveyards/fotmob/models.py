"""Pydantic data models for FotMob API responses."""

from pydantic import AwareDatetime, BaseModel, computed_field


class League(BaseModel):
    """League."""

    id: int
    name: str
    seasons: list[str]
    country: str | None = None
    gender: str | None = None


class Team(BaseModel):
    """Team."""

    id: int
    name: str


class Round(BaseModel):
    """Round."""

    match: str | None = None
    league: str | None = None


class Score(BaseModel):
    """Score."""

    label: str | None = None

    @computed_field
    @property
    def home(self) -> int | None:
        """Dynamically extracts the home score from the label."""
        if not self.label or "-" not in self.label:
            return None
        return int(self.label.split("-")[0].strip())

    @computed_field
    @property
    def away(self) -> int | None:
        """Dynamically extracts the away score from the label."""
        if not self.label or "-" not in self.label:
            return None
        return int(self.label.split("-")[-1].strip())


class Period(BaseModel):
    """Period."""

    slug: str
    name: str


class Status(BaseModel):
    """Status."""

    period: Period
    started: bool
    finished: bool
    cancelled: bool
    awarded: bool


class Position(BaseModel):
    """Position."""

    id: int | None


class Player(BaseModel):
    """
    Player.

    In a match lineup, team_id and starter say which side he was on and
    whether he started. The old scraper concatenated four lists and
    threw both away, which turned the opposing goalkeeper into an
    inference. Rows collected before that fix keep them null.
    """

    id: int
    name: str
    position: Position
    age: int | None
    market_value: float | None
    kicking_foot: str | None = None
    team_id: int | None = None
    starter: bool | None = None
    match_position_id: int | None = None
    shirt_number: str | None = None
    country_code: str | None = None
    height_cm: int | None = None


class Shot(BaseModel):
    """Shot."""

    x: float
    y: float
    zoom: float


class Penalty(BaseModel):
    """
    Penalty kick, with the coordinate the model is trying to predict.

    shot_type is the foot that took this kick, which beats the preferred
    foot from the player page, and keeper_id is the goalkeeper who faced
    it, so a keeper substituted on for the shootout is not a guess.
    expected_goals_on_target is computed from where the ball went: it is
    a diagnostic of placement, never a feature.
    """

    id: int
    player_id: int
    team_id: int
    period: str
    shot: Shot
    outcome: str
    shot_type: str | None = None
    keeper_id: int | None = None
    goal_crossed_y: float | None = None
    goal_crossed_z: float | None = None
    is_on_target: bool | None = None
    expected_goals_on_target: float | None = None


class Substitution(BaseModel):
    """Substitution, so we know who was on the pitch at the shootout."""

    time: int | None = None
    is_home: bool
    player_in_id: int | None = None
    player_in_name: str | None = None
    player_out_id: int | None = None
    player_out_name: str | None = None


class ShootoutKick(BaseModel):
    """
    One shootout kick as the event list tells it, in order.

    This survives when the shotmap does not, which is exactly the small
    cup match where selection bias would otherwise stay invisible. The
    score after the kick and the final Pen X-Y in the status are answers,
    not features: they are here to check a reconstruction that must only
    ever look at earlier kicks.
    """

    sequence: int
    player_id: int | None = None
    player_name: str | None = None
    is_home: bool
    scored: bool
    score_after_home: int | None = None
    score_after_away: int | None = None
    has_coordinate: bool = False


class Match(BaseModel):
    """Match."""

    id: int
    league_id: int
    home_team: Team
    away_team: Team
    round: Round
    start_at: AwareDatetime
    status: Status
    score: Score
    penalties: list[Penalty]
    players: list[Player]
    country_code: str | None = None
    coverage_level: str | None = None
    home_formation: str | None = None
    away_formation: str | None = None
    home_red_cards: int | None = None
    away_red_cards: int | None = None
    substitutions: list[Substitution] = []
    shootout_kicks: list[ShootoutKick] = []

    @property
    def has_shootout(self) -> bool:
        """Whether this match was decided on penalties."""
        return bool(self.shootout_kicks) or any(
            p.period == "PenaltyShootout" for p in self.penalties
        )
