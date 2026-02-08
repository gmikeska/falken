"""Objective tracking for the Falken Fed2 bot.

Defines ordered objectives for each game phase and a tracker that
detects completion from game text, advances to the next objective,
and generates a status block to inject into the LLM context.
"""

import logging
from dataclasses import dataclass, field

log = logging.getLogger("falken.objectives")


@dataclass
class Objective:
    """A single objective the bot is trying to accomplish."""

    id: str
    goal: str
    hints: str
    completion_cues: list[str]


# ── No-ship phase objectives (linear) ────────────────────────────────

NO_SHIP_OBJECTIVES = [
    Objective(
        id="insurance",
        goal="Buy life insurance at the Hospital",
        hints=(
            "The Hospital is south of the Spaceport Concourse on Earth. "
            "Navigate there and type: BUY INSURANCE"
        ),
        completion_cues=[
            "you buy some insurance",
            "bought some insurance",
            "already insured",
            "you are insured",
            "insurance has been",
        ],
    ),
    Objective(
        id="ship_permit",
        goal="Get a Shipowner's Permit from GA HQ",
        hints=(
            "Find the GA HQ building in Earth's Commercial District. "
            "Go inside, take the elevator (PRESS BUTTON), find the "
            "Licensing Office, then type: BRIBE CLERK"
        ),
        completion_cues=[
            "hands you a permit",
            "shipowner's permit",
            "ship permit",
            "already have a permit",
            "gives you a permit",
        ],
    ),
    Objective(
        id="buy_ship",
        goal="Buy a spaceship at Jarrow Shipbuilders",
        hints=(
            "Find Jarrow Shipbuilders in Earth's Commercial District "
            "(near GA HQ). Type: BUY SHIP — accept the offer when asked."
        ),
        completion_cues=[
            "you bought a ship",
            "you are now the proud owner",
            "your new ship",
            "loan of",
        ],
    ),
]


# ── Has-ship phase objectives (cyclical) ─────────────────────────────

HAS_SHIP_OBJECTIVES = [
    Objective(
        id="fuel_up",
        goal="Buy fuel for your ship",
        hints="Find a fuel vendor on the planet surface. Type: BUY FUEL",
        completion_cues=[
            "fuel tank is now full",
            "topped up",
            "tank filled",
            "fuel added",
            "already full",
        ],
    ),
    Objective(
        id="board_ship",
        goal="Board your shuttle to reach your ship",
        hints="Go to the Landing Pad and type: BOARD",
        completion_cues=[
            "shuttle lifts off",
            "you board the shuttle",
            "ship's bridge",
        ],
    ),
    Objective(
        id="accept_job",
        goal="Check the job board and accept a cargo hauling job",
        hints="Type: WORK to see available jobs. Then type: AC <number> to accept one.",
        completion_cues=[
            "you accept",
            "accepted the job",
            "job accepted",
        ],
    ),
    Objective(
        id="collect_cargo",
        goal="Fly to the pickup planet and collect the cargo",
        hints=(
            "Fly to the pickup planet listed in your job. Land, find the "
            "Armstrong Cuthbert office, and type: COLLECT"
        ),
        completion_cues=[
            "you collect",
            "cargo loaded",
            "picks up the cargo",
        ],
    ),
    Objective(
        id="deliver_cargo",
        goal="Fly to the destination and deliver the cargo",
        hints=(
            "Fly to the delivery planet listed in your job. Land, find the "
            "Armstrong Cuthbert office, and type: DELIVER"
        ),
        completion_cues=[
            "you deliver",
            "cargo delivered",
            "well done",
            "payment of",
        ],
    ),
]


# ── Tracker ──────────────────────────────────────────────────────────

class ObjectiveTracker:
    """Tracks ordered objectives and detects completion from game text."""

    def __init__(
        self,
        objectives: list[Objective],
        loop: bool = False,
        start_index: int = 0,
    ):
        self.objectives = objectives
        self.loop = loop
        self.current_index = min(start_index, len(objectives))
        self.completed = [obj.id for obj in objectives[: self.current_index]]

    @property
    def current(self) -> Objective | None:
        """The objective the bot should be working on right now."""
        if self.current_index < len(self.objectives):
            return self.objectives[self.current_index]
        return None

    @property
    def all_done(self) -> bool:
        return self.current_index >= len(self.objectives) and not self.loop

    def check(self, text: str) -> bool:
        """Scan game text for completion of current objective.

        Returns True if the objective was just completed (tracker advanced).
        """
        obj = self.current
        if obj is None:
            return False
        lower = text.lower()
        if any(cue in lower for cue in obj.completion_cues):
            log.info("Objective completed: %s (%s)", obj.id, obj.goal)
            self.completed.append(obj.id)
            self.current_index += 1
            if self.loop and self.current_index >= len(self.objectives):
                self.current_index = 0
                self.completed.clear()
            return True
        return False

    def status_text(self) -> str:
        """Return a status block for injection into the LLM system prompt."""
        obj = self.current
        if obj is None:
            return "All objectives for this phase are complete!"

        progress = f"Step {self.current_index + 1} of {len(self.objectives)}"
        completed_str = ", ".join(self.completed) if self.completed else "none yet"
        return (
            f"GOAL: {obj.goal}\n"
            f"HOW: {obj.hints}\n"
            f"PROGRESS: {progress}\n"
            f"COMPLETED: {completed_str}\n"
            f"Stay focused on this objective. Do not wander or explore."
        )
