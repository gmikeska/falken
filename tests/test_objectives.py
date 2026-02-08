"""Tests for objectives.py — objective tracking and completion detection."""

import pytest

from objectives import (
    Objective,
    ObjectiveTracker,
    NO_SHIP_OBJECTIVES,
    HAS_SHIP_OBJECTIVES,
)


# ── Objective dataclass ──────────────────────────────────────────────


class TestObjective:
    def test_create_objective(self):
        obj = Objective(
            id="test",
            goal="Test goal",
            hints="Some hints",
            completion_cues=["done", "finished"],
        )
        assert obj.id == "test"
        assert obj.goal == "Test goal"
        assert obj.hints == "Some hints"
        assert obj.completion_cues == ["done", "finished"]

    def test_predefined_no_ship_objectives(self):
        assert len(NO_SHIP_OBJECTIVES) == 3
        assert NO_SHIP_OBJECTIVES[0].id == "insurance"
        assert NO_SHIP_OBJECTIVES[1].id == "ship_permit"
        assert NO_SHIP_OBJECTIVES[2].id == "buy_ship"

    def test_predefined_has_ship_objectives(self):
        assert len(HAS_SHIP_OBJECTIVES) == 5
        ids = [o.id for o in HAS_SHIP_OBJECTIVES]
        assert ids == ["fuel_up", "board_ship", "accept_job", "collect_cargo", "deliver_cargo"]

    def test_all_objectives_have_completion_cues(self):
        for obj in NO_SHIP_OBJECTIVES + HAS_SHIP_OBJECTIVES:
            assert len(obj.completion_cues) > 0, f"{obj.id} has no completion cues"

    def test_all_objectives_have_hints(self):
        for obj in NO_SHIP_OBJECTIVES + HAS_SHIP_OBJECTIVES:
            assert obj.hints, f"{obj.id} has empty hints"


# ── ObjectiveTracker — linear (no loop) ──────────────────────────────


class TestObjectiveTrackerLinear:
    @pytest.fixture
    def objectives(self):
        return [
            Objective(
                id="step1", goal="Step one", hints="Do step one",
                completion_cues=["step one done"],
            ),
            Objective(
                id="step2", goal="Step two", hints="Do step two",
                completion_cues=["step two done", "step two complete"],
            ),
            Objective(
                id="step3", goal="Step three", hints="Do step three",
                completion_cues=["step three done"],
            ),
        ]

    @pytest.fixture
    def tracker(self, objectives):
        return ObjectiveTracker(objectives, loop=False)

    def test_initial_state(self, tracker, objectives):
        assert tracker.current_index == 0
        assert tracker.current == objectives[0]
        assert tracker.completed == []
        assert not tracker.all_done

    def test_check_no_match(self, tracker):
        assert tracker.check("nothing relevant here") is False
        assert tracker.current_index == 0

    def test_check_match_advances(self, tracker, objectives):
        assert tracker.check("Congratulations! Step one done.") is True
        assert tracker.current_index == 1
        assert tracker.current == objectives[1]
        assert "step1" in tracker.completed

    def test_check_case_insensitive(self, tracker):
        assert tracker.check("STEP ONE DONE") is True
        assert tracker.current_index == 1

    def test_full_linear_progression(self, tracker):
        assert tracker.check("step one done") is True
        assert tracker.check("step two complete") is True
        assert tracker.check("step three done") is True
        assert tracker.all_done
        assert tracker.current is None
        assert tracker.completed == ["step1", "step2", "step3"]

    def test_check_after_all_done(self, tracker):
        tracker.check("step one done")
        tracker.check("step two done")
        tracker.check("step three done")
        # Further checks should be no-ops
        assert tracker.check("step one done") is False

    def test_all_done_false_when_in_progress(self, tracker):
        tracker.check("step one done")
        assert not tracker.all_done

    def test_wrong_cue_for_current_objective(self, tracker):
        # Step 2 cue doesn't trigger while on step 1
        assert tracker.check("step two done") is False
        assert tracker.current_index == 0

    def test_start_index_skips_initial_objectives(self, objectives):
        tracker = ObjectiveTracker(objectives, loop=False, start_index=2)
        assert tracker.current_index == 2
        assert tracker.current == objectives[2]
        assert tracker.completed == ["step1", "step2"]
        assert not tracker.all_done


# ── ObjectiveTracker — cyclical (loop=True) ──────────────────────────


class TestObjectiveTrackerCyclical:
    @pytest.fixture
    def objectives(self):
        return [
            Objective(id="a", goal="A", hints="do A", completion_cues=["a done"]),
            Objective(id="b", goal="B", hints="do B", completion_cues=["b done"]),
            Objective(id="c", goal="C", hints="do C", completion_cues=["c done"]),
        ]

    @pytest.fixture
    def tracker(self, objectives):
        return ObjectiveTracker(objectives, loop=True)

    def test_loops_back_to_start(self, tracker, objectives):
        tracker.check("a done")
        tracker.check("b done")
        tracker.check("c done")
        # Should loop back to first objective
        assert tracker.current_index == 0
        assert tracker.current == objectives[0]
        assert not tracker.all_done
        # completed list should be cleared on loop
        assert tracker.completed == []

    def test_never_reports_all_done(self, tracker):
        for _ in range(3):
            tracker.check("a done")
            tracker.check("b done")
            tracker.check("c done")
        assert not tracker.all_done

    def test_second_cycle_works(self, tracker, objectives):
        # First cycle
        tracker.check("a done")
        tracker.check("b done")
        tracker.check("c done")
        # Second cycle
        assert tracker.check("a done") is True
        assert tracker.current == objectives[1]


# ── ObjectiveTracker.status_text ─────────────────────────────────────


class TestObjectiveStatusText:
    def test_status_text_initial(self):
        objectives = [
            Objective(id="x", goal="Do X", hints="Try X", completion_cues=["x"]),
            Objective(id="y", goal="Do Y", hints="Try Y", completion_cues=["y"]),
        ]
        tracker = ObjectiveTracker(objectives)
        text = tracker.status_text()
        assert "GOAL: Do X" in text
        assert "HOW: Try X" in text
        assert "Step 1 of 2" in text
        assert "COMPLETED: none yet" in text

    def test_status_text_after_progress(self):
        objectives = [
            Objective(id="x", goal="Do X", hints="Try X", completion_cues=["x done"]),
            Objective(id="y", goal="Do Y", hints="Try Y", completion_cues=["y done"]),
        ]
        tracker = ObjectiveTracker(objectives)
        tracker.check("x done")
        text = tracker.status_text()
        assert "GOAL: Do Y" in text
        assert "Step 2 of 2" in text
        assert "COMPLETED: x" in text

    def test_status_text_all_done(self):
        objectives = [
            Objective(id="x", goal="Do X", hints="Try X", completion_cues=["x done"]),
        ]
        tracker = ObjectiveTracker(objectives, loop=False)
        tracker.check("x done")
        text = tracker.status_text()
        assert "All objectives" in text

    def test_status_text_focus_message(self):
        objectives = [
            Objective(id="x", goal="Do X", hints="Try X", completion_cues=["x"]),
        ]
        tracker = ObjectiveTracker(objectives)
        text = tracker.status_text()
        assert "Stay focused" in text


# ── Real objective completion cues ───────────────────────────────────


class TestRealObjectiveCues:
    """Test that actual game text triggers the predefined objectives."""

    def test_insurance_cue(self):
        tracker = ObjectiveTracker(NO_SHIP_OBJECTIVES)
        assert tracker.check("You buy some insurance. Good choice!") is True
        assert tracker.current.id == "ship_permit"

    def test_already_insured_cue(self):
        tracker = ObjectiveTracker(NO_SHIP_OBJECTIVES)
        assert tracker.check("You are already insured.") is True

    def test_ship_permit_cue(self):
        tracker = ObjectiveTracker(NO_SHIP_OBJECTIVES)
        tracker.check("you buy some insurance")
        assert tracker.check("The clerk hands you a permit.") is True
        assert tracker.current.id == "buy_ship"

    def test_buy_ship_cue(self):
        tracker = ObjectiveTracker(NO_SHIP_OBJECTIVES)
        tracker.check("you buy some insurance")
        tracker.check("hands you a permit")
        assert tracker.check("You bought a ship! Congratulations!") is True
        assert tracker.all_done

    def test_fuel_up_cue(self):
        tracker = ObjectiveTracker(HAS_SHIP_OBJECTIVES, loop=True)
        assert tracker.check("Your fuel tank is now full.") is True

    def test_board_ship_cue(self):
        tracker = ObjectiveTracker(HAS_SHIP_OBJECTIVES, loop=True)
        tracker.check("fuel tank is now full")
        assert tracker.check("The shuttle lifts off and heads for orbit.") is True

    def test_accept_job_cue(self):
        tracker = ObjectiveTracker(HAS_SHIP_OBJECTIVES, loop=True)
        tracker.check("fuel tank is now full")
        tracker.check("shuttle lifts off")
        assert tracker.check("You accept the job.") is True

    def test_collect_cargo_cue(self):
        tracker = ObjectiveTracker(HAS_SHIP_OBJECTIVES, loop=True)
        tracker.check("fuel tank is now full")
        tracker.check("shuttle lifts off")
        tracker.check("you accept")
        assert tracker.check("You collect the cargo.") is True

    def test_deliver_cargo_cue(self):
        tracker = ObjectiveTracker(HAS_SHIP_OBJECTIVES, loop=True)
        tracker.check("fuel tank is now full")
        tracker.check("shuttle lifts off")
        tracker.check("you accept")
        tracker.check("you collect")
        assert tracker.check("Well done, payment of 500ig credited.") is True
        # Should loop back
        assert tracker.current.id == "fuel_up"
