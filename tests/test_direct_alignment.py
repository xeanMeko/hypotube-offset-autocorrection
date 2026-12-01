"""Calibration-free motor feedback with slack, unknown direction and scale."""
from dataclasses import replace
import math

import pytest

from measure_shift.joystick import Direction, JoystickState
from measure_shift.direct_alignment import AxisSearch
from measure_shift.motion import MotionConfig
from test_motion import CONTEXT, feedback, moves, ready, state


@pytest.mark.parametrize("axis,offset,first", [
    ("X", 8, Direction.RIGHT), ("X", -8, Direction.LEFT),
    ("Y", 8, Direction.UP), ("Y", -8, Direction.DOWN),
])
def test_initial_probe_uses_offset_sign_and_reverses_if_error_grows(axis, offset, first):
    search = AxisSearch(axis, tolerance_px=1)
    assert search.next_direction(offset) == first
    assert search.next_direction(offset * 1.5) == Direction(-first)


class DirectAxis:
    def __init__(self, *, error=40, gain=1, nudge=4, slack=0, config=None, direct=True):
        self.controller = ready(config or MotionConfig())
        self.original_config = self.controller.config
        self.error = error
        self.gain = gain
        self.nudge = nudge
        self.slack = slack
        self.remaining_slack = slack
        self.direction = 0
        self.position = 0
        self.now = 1.0
        self.generation = 0
        self.cutoff = 0.0
        self.frame = 0
        self.steps = []
        self.pending = None
        if direct:
            self.controller.request_align_direct()
        else:
            self.controller.request_align()
        self.actions(self.controller.tick(self.now, JoystickState()))

    def actions(self, actions):
        for action in actions:
            if action.kind == "freshness":
                self.generation += 1
                self.cutoff = action.after
                self.controller.acknowledge_freshness(self.generation)
            elif action.kind == "pulse":
                assert self.pending is None
                self.pending = action
                self.steps.append(-action.direction * self.nudge)
        return actions

    def sample(self, dx=None, **kwargs):
        self.now = max(self.now + .01, self.cutoff + .01)
        self.frame += 1
        kwargs.setdefault("generation", self.generation)
        value = feedback(self.frame, self.error if dx is None else dx, self.now, **kwargs)
        return self.actions(self.controller.tick(self.now, JoystickState(), feedback=value))

    def finish(self, actual=None):
        assert self.pending is not None
        steps = self.steps[-1] if actual is None else actual
        self.position = (self.position + steps + 2**31) % 2**32 - 2**31
        direction = 1 if steps > 0 else -1
        if direction != self.direction:
            self.remaining_slack = self.slack
            self.direction = direction
        dead_travel = min(self.remaining_slack, abs(steps))
        self.remaining_slack -= dead_travel
        self.error += direction * (abs(steps) - dead_travel) * self.gain
        self.pending = None
        self.now += .02
        return self.actions(self.controller.tick(self.now, JoystickState()))

    def run(self):
        for _ in range(150):
            if self.controller._operation is None:
                return
            self.sample()
            if self.pending is not None:
                self.finish()
        pytest.fail("Direct alignment did not finish within the simulation bound")


@pytest.mark.parametrize("gain", [.25, -.25, 1, -1, 2.5, -2.5])
@pytest.mark.parametrize("error", [40, -40])
@pytest.mark.parametrize("slack", [0, 3])
def test_direct_alignment_converges_without_calibration_despite_slack(gain, error, slack):
    # Whole-nudge backlash leaves these targets reachable on the discrete axis.
    axis = DirectAxis(error=error, gain=gain, slack=slack * 4, nudge=4)
    axis.run()
    assert "X aligned" in axis.controller.message
    assert abs(axis.error) <= CONTEXT.tolerance_px
    assert axis.steps[0] == -4
    assert {abs(steps) for steps in axis.steps} == {4}
    assert axis.controller.config == axis.original_config
    assert axis.controller.config.pixels_per_right_press is None


def test_direct_alignment_stops_when_slack_exceeds_no_progress_limit():
    axis = DirectAxis(slack=7 * 4, nudge=4)
    axis.run()
    assert "4 joystick nudges without progress" in axis.controller.message
    assert axis.controller.armed


def test_no_progress_retraces_to_best_measured_position():
    axis = DirectAxis(config=replace(MotionConfig(), quad_relay=False))
    for offset in (10, 5, 9, 10, 11):
        axis.sample(offset)
        assert axis.pending is not None
        axis.finish()
    axis.sample(12)
    assert "Returning X" in axis.controller.message
    while axis.pending is not None:
        axis.finish()
        axis.sample(12)
    assert axis.steps[5:] == [-step for step in reversed(axis.steps[1:5])]
    assert "without progress" in axis.controller.message


def test_default_nudge_probes_right_and_preserves_settings():
    axis = DirectAxis(config=MotionConfig(), nudge=1, slack=3, error=-20)
    axis.run()
    assert "X aligned" in axis.controller.message
    assert axis.steps[0] == -1
    assert set(map(abs, axis.steps)) == {1}
    assert axis.controller.config == MotionConfig()


def test_wrong_initial_direction_reverses_after_camera_reports_larger_error():
    axis = DirectAxis(error=-40)
    axis.sample()
    assert axis.pending.direction == Direction.RIGHT
    axis.finish()
    axis.sample()
    assert axis.pending.direction == Direction.LEFT


def test_same_side_error_increase_reverses_after_an_improving_nudge():
    axis = DirectAxis(error=12)
    axis.sample()
    axis.finish()
    axis.sample()
    assert axis.pending.direction == Direction.RIGHT
    axis.finish(actual=2)
    axis.sample()
    assert axis.pending.direction == Direction.LEFT


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("residual", [3, 14])
def test_settled_crossing_reverses_one_press_and_can_converge(direct, sign, residual):
    # 8 px before the first press, then either a larger error or less
    # than half a calibrated nudge on the opposite side of the reference.
    config = MotionConfig(pixels_per_right_press=None if direct else sign,
                          calibration_source_id=CONTEXT.source_id, calibration_shape=CONTEXT.shape)
    axis = DirectAxis(error=8 * sign, gain=sign, config=config, nudge=10, direct=direct)
    axis.sample()
    assert axis.pending.direction == Direction.RIGHT
    axis.finish(actual=-(8 + residual))
    assert axis.error == -residual * sign
    axis.sample(generation=axis.generation - 1)
    assert axis.pending is None
    axis.sample()
    assert axis.pending.direction == Direction.LEFT and "reversing" in axis.controller.message
    axis.finish(actual=residual)
    axis.run()
    assert axis.steps == [-10, 10] and "X aligned" in axis.controller.message
    assert axis.controller.config == config


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("travels", [
    (-20, 15, -5, 2),   # Both endpoints approach zero.
    (-28, 10, 18, -8),  # Revisits +8 from -10 after first crossing from +8 to -20.
])
def test_changing_overshoot_endpoints_can_reverse_in_both_directions(direct, travels):
    config = MotionConfig(pixels_per_right_press=None if direct else 1,
                          calibration_source_id=CONTEXT.source_id, calibration_shape=CONTEXT.shape)
    axis = DirectAxis(error=8, config=config, nudge=10, direct=direct)
    for travel in travels:
        axis.sample()
        assert axis.pending.direction == (Direction.RIGHT if travel < 0 else Direction.LEFT)
        axis.finish(actual=travel)
    axis.run()
    assert "X aligned" in axis.controller.message and len(axis.steps) == len(travels)


@pytest.mark.parametrize("direct", [False, True])
def test_repeated_unreachable_endpoints_stop_at_the_closer_endpoint(direct):
    config = MotionConfig(pixels_per_right_press=None if direct else 1,
                          calibration_source_id=CONTEXT.source_id, calibration_shape=CONTEXT.shape)
    axis = DirectAxis(error=8, config=config, nudge=10, direct=direct)
    axis.run()
    assert "one joystick nudge" in axis.controller.message
    assert axis.controller.armed and axis.error == -2
    assert axis.steps == [-10, 10, -10]


def test_saved_pixel_scale_does_not_control_direct_direction_or_correction():
    config = MotionConfig(pixels_per_right_press=-100, calibration_source_id=CONTEXT.source_id,
                          calibration_shape=CONTEXT.shape)
    axis = DirectAxis(config=config, gain=1, error=40)
    axis.run()
    assert "X aligned" in axis.controller.message
    assert axis.controller.config == config


def test_partial_driver_moves_and_position_wrap_do_not_break_feedback_search():
    axis = DirectAxis(error=-40)
    axis.position = 2**31 - 2
    axis.sample()
    assert axis.steps == [-4]
    axis.finish(actual=-3)
    axis.run()
    assert "X aligned" in axis.controller.message


def test_unresponsive_image_stops_without_disarming():
    axis = DirectAxis(gain=0)
    axis.run()
    assert "without progress" in axis.controller.message
    assert axis.controller._operation is None and axis.controller.armed


def test_unresolvable_tolerance_stops_instead_of_oscillating():
    axis = DirectAxis(error=4.5, nudge=1)
    axis.controller.context = replace(CONTEXT, tolerance_px=.1)
    axis.run()
    assert "one joystick nudge" in axis.controller.message
    assert axis.controller._operation is None


def test_completion_requires_three_distinct_valid_measurements_and_no_moves():
    axis = DirectAxis(error=.5)
    axis.sample()
    assert axis.controller._confirmations == 1
    axis.actions(axis.controller.tick(axis.now + .001, state()))
    assert axis.controller._confirmations == 1
    axis.sample()
    assert axis.controller._operation == "align_direct"
    axis.sample()
    assert "X aligned" in axis.controller.message
    assert axis.steps == []


@pytest.mark.parametrize("problem", ["old_generation", "inflight", "invalid", "uncertain", "nonfinite", "stale"])
def test_bad_feedback_never_starts_a_direct_move(problem):
    axis = DirectAxis(error=5)
    kwargs = {}
    if problem == "old_generation":
        kwargs["generation"] = 0
    elif problem == "inflight":
        kwargs["started"] = 0
    elif problem in {"invalid", "uncertain"}:
        kwargs.update(usable=False, validity=problem)
    elif problem == "stale":
        axis.now = 3
        value = feedback("stale", 5, 1.3, generation=axis.generation)
        assert not moves(axis.controller.tick(3, state(), feedback=value))
        assert axis.steps == []
        return
    axis.sample(math.nan if problem == "nonfinite" else 5, **kwargs)
    assert axis.steps == []
    axis.sample()
    assert axis.steps == [-4]


@pytest.mark.parametrize("interruption", ["stop", "manual", "context", "fault", "time", "corrections"])
def test_existing_interruptions_stop_direct_alignment(interruption):
    axis = DirectAxis()
    axis.sample()
    axis.finish()
    if interruption == "stop":
        axis.controller.cancel()
    elif interruption == "manual":
        axis.controller.set_keyboard(True, False)
    elif interruption == "context":
        axis.controller.set_context(replace(CONTEXT, reference_id="new"))
    elif interruption == "fault":
        axis.controller.tick(axis.now + .01, state(axis.position, fault="Overtemperature"))
    elif interruption == "time":
        axis.now += 61
    else:
        axis.controller._corrections = axis.controller.MAX_CORRECTIONS
    axis.sample()
    assert axis.controller._operation is None
    assert len(axis.steps) == 1


@pytest.mark.parametrize("missing", ["armed", "camera", "reference", "neutral"])
def test_direct_alignment_obeys_readiness_checks(missing):
    controller = ready()
    if missing == "armed":
        controller.armed = False
    elif missing == "camera":
        controller.set_context(replace(CONTEXT, paused=True))
    elif missing == "reference":
        controller.set_context(replace(CONTEXT, reference_id=None))
    else:
        controller.set_keyboard(True, False)
    controller.request_align_direct()
    assert not any(action.kind == "freshness" for action in controller.tick(1))
    assert controller._operation is None


@pytest.mark.parametrize("dx,dy,first", [(4, -8, Direction.UP), (-8, 4, Direction.RIGHT),
                                         (-8, 8, Direction.RIGHT)])
def test_quad_stays_on_largest_axis_until_in_tolerance(dx, dy, first):
    axis = DirectAxis(config=MotionConfig.quad_defaults())
    assert moves(axis.sample(dx, dy=dy))[0].direction == first
    axis.finish()
    # Even when the other error becomes larger, keep correcting the active axis.
    dx, dy = (12, -3) if first == Direction.UP else (-3, 12)
    assert moves(axis.sample(dx, dy=dy))[0].direction == first
    axis.finish()
    second = Direction.RIGHT if first == Direction.UP else Direction.UP
    dx, dy = (12, .5) if first == Direction.UP else (-.5, 12)
    assert moves(axis.sample(dx, dy=dy))[0].direction == second
    axis.finish()
    # The second axis settled, but cross-axis motion displaced the first.
    dx, dy = (.5, -3) if first == Direction.UP else (-3, .5)
    assert not moves(axis.sample(dx, dy=dy))
    assert axis.controller._operation is None
    drifted = "Y" if first == Direction.UP else "X"
    assert axis.controller.message == f"{drifted} finished outside tolerance"


@pytest.mark.parametrize("limited_axis", ["X", "Y"])
@pytest.mark.parametrize("other_already_aligned", [False, True])
def test_quad_nudge_limit_corrects_other_axis_only_if_needed(limited_axis, other_already_aligned):
    axis = DirectAxis(config=MotionConfig.quad_defaults())
    forward, other = ((Direction.RIGHT, Direction.UP) if limited_axis == "X"
                      else (Direction.UP, Direction.RIGHT))

    def sample(limited_offset, other_offset):
        dx, dy = ((limited_offset, other_offset) if limited_axis == "X"
                  else (other_offset, limited_offset))
        return moves(axis.sample(dx, dy=dy))

    if other_already_aligned:
        assert sample(3, 5)[0].direction == other
        axis.finish()
    other_offset = .2 if other_already_aligned else 2
    for offset, direction in [(3, forward), (7, -forward), (3, -forward),
                              (-2, forward), (3, -forward)]:
        assert sample(offset, other_offset)[0].direction == direction
        axis.finish()
    # Even if the completed axis has drifted by the time the second one
    # hits its nudge limit, the controller must finish here.
    handoff = sample(-2, 2)
    if other_already_aligned:
        assert not handoff
        assert axis.controller._operation is None
    else:
        assert handoff[0].direction == other
        axis.finish()
    for _ in range(3):
        assert not sample(-2, .2)
    assert axis.controller._operation is None
    assert f"Requested {limited_axis} tolerance" in axis.controller.message


@pytest.mark.parametrize("failed_axis", ["X", "Y"])
def test_quad_no_progress_stops_only_failed_axis(failed_axis):
    axis = DirectAxis(config=MotionConfig.quad_defaults())
    dx, dy = (20, 8) if failed_axis == "X" else (8, 20)
    first = Direction.RIGHT if failed_axis == "X" else Direction.UP
    other = Direction.UP if failed_axis == "X" else Direction.RIGHT
    for _ in range(4):
        assert moves(axis.sample(dx, dy=dy))[0].direction == first
        axis.finish()
    assert moves(axis.sample(dx, dy=dy))[0].direction == other
    axis.finish()
    dx, dy = (20, .5) if failed_axis == "X" else (.5, 20)
    for _ in range(3):
        assert not moves(axis.sample(dx, dy=dy))
    assert axis.controller._operation is None
    assert f"Direct {failed_axis} alignment stopped after 4" in axis.controller.message
    assert axis.controller.message != "XY aligned"


def test_quad_finishes_after_both_axes_fail_to_progress():
    axis = DirectAxis(config=MotionConfig.quad_defaults())
    for direction in [Direction.RIGHT] * 4 + [Direction.UP] * 4:
        assert moves(axis.sample(20, dy=8))[0].direction == direction
        axis.finish()
    assert not moves(axis.sample(20, dy=8))
    assert axis.controller._operation is None
    for label in ("X", "Y"):
        assert f"Direct {label} alignment stopped" in axis.controller.message


@pytest.mark.parametrize("first,second", [(Direction.RIGHT, Direction.UP), (Direction.UP, Direction.RIGHT)])
def test_quad_landmark_recovery_respects_completed_axis(first, second):
    config = replace(MotionConfig.quad_defaults(), recovery_enabled=True,
                     recovery_rotation_steps=2, recovery_x_steps=1, recovery_x_direction="right")
    axis = DirectAxis(config=config)
    dx, dy = (8, 4) if first == Direction.RIGHT else (4, 8)
    assert moves(axis.sample(dx, dy=dy))[0].direction == first
    axis.finish()
    dx, dy = (0, 4) if first == Direction.RIGHT else (4, 0)
    assert moves(axis.sample(dx, dy=dy))[0].direction == second
    axis.finish()
    axis.sample(0, usable=False, validity="invalid")
    axis.now += axis.controller.FEEDBACK_RETRY_S
    axis.sample(0, usable=False, validity="invalid")
    assert axis.controller._recovering
    assert moves(axis.sample(0, usable=False, validity="invalid"))[0].direction == second
    axis.finish()
    # Recovery displaced the completed axis. The other axis still owns this turn.
    dx, dy = (15, 2) if first == Direction.RIGHT else (2, 15)
    assert moves(axis.sample(dx, dy=dy))[0].direction == second
