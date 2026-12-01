"""Choose fixed joystick presses from settled, signed camera measurements."""
from __future__ import annotations

from .joystick import Direction


class NoProgressError(ValueError):
    """An axis has exhausted its no-progress attempts."""


class NudgeResolutionError(ValueError):
    """Adjacent nudge positions both fall outside the axis tolerance."""


class AxisSearch:
    """Probe in one direction, then use the outcome of each nudge to choose the next one."""

    def __init__(self, axis: str, tolerance_px: float):
        self.axis = axis
        self._previous_offset: float | None = None
        self._last_crossing: tuple[float, float] | None = None
        self._direction: Direction | None = None
        self._change_threshold = max(.05, tolerance_px * .1)
        self._best_error = float("inf")
        self._no_progress = 0
        self._probing = True
        self.crossed_target = False
        self._moves: list[Direction] = []
        self._best_move_count = 0
        self._best_measured_error = float("inf")

    def return_moves(self) -> list[Direction]:
        """Retrace nudges made since the closest measured position."""
        return [Direction(-direction) for direction in reversed(self._moves[self._best_move_count:])]

    def next_direction(self, offset: float) -> Direction:
        """Select one press for an out-of-tolerance measurement."""
        error = abs(offset)
        # Prefer the most recent equally good measurement, avoiding unnecessary
        # movement when repeated nudges produce no visible response.
        if error <= self._best_measured_error:
            self._best_measured_error = error
            self._best_move_count = len(self._moves)
        previous = self._previous_offset
        if previous is None:
            # The camera-to-motor polarity is unknown until a nudge is measured.
            positive_direction = Direction.RIGHT if self.axis == "X" else Direction.DOWN
            self._direction = positive_direction if offset > 0 else Direction(-positive_direction)
        self.crossed_target = previous is not None and (offset > 0) != (previous > 0)
        if self._probing and previous is not None and offset != previous:
            self._probing = False
            # Count progress from the first measured response, after any
            # initial slack, so reversing the probe has time to take up slack.
            self._best_error = float("inf")
        if self.crossed_target:
            if self._last_crossing is not None:
                start, end = self._last_crossing
                same_endpoints = (abs(offset - start) <= self._change_threshold and
                                  abs(previous - end) <= self._change_threshold)
                if same_endpoints and error <= abs(previous):
                    raise NudgeResolutionError(f"Requested {self.axis} tolerance is smaller than one joystick nudge can resolve")
            self._last_crossing = previous, offset
            self._direction = Direction(-self._direction)
        elif previous is not None and error > abs(previous):
            self._direction = Direction(-self._direction)

        if error < self._best_error:
            self._best_error = error
            self._no_progress = 0
        else:
            self._no_progress += 1
            if self._no_progress >= 4:
                raise NoProgressError(f"Direct {self.axis} alignment stopped after 4 joystick nudges without progress")
        self._previous_offset = offset
        self._moves.append(self._direction)
        return self._direction
