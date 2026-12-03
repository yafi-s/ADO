"""Standing-obstacle outcomes for the trainer's fixed-start replay evaluation."""
import numpy as np


_STANDING = {"cones", "double-parked", "stalled", "breakdown", "door"}
_OUTCOMES = ("passed_cleanly", "passed_with_contact", "contact_before_pass",
             "stopped_behind", "approaching", "cut")


def obstacle_starts(bank, pairs, episode_ticks):
    """Find the first qualifying hazard per release. None denotes no recorded hazards."""
    rows = {}
    listed = False
    for slot, (sid, tick) in enumerate(pairs):
        scenario = bank.scenarios[sid]
        listed |= bool(scenario.hazards)
        for hazard in scenario.hazards or ():
            if hazard.get("kind") not in _STANDING or not hazard.get("placed"):
                continue
            tow = hazard.get("tow_tick")
            if tow is not None and tow >= 0:
                if tow <= int(tick) + episode_ticks:
                    continue
            elif hazard.get("towed"):  # A removal without a timestamp cannot establish eligibility.
                continue
            station = float(hazard["station_m"])
            gap = station - float(scenario.station[tick])
            if 5. <= gap <= 60.:
                rows[slot] = dict(scenario=scenario.path.name, scenario_index=int(sid), tick=int(tick),
                                  kind=hazard["kind"], station_m=station, gap_m=gap, pass_tick=None)
                break
    return rows if listed else None


class ObstacleBatch:
    def __init__(self, rows, width):
        self.rows = rows
        self.progress = np.zeros(width, np.float64)
        self.clearance = np.full(width, np.inf)
        self.pass_tick = np.full(width, -1, np.intp)
        for slot, row in rows.items():
            self.clearance[slot] = row["gap_m"] + 6.

    def record(self, result, valid, end):
        """Record the first clearance and the original episode's pre-reset endpoint."""
        outside = result.terms["out_of_recording"]
        covered = valid & ~outside
        self.progress += np.where(covered, result.terms["progress_m"], 0.)
        crossed = covered & (self.pass_tick < 0) & (self.progress >= self.clearance)
        self.pass_tick[crossed] = result.ticks[crossed]
        for slot in np.flatnonzero(valid & end & np.isfinite(self.clearance)):
            row = self.rows[slot]
            speed = float(np.hypot(*result.ego[slot, 3:5]))
            passed = self.pass_tick[slot] >= 0
            if passed:
                row["pass_tick"] = int(self.pass_tick[slot])
            if outside[slot]:
                reason = "out_of_recording"
            elif result.terms["contacts"][slot]:
                reason = "contact"
            elif result.terms["red_lights"][slot]:
                reason = "red_light"
            else:
                reason = "horizon"
            if reason == "contact":
                outcome = "passed_with_contact" if passed else "contact_before_pass"
            elif passed:
                outcome = "passed_cleanly"
            elif reason != "horizon":
                outcome = "cut"
            else:
                outcome = "stopped_behind" if speed < .3 else "approaching"
            row.update(end_tick=int(result.ticks[slot]), end_mps=speed, end_reason=reason, outcome=outcome)


def obstacle_summary(rows):
    """Count mutually exclusive outcomes, retaining original fixed-start order."""
    counts = dict.fromkeys(_OUTCOMES, 0)
    for row in rows:
        counts[row["outcome"]] += 1
    return dict(eligible_starts=len(rows), **counts, starts=rows)
