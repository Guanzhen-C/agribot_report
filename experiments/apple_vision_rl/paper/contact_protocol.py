"""Fixed closure interventions and evidence labels for the local orchard study."""

import math


# Coordinates are TCP jaw direction and approach direction, in millimeters.
OFFSETS_MM = ((0, 0), (-3, 0), (3, 0), (-7, 0), (7, 0), (0, -12), (0, 0))
CLOSE_M = .0013
OPEN_M = .0089
COMMAND_LEAD_SEC = .15
RAMP_SEC = .80
CAMERA_SEC = (.25, .46, .68, .90, 1.12, 1.35)
END_SEC = 1.49
DWELL_BOUNDARIES = (1.00, 1.10, 1.20, 1.30, 1.40)
MIN_MESSAGES = 2


def relative(stamp_ns, origin_ns):
    return (int(stamp_ns)-int(origin_ns))/1e9


def contact_label(streams, command_ns, model):
    """A positive requires temporally persistent matched contact, not a pose or action ID."""
    if len(streams) != 2 or any(not all(a[0] < b[0] for a, b in zip(rows, rows[1:])) for rows in streams):
        return dict(label="unknown", reason="missing or nonmonotonic finger sensor timestamps")
    expected = model+"::fruit::grasp_stem"
    reports, unexpected = [], set()
    for left, right in zip(DWELL_BOUNDARIES, DWELL_BOUNDARIES[1:]):
        current = [[(relative(t, command_ns), pairs) for t, pairs in rows
                    if left <= relative(t, command_ns) < right] for rows in streams]
        matches = [[t for t, pairs in rows if any(expected in pair for pair in pairs)] for rows in current]
        for rows in current:
            for _, pairs in rows:
                unexpected.update(tuple(pair) for pair in pairs if expected not in pair)
        reports.append(dict(messages=[len(rows) for rows in current], stems=list(map(len, matches)),
                            bilateral=any(abs(a-b) <= .045 for a in matches[0] for b in matches[1])))
    if any(min(row["messages"]) < MIN_MESSAGES for row in reports):
        label = "unknown"
    elif unexpected:
        label = "other_contact"
    elif reports[-1]["bilateral"] and sum(row["bilateral"] for row in reports) >= 3:
        label = "bilateral"
    elif any(any(row["stems"]) for row in reports):
        label = "partial"
    else:
        label = "empty"
    return dict(label=label, bins=reports, unmatched_pairs=sorted(unexpected))


def before_or_at(rows, stamp_ns):
    """Do not use feedback arriving after the indexed sensor time."""
    entry = next((r for r in reversed(rows) if int(r[0]) <= int(stamp_ns)), None)
    if entry is None or not math.isfinite(relative(entry[0], stamp_ns)) or relative(stamp_ns, entry[0]) > .11:
        raise ValueError("Missing timely, causal joint feedback")
    return entry
