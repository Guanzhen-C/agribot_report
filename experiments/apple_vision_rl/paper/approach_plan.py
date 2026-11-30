"""Fixed progress interventions for native, stopped orchard trials."""

import random


SCHEMA = "measured-approach-closure-v1"
NATIVE_MM = 75
PROBES = (("start", 0, 0), ("one_third", 25, 0), ("two_thirds", 50, 0),
          ("near", 65, 0), ("jaw_left", 75, -7), ("jaw_right", 75, 7))
MAX_ERROR_M = .005
MAX_SOCKET_DRIFT_M = .003


def schedule(seed, tree, station):
    middle = list(PROBES)
    random.Random(f"{seed}:{tree}:{station}").shuffle(middle)
    roster = [("nominal_first", NATIVE_MM, 0), *middle, ("nominal_last", NATIVE_MM, 0)]
    return [dict(index=i, name=name, along_mm=along, jaw_mm=jaw) for i,(name,along,jaw) in enumerate(roster)]
