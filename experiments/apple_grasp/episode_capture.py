"""Record a parked vision demonstration using the existing passive 10 Hz recorder."""

from contextlib import contextmanager
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from experiments.apple_vision_rl.capture_continuous_chunk import Recorder, stamp_ns, vectors
from experiments.apple_vision_rl.paper.orchard_physical_pick import observe_dense
from experiments.apple_vision_rl.parked_scene import MountedArm


@contextmanager
def record_episode(output, site, *, overview):
    topic = f"/apple_rl/orbot_overview_{0 if overview == 'left' else 1}/image_raw"

    class ParkedRecorder(Recorder):
        def __init__(self, source, archive):
            super().__init__(source, archive, overview_topic=topic)
            self.arm = MountedArm(ET.parse(source / "scene/vehicle.urdf").getroot())
            self.hold = False
            self.verified_hold = False

        def transit(self, message):
            # The recorder starts after the base is locked. The harvester
            # acknowledges the final hold explicitly before this context closes.
            pass

        def log_jaws(self, kind, message, values):
            joints = vectors(message.name if kind == "measured" else message.joint_names, values)
            stamp = stamp_ns(message)
            if joints is not None and stamp > 0:
                grip_motion.write(json.dumps(dict(kind=kind, t_ns=stamp, jaws_m=list(map(float, joints[-2:]))),
                                             allow_nan=False) + "\n")

        def feedback(self, message):
            super().feedback(message)
            self.log_jaws("measured", message, message.position)

        def command(self, message):
            super().command(message)
            if len(message.points) == 1:
                self.log_jaws("command", message, message.points[0].positions)

        def finish(self, observed_hold):
            super().finish(self.verified_hold)

        def episode(self):
            return None if (self.out / site).exists() else Path(site)

    with (output / "grip_motion.jsonl").open("x") as grip_motion:
        with observe_dense(output, ParkedRecorder) as observer:
            yield observer
