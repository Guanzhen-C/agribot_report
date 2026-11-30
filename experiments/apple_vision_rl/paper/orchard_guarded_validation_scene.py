"""Register the private MoveIt group required for testing woody fixture clearance."""

import argparse
from contextlib import contextmanager
from pathlib import Path
import xml.etree.ElementTree as ET

from . import orchard_guarded_mobile as study
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


REVISION = "hand_and_arm_fixture_group_v1"


def freeze(previous,checkpoint,cohort,out):
    write = study.save

    def register(path,value):
        if path==out/"protocol.json":
            data = value["inputs"]|fingerprints([Path(__file__),Path(__file__).with_name("contact_trial.py")])
            value = value|dict(inputs=data,validation_scene=REVISION)
        return write(path,value)

    study.save = register
    try:
        study.freeze(previous,checkpoint,cohort,out)
    finally:
        study.save = write


@contextmanager
def private_validation():
    from . import mobile_trial
    from .contact_trial import add_validation_group

    previous = study.install

    @contextmanager
    def setup(model,job):
        with previous(model,job):
            prepare = mobile_trial.prepare

            def with_validation(source,scene,*args,**kwargs):
                manifest = prepare(source,scene,*args,**kwargs)
                add_validation_group(scene/"rdk/arm_moveit.yaml")
                return manifest

            mobile_trial.prepare = with_validation
            try:
                yield
            finally:
                mobile_trial.prepare = prepare

    study.install = setup
    try:
        yield
    finally:
        study.install = previous


def audit(root,out):
    import yaml
    from .chain_oracle import FINGERS
    from .contact_trial import VALIDATION_GROUP
    from .orchard_oblique_mobile import out_path

    protocol = read(root/"protocol.json")
    require_hashes(protocol["inputs"])
    checked = {}
    for j in protocol["jobs"]:
        file = out_path(j)/"scene/rdk/arm_moveit.yaml"
        if not file.is_file():
            continue
        if file.is_symlink():
            raise ValueError("Only the local generated scene may contain this validation")
        srdf = yaml.safe_load(file.read_text())["/**"]["ros__parameters"]["robot_description_semantic"]
        found, = ET.fromstring(srdf).findall(f"group[@name='{VALIDATION_GROUP}']")
        if found.find("group[@name='arm']") is None or [a.attrib["name"] for a in found.findall("joint")]!=list(FINGERS):
            raise ValueError("The experimental check must cover both fingers and the entire arm")
        checked |= fingerprints([file])
    study.audit(root,out)
    save(out/"validation_scene.json",dict(revision=REVISION,inputs=checked|fingerprints([root/"protocol.json",out/"verified.json"])))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","batch","run","audit"))
    for k in ("root","previous","checkpoint","cohort","output"):
        p.add_argument("--"+k,required=k=="root",type=lambda x:Path(x).resolve())
    p.add_argument("--job")
    a = p.parse_args()
    if a.command=="freeze":
        freeze(a.previous,a.checkpoint,a.cohort,a.root)
    else:
        if read(a.root/"protocol.json")["validation_scene"]!=REVISION:
            raise ValueError("This private branch must have the full-arm validation group")
        if a.command=="batch":
            study.__spec__ = __spec__
            study.batch(a.root)
        elif a.command=="run":
            with private_validation():
                study.run(a.root,a.job)
        else:
            audit(a.root,a.output)
