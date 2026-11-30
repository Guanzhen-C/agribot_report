"""Test a held-out fruit on the original complete 1-2-3 software orchard route."""

import argparse
from copy import deepcopy
from pathlib import Path
import sys
from unittest.mock import patch

from . import native_orchard_transfer as native, native_orchard_views as views
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "original-orchard-held-out-fruit-transfer-v1"
FILES = ("world.sdf", "vehicle.sdf", "vehicle.urdf", "rdk/map.yaml", "rdk/map.pgm", "rdk/nav2.yaml",
         "rdk/arm_moveit.yaml", "rdk/arm_environment.json")


def with_pickup(original, case):
    """Adjust only the location of the existing stop and its two eligible fruit IDs."""
    mission = deepcopy(original)
    mission["park"] = case["park"]
    mission["outbound_via"][-1] = case["park"]
    mission["pickup_stops"][0].update(park=case["park"], target_models=[case["target"],case["context"]])
    return mission


def confirm_selection(case, choices, action):
    expected = {case["target"],case["context"]}
    if (len(choices) != 2 or {p["model"] for p in choices} != expected or
            min(p["red_pixels"] for p in choices) < views.MIN_SUPPORT or
            choices[1]["u"]-choices[0]["u"] < views.MIN_GAP_PX):
        raise RuntimeError("The live mounted camera does not resolve the registered pair")
    if action != "SELECT_"+case["side"].upper() or choices[int(case["side"] == "right")]["model"] != case["target"]:
        raise RuntimeError("The VLA request does not identify the registered held-out fruit")


def stage(survey, out, index):
    survey_receipt = survey / "verified_view_survey.json"
    spec, screening = read(survey/"protocol.json"), read(survey_receipt)
    if spec["schema"] != views.SCHEMA or screening["schema"] != views.SCHEMA:
        raise ValueError("Use a witnessed original-orchard view survey")
    require_hashes(screening["inputs"])
    source, adapter = (Path(spec[k]) for k in ("source","adapter"))
    mission, world = native.source_manifest(source)
    original = sorted(views.fruit_poses(world))
    seen = {d["fruit"] for d in spec["identity_training"]}
    expected = views.rank(screening["rows"],sorted(set(original)-seen),sorted(seen),mission["park"])
    if screening["ranked"] != expected or not 0 <= index < len(expected):
        raise ValueError("Choose a qualified stop from the frozen visual-only ranking")

    frozen = out / "input"
    (frozen/"rdk").mkdir(parents=True,exist_ok=False)
    for name in FILES:
        (frozen/name).symlink_to(source/name)
    variant = frozen / "rdk/mission.json"
    case = expected[index]
    save(variant,with_pickup(mission,case))
    save(out/"protocol.json",dict(schema=SCHEMA, case=case, index=index, source=str(source), input=str(frozen),
         adapter=str(adapter), seen=sorted(seen), native_fruit=original, inputs=screening["inputs"] |
         fingerprints([survey_receipt,variant,Path(__file__),*(source/n for n in FILES)])))
    return case, frozen, adapter


def audit(out):
    spec = out/"protocol.json"
    plan = read(spec)
    if plan["schema"] != SCHEMA:
        raise ValueError("Use a registered original identity trial")
    require_hashes(plan["inputs"])
    case, source, frozen = plan["case"], Path(plan["source"]), Path(plan["input"])
    mission, scene = native.source_manifest(source)
    m, w = native.source_manifest(frozen)
    if (m != with_pickup(mission,case) or native.originals(scene) != native.originals(w) or
            any((frozen/name).resolve() != (source/name).resolve() for name in FILES) or
            case["target"] not in plan["native_fruit"] or case["target"] in plan["seen"]):
        raise ValueError("Changes outside the registered original-orchard stop or fruit assignment")
    run = out/"episode"
    with patch.object(native,"ACTIONS",("SELECT_"+case["side"].upper(),*native.ACTIONS[1:])):
        native.audit(run)
    checked = run / "verified_original_orchard.json"
    verdict = read(checked)
    harvest = read(run/"trial/harvest.json")
    before = native.event(harvest["events"],"vla_target_proposals")
    guard = native.event(harvest["events"],"native_heldout_identity_confirmed",model=case["target"])
    selected = native.event(harvest["events"],"vla_target_selected",model=case["target"],side=case["side"])
    confirm_selection(case,before["choices"],guard["action"])
    if (not verdict["passed"] or verdict["loaded_model"] != case["target"] or
            guard["choices"] != before["choices"] or not before["sim_time"] <= guard["sim_time"] <= selected["sim_time"]):
        raise ValueError("Actual VLA selection and cargo must match the registered held-out fruit")
    overview = run/"trial/whole_task/target_overview.png"
    save(out/"verified_heldout_fruit.json",verdict | dict(schema=SCHEMA, case=case, labeled_fruit=plan["seen"],
         inputs=verdict["inputs"] | plan["inputs"] | fingerprints([checked,spec,overview]),
         statement="One distinct scene fruit without target labels in this adapter's task or wrist train/selection "
                   "sets, using simulator candidate pose projection; not a vision-only detection or generalization rate."))


def run(survey, out, index):
    import full_local as engine
    from task_vla_rollout import WholePick

    case, staged, adapter = stage(survey,out,index)
    original_main, execute = engine.main, WholePick.execute

    def main():
        argv = sys.argv.copy()
        argv[argv.index("--task-side")+1] = case["side"]
        with patch.object(sys,"argv",argv):
            original_main()

    def checked(pick, action):
        if action.name in ("SELECT_LEFT","SELECT_RIGHT"):
            confirm_selection(case,pick.choices,action.name)
            pick.arm.event("native_heldout_identity_confirmed",model=case["target"],action=action.name,
                           choices=pick.choices)
        return execute(pick,action)

    try:
        with patch.object(engine,"main",main), patch.object(WholePick,"execute",checked):
            native.run(staged,adapter,out/"episode")
        audit(out)
    except Exception as error:
        trial = out/"episode/trial"
        evidence = [trial/n for n in ("mission.json","harvest.json","nav_truth.jsonl",
                                      "gazebo_harvest.mp4","whole_task/target_overview.png")]
        save(out/"failure.json",dict(schema=SCHEMA, passed=False, case=case, failure=str(error),
             inputs=fingerprints([out/"protocol.json",*(p for p in evidence if p.is_file())])))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--survey",type=lambda s: Path(s).resolve(),required=True)
    parser.add_argument("--output",type=lambda s: Path(s).resolve(),required=True)
    parser.add_argument("--rank-index",type=int,default=0)
    args = parser.parse_args()
    run(args.survey,args.output,args.rank_index)
