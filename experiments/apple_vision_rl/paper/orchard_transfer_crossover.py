"""Register the complementary light for every admitted prospective transfer tree."""

import argparse
from pathlib import Path

from . import orchard_transfer_trials as paired
from .approach_capture import fingerprints,require_hashes
from .joint_stations import read,save
from .mobile_harvest_trials import checked


def freeze(root,prompts,primary,map_file,center,optics,weights,output,exploratory):
    plan=checked(primary)
    source=primary/"cohort.json"
    data=read(source)
    require_hashes(data["inputs"])
    masks={row["tree"]:row["condition"] for row in data["rows"]}
    modes={row["tree"]:row["order"] for row in plan["trials"]}
    outcomes=list((primary/"runs").glob("*.exit.json"))
    if outcomes and not exploratory:
        raise ValueError("Register the complementary lighting before observing completed primary trials")
    original=paired.assigned_condition

    def other(tree):
        locked=masks[tree]
        complement,=[c for c in paired.CONDITIONS if c!=locked["light"]]
        return locked|dict(light=complement)

    try:
        paired.assigned_condition=other
        paired.freeze(root,prompts,map_file,center,optics,weights,output)
    finally:
        paired.assigned_condition=original
    new=checked(output)
    if {row["tree"]:row["order"] for row in new["trials"]}!=modes:
        raise ValueError("The lighting condition may not change the paired transfer census")
    save(output/"crossover.json",dict(primary=str(primary),trial_set=sorted(modes),
          registered_after_primary_outcomes=bool(outcomes),completed_exit_ledgers=[str(p) for p in sorted(outcomes)],
          inputs=fingerprints([Path(__file__),source,primary/"trial.json",output/"cohort.json",output/"trial.json",*outcomes]),
          scope="Companion light, same apple, parking pose, ingress offset, modes, and route. Within-tree repeats are not independent trees."))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","prompts","primary","map","center","optics","weights","output"):
        p.add_argument("--"+n,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--exploratory",action="store_true",help="Declare the complementary light after any primary exit")
    a=p.parse_args()
    freeze(a.root,a.prompts,a.primary,a.map,a.center,a.optics,a.weights,a.output,a.exploratory)


if __name__=="__main__":
    main()
