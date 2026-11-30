"""Freeze a new native comparison with no target-tree exposure to the view scorer."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

from . import orchard_pose_transport as nominate
from .approach_capture import fingerprints, require_hashes
from .joint_stations import WOOD_BAND, footprint_rectangle, read, save
from .mobile_map import Grid, blocked_segment


SCHEMA = "orchard-native-prospective-v1"
SEED = 2026112135
PER_STRATUM = 30
MAX_EXACT_PARKS = 4


def freeze(catalogue,broad,v25,v30,v31,v32,v33,map_file,root):
    scoring = v33/"occlusion_benchmark/scores.json"
    evidence = read(scoring)
    require_hashes(evidence["inputs"])
    prior_enrolled = (v33/"registration.json","targets")
    earlier_wrist = (broad,"trials")
    use = nominate.choose_targets
    n, seed = nominate.SITES_PER_STRATUM, nominate.SEED
    original = root/"nominated"
    if not original.exists():
        def new_targets(cat,roster,history):
            rows, forbidden = use(cat,roster,[*history,prior_enrolled,earlier_wrist])
            seen = set(evidence["training_trees"])|set(evidence["test_trees"])
            if seen & set(r["tree"] for r in rows):
                raise ValueError("New tests overlap the earlier view training or validation")
            return [r|dict(split="test") for r in rows],forbidden

        try:
            nominate.choose_targets, nominate.SITES_PER_STRATUM, nominate.SEED = new_targets, PER_STRATUM, SEED
            nominate.freeze(catalogue,broad,v25,v30,v31,v32,map_file,original)
        finally:
            nominate.choose_targets, nominate.SITES_PER_STRATUM, nominate.SEED = use, n, seed

    cfg, legs = (read(original/name) for name in ("registration.json","protocol.json"))
    mp, cat = read(map_file),read(catalogue)
    require_hashes(cfg["inputs"]|legs["inputs"]|cat["fingerprints"])
    registered = {r["tree"] for r in legs["rows"]}
    if (cfg["seed"]!=SEED or cfg["catalogue"]!=str(catalogue) or any(r["split"]!="test" for r in legs["rows"]) or
            registered&(set(evidence["training_trees"])|set(evidence["test_trees"])|
                        {r["tree"] for r in read(prior_enrolled[0])["targets"]})):
        raise ValueError("Saved nominations do not have the required disjoint registration")
    source = Grid.read(Path(mp["full_map"]))
    require_hashes({str(source.path):mp["map_yaml_sha256"],str(source.image_path):mp["map_image_sha256"]})
    wood_path = Path(cat["wood_cache"])
    wood = read(wood_path)
    hull = footprint_rectangle(cfg["footprint"],cfg["padding_m"])
    inputs = fingerprints([Path(__file__),scoring,original/"registration.json",original/"protocol.json",
                           v33/"registration.json",broad,map_file,source.path,source.image_path,wood_path])
    ensemble = {p:d for p,d in evidence["inputs"].items() if Path(p).name.startswith("vision_plain_")}
    if len(ensemble)!=3:
        raise ValueError("Freeze all three published-development model seeds")
    crops = root/"exact_maps"
    crops.mkdir()
    selected, ledger = [], []
    for r in legs["rows"]:
        accepted, results = [], []
        for i,station in enumerate(r["stations"]):
            directions = {key:station[key]["selected"]["path"] for key in ("ingress","egress")}
            entries = [directions["ingress"][0],station["park"],directions["egress"][-1]]
            crop = source.crop_route(entries,crops/f"tree_{r['tree']:03d}_{i:02d}")
            grid = Grid.read(Path(crop["research_yaml"]))
            pixels,_ = grid.collision_projection(wood["vertices_in_world"],wood["triangles"],WOOD_BAND)
            pixels.save(grid.image_path)
            grid = replace(grid,pixels=pixels)
            blockers = {k:blocked_segment(grid,v,hull) for k,v in directions.items()}
            receipt = fingerprints([grid.path,grid.image_path])
            inputs |= receipt
            if not any(blockers.values()) and len(accepted)<MAX_EXACT_PARKS:
                accepted.append(station|dict(nominated_index=i))
            results.append(dict(index=i,first_blocked=blockers,checks=receipt))
        ledger.append(dict(tree=r["tree"],site=r["site"],nominated=len(r["stations"]),exact=len(accepted),records=results))
        selected.append(r|dict(stations=accepted))
    proof = root/"admission.json"
    save(proof,dict(schema=SCHEMA,inputs=inputs|ensemble,rows=ledger,checkpoints=ensemble,
                  scores_source=str(scoring),outcomes_observed=False,
                  scope="Cohort, learner weights and exact map sweep are fixed before any new wrist or motion outcome. "
                        "Failed geometry remains in the denominator. Earlier detector exposure is recorded separately."))
    freezes = cfg["inputs"]|ensemble|inputs|fingerprints([proof])
    registered = root/"registration.json"
    save(registered,cfg|dict(inputs=freezes,scope=read(proof)["scope"]))
    final = root/"protocol.json"
    save(final,legs|dict(rows=selected,inputs=freezes|fingerprints([registered]),scope=read(proof)["scope"]))
    print(json.dumps(dict(registered=len(selected),trees_with_clear_routes=sum(bool(r["stations"]) for r in selected),
                          available=sum(len(r["stations"]) for r in selected))),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("catalogue","broad","v25","v30","v31","v32","v33","map","root"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    a = p.parse_args()
    freeze(a.catalogue,a.broad,a.v25,a.v30,a.v31,a.v32,a.v33,a.map,a.root)


if __name__=="__main__":
    main()
