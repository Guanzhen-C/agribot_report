"""Enroll untouched observation-policy test trees before recording contact outcomes."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from unittest.mock import patch

import torch
from scipy.spatial.transform import Rotation

from . import orchard_cross_stage_assay as assay
from . import orchard_risk_observation as risk
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_confirmation_qualification import FIXED_RULE
from .sealed_hash_session import sealed_hash_session


SCHEMA = "prospective-risk-observation-holdout-v154"
PROBES = {"central_leader": (("t53002_000", 1.70), ("t53009_004", 1.90)),
          "open_v": (("t63007_000", 1.90), ("t63008_001", 1.70))}
RADII = (1.70, 1.90)
SHORT = .0178
EDGE = .045
D = risk.development


def assignment(tag, radius):
    edge = radius - 1000.*D.CROSS.CLOSE_M
    offsets = [round(sign*(edge+delta), 6) for sign in (-1, 1) for delta in (-EDGE, EDGE)]
    random.Random(f"{SCHEMA}:{tag}").shuffle(offsets)
    return [dict(index=i, lateral_mm=x, short_m=SHORT) for i,x in enumerate(offsets)]


def freeze(source, out):
    road = source / "blocked_assignments/roster.json"
    table = source / "proposals/admission_proposals.json"
    routes, grouping = map(read, (road, table))
    catalogued = {r["park_id"]:r for r in routes["screened"]}
    signatures = grouping["inputs"] | routes["inputs"] | fingerprints([road, table, Path(__file__), Path(assay.__file__)])
    require_hashes(signatures)
    out.mkdir(parents=True, exist_ok=False)
    paths, registry = [], {}
    for layout, picks in PROBES.items():
        p, = [Path(s) for s in grouping["nominations"] if Path(s).parent.parent.name == layout]
        options = read(p)
        prior = {tag: r for r in options["rows"] for tag in r["selected"][FIXED_RULE]}
        chosen = []
        registry[layout] = []
        for tag, radius in picks:
            route, r = catalogued[tag], prior[tag]
            if route["layout"] != layout or route["tree"] != r["tree"] or route["route_vetoes"]:
                raise ValueError("Only the surveyed map and its original proposed stationary pose may be used")
            chosen.append(r | dict(parks={tag:r["parks"][tag]}, selected={k:[tag] if k == FIXED_RULE else []
                                                                          for k in options["policies"]}))
            registry[layout].append(dict(park=tag, tree=r["tree"], fruit=r["site"], radius_mm=radius,
                                         probes=assignment(tag,radius)))
        folder = out / layout
        folder.mkdir()
        spec = folder / "nominations.json"
        signed = options["inputs"] | signatures | fingerprints([p, Path(options["catalogue"])])
        require_hashes(signed)
        save(spec, options | dict(rows=chosen, inputs=signed, study=SCHEMA))
        paths.append(spec)
    save(out / "enrollment.json", dict(schema=SCHEMA, inputs=signatures | fingerprints(paths), registry=registry,
         scope="Separate stationary assay, not permission to drive steep terrain. Candidate identity, size and lateral "
               "assignments sealed before policy scores or contact. Arm-only admission never counts as live mobile visibility."))
    print(json.dumps(registry), flush=True)


def prepare(screen, checkpoint, chain_path, optic, out):
    freeze_path, fit_path = screen / "enrollment.json", checkpoint / "verified_development.json"
    enrollment, fit, chain = map(read, (freeze_path, fit_path, chain_path))
    if enrollment["schema"] != SCHEMA or fit["schema"] != risk.SCHEMA:
        raise ValueError("Use the sealed sites and already frozen offline policies")
    known = set(fit["training_trees"])
    bundle = risk.load_bundle(checkpoint)
    if set(bundle["training_trees"]) != known:
        raise ValueError("Both frozen ensemble roles must have the verified fit split")
    files = [checkpoint / "model.json", *(checkpoint / f"head_{s}.npz" for s in risk.prior.SEEDS)]
    require_hashes({str(optic): fit["inputs"][str(optic)]})
    direct = fingerprints([freeze_path, fit_path, chain_path, Path(chain["chain"]), optic, *files,
                           Path(__file__), Path(risk.__file__)])
    archive = enrollment["inputs"] | fit["inputs"] | chain["inputs"]
    jobs, rows = [], []
    for layout, picks in enrollment["registry"].items():
        loc = screen / layout
        nom, proof = loc / "nominations.json", loc / "verified.json"
        options, measured = map(read, (nom, proof))
        if {r["park"] for r in picks} != measured["parks"].keys():
            raise ValueError("Do not omit a screened candidate")
        archive |= options["inputs"] | measured["inputs"]
        direct |= fingerprints([nom, proof, Path(options["catalogue"])])
        for r in picks:
            tag, radius = r["park"], r["radius_mm"]
            evidence = measured["parks"][tag]
            tree, site = (evidence[k] for k in ("tree", "site"))
            if tree in known or (tree,site) != (r["tree"],r["fruit"]) or r["probes"] != assignment(tag, radius):
                raise ValueError("An optical or physical evaluation tree cannot enter fitting or change assignment")
            rows.append(r | dict(layout=layout, first_view=evidence["first_view"], robust_arm=evidence["robust_arm_pair"],
                                 robust_mobile_nominal=evidence["robust_joint"], arm_proof=evidence["arm_proof"]))
            if not evidence["robust_arm_pair"]:
                continue
            selected, = [x for x in options["rows"] if tag in x["parks"]]
            pose = selected["parks"][tag]["base"]
            yaw = float(Rotation.from_quat(pose[3:]).as_euler("xyz")[2])
            jobs.append(dict(id=f"{tag}_r{round(radius*100):03}", park_id=tag, tree=tree, site=site, layout=layout,
                             split="test", park=[*pose[:2],yaw], reference_pose=pose, catalogue=options["catalogue"],
                             radius_mm=radius, probes=r["probes"]))
    require_hashes(archive | direct)
    out.mkdir(parents=True, exist_ok=False)
    plan = out / "protocol.json"
    save(plan, dict(schema=D.PAIR.bank.SCHEMA, study=SCHEMA, optics=str(optic), chain=chain["chain"], inputs=direct,
         audit_inputs=archive, policy_root=str(checkpoint), jobs=jobs, groups=dict(test=sorted({r["tree"] for r in jobs})),
         enrollment=rows, prices=dict(false_close=risk.FALSE_CLOSE, missed=risk.MISSED_CLOSE, per_s=risk.prior.PRICE_PER_SIM_S),
         primary="fixed_action_macro_tree_cost_factorized_vs_static_risk", secondary=list(risk.POLICIES),
         scope="No posterior threshold or checkpoint is selected using any of these new fixed-action contacts."))
    save(out / "seal.json", dict(schema=SCHEMA, inputs=fingerprints([plan])))
    print(json.dumps(dict(sites=rows, parked_jobs=len(jobs))), flush=True)


def verify(root):
    signed = read(root / "seal.json")
    require_hashes(signed["inputs"])
    cfg = read(root / "protocol.json")
    if signed["schema"] != SCHEMA or cfg["study"] != SCHEMA:
        raise ValueError("Use the original site and observation protocol")
    require_hashes(cfg["inputs"])
    return cfg


def audit(root, cfg):
    with patch.object(D, "SHORT_M", (SHORT,)):
        D.audit(root, cfg)
    signed = cfg["inputs"] | cfg["audit_inputs"]
    optics = risk.F.archive.load_fit(Path(cfg["optics"]))
    model = risk.load_bundle(Path(cfg["policy_root"]))
    records = list(risk.acquire_extension(root, cfg, optics, signed))
    eligible = {r["park_id"] for r in cfg["jobs"]}
    records += [dict(key=f"{r['park']}:{p['index']:02d}", tree=r["tree"], status="arm_screen_veto", contact=None)
                for r in cfg["enrollment"] if r["park"] not in eligible for p in r["probes"]]
    require_hashes(signed)
    result = list(risk.evaluate(records, model))
    stats = risk.summary(result)
    save(root / "verified_holdout.json", dict(schema=SCHEMA, inputs=signed, rows=result,
         admission=Counter(r["robust_arm"] for r in cfg["enrollment"]), statistics=stats,
         scope="Prospectively recorded stationary simulator contacts; no adaptive commands or mobile custody ran here. "
               "Retain stationary arm screen failures and report rollout costs only where both views and contact exist."))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "prepare", "record", "worker", "audit"))
    for k in ("root", "source", "screen", "checkpoint", "chain", "optics", "output"):
        p.add_argument("--"+k, required=k == "root", type=lambda s: Path(s).resolve())
    p.add_argument("--job")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    torch.set_num_threads(2)
    with sealed_hash_session():
        if a.mode == "freeze":
            freeze(a.source, a.root)
        elif a.mode == "prepare":
            prepare(a.screen, a.checkpoint, a.chain, a.optics, a.root)
        else:
            D.PAIR.bank.isolated()
            cfg = verify(a.root)
            if a.mode == "record":
                with patch.object(D.PAIR.bank, "__spec__", __spec__):
                    D.PAIR.bank.record(a.root, cfg, a.limit if a.limit is not None else len(cfg["jobs"]))
            elif a.mode == "worker":
                with patch.object(D, "RADII_MM", RADII):
                    D.worker(cfg, a.job, a.output)
            else:
                audit(a.root, cfg)
