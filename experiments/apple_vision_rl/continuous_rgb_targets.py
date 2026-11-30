"""Extract visible body targets for the continuous actor's RGB-only training."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial.transform import Rotation

from .continuous_dataset import sha256
from .parked_scene import CAMERA, TCP, WRIST_FOV, wrist_orientation_in_shell
from .task_vla_wire import OVERVIEW_FOV


SCHEMA = "original-orchard-rgb-body-supervision-v1"
RADIUS = .035
BODY_OFFSET = .032
STEP_ACTIONS = ("PREGRASP", "ADVANCE", "CLOSE")
VIEWS = ("wrist", "overview")
ROLES = ("train", "validation", "test")


def read(path):
    return json.loads(path.read_text())


def split_role(tree, withheld):
    if tree in withheld:
        return "test"
    token = hashlib.sha256(f"orchard-rgb-target-v1/{tree}".encode()).digest()[0]
    return "validation" if token < 38 else "train"


def expand_test_trees(ledger, withheld, count):
    additional = {r["tree"] for r in ledger["sites"].values() if r["full_route"]} - withheld
    return withheld | set(sorted(additional, key=lambda tree: hashlib.sha256(
        f"orchard-rgb-target-blind-v1/{tree}".encode()).digest())[:count])


def view_center(body, base, tcp, overview):
    local = Rotation.from_quat(base[3:]).inv().apply(body - base[:3])
    wrist = Rotation.from_quat(tcp[3:])
    overview = np.asarray(overview)
    return (wrist_orientation_in_shell().inv().apply(wrist.inv().apply(local - tcp[:3]) + TCP - CAMERA),
            Rotation.from_euler("xyz", overview[3:]).inv().apply(local - overview[:3]))


def body_pixels(rgb, center, fov, depth=None):
    """Return the visible red component consistent with the annotated apple surface."""
    height, width = rgb.shape[:2]
    x, y, z = center
    if not np.isfinite(center).all() or x <= RADIUS + .02:
        return None
    focal = width / (2. * math.tan(fov / 2.))
    u, v = width / 2. - focal*y/x, height / 2. - focal*z/x
    if not (0. <= u < width and 0. <= v < height):
        return None
    # Bound the patch conservatively near the image edge; solve the optical ray below.
    span = focal * RADIUS / (x-RADIUS) * (1. + max(abs(y), abs(z))/x)
    left, right = max(0, math.floor(u-span)), min(width, math.ceil(u+span+1.))
    top, bottom = max(0, math.floor(v-span)), min(height, math.ceil(v+span+1.))
    yy, xx = np.mgrid[top:bottom, left:right]
    q, r = (width/2.-xx)/focal, (height/2.-yy)/focal
    a = 1. + q*q + r*r
    dot = x + y*q + z*r
    disc = dot*dot - a*(x*x+y*y+z*z-RADIUS**2)
    inside = disc >= 0.
    red, green, blue = rgb[top:bottom, left:right].astype(np.float32).transpose(2, 0, 1)
    found = inside & (red >= 9.) & (red >= 1.7*green+3.) & (red >= 1.3*blue+3.)
    if depth is not None:
        distance = (dot - np.sqrt(np.maximum(0., disc))) / a
        surface = depth[top:bottom, left:right]
        found &= np.isfinite(surface) & (np.abs(surface-distance) <= .013)
    labels, count = ndimage.label(found, structure=np.ones((3, 3), dtype=bool))
    if not count:
        return None
    sizes = np.bincount(labels.ravel())[1:]
    size = int(sizes.max())
    if size < max(8, (.035 if depth is not None else .13)*int(inside.sum())):
        return None
    cy, cx = np.nonzero(labels == sizes.argmax()+1)
    return dict(uv=[float(cx.mean()+left), float(cy.mean()+top)], projected_uv=[u, v],
                bbox=[int(cx.min()+left), int(cy.min()+top), int(cx.max()+left+1), int(cy.max()+top+1)],
                pixels=size, depth_verified=depth is not None)


def sized_rgb(image):
    if image.shape != (480, 640, 3) or image.dtype != np.uint8:
        raise ValueError("Expected the mounted cameras' native RGB frames")
    resized = Image.fromarray(image).resize((256, 192), getattr(Image, "Resampling", Image).LANCZOS)
    canvas = np.zeros((256, 256, 3), dtype=np.uint8)
    canvas[32:224] = np.asarray(resized)
    return canvas.transpose(2, 0, 1)


def registered(path, pins):
    known = pins.get(str(path))
    if not known or sha256(path) != known:
        raise ValueError(f"Evidence changed or was not admitted by the full-route verifier: {path}")
    return known


def frames(ledger, coverage, withheld):
    if ledger["schema"] != "original-orchard-motion-capture-dataset-v1":
        raise ValueError("Only the independently checked 23-waypoint route ledger is admitted")
    inventory = {r["site"]: r for r in coverage["rows"]}
    for site, row in sorted(ledger["sites"].items()):
        if not row["full_route"]:
            continue
        tree = row["tree"]
        stock = inventory[site]
        if tree != stock["tree"]:
            raise ValueError("The registered original tree has changed")
        socket = np.asarray(stock["socket_pose"])
        body = socket[:3] + Rotation.from_euler("xyz", socket[3:]).apply([0., 0., -BODY_OFFSET])
        for sample in row["full_route"]:
            if not sample["route_complete"] or sample["site"] != site:
                raise ValueError("A partial or mismatched sample is not RGB supervision")
            pins = sample["inputs"]
            folder = Path(sample["path"]).parents[1]
            mission, harvest, accepted = (folder / name for name in ("mission.json", "harvest.json", "accepted.json"))
            evidence = {str(path): registered(path, pins) for path in (mission, harvest, accepted)}
            manifest = read(mission)["manifest"]
            number = int(sample["model"].rsplit("_", 1)[1]) - 1
            if not np.allclose(manifest["apples"][number], socket[:3], atol=1e-7, rtol=0.):
                raise ValueError("The captured apple was moved away from its original socket")
            overview = manifest["task_overview_pose"]
            steps = [e for e in read(harvest)["events"] if e["event"] == "task_policy_step"
                     and e["action"] in STEP_ACTIONS]
            for step in steps:
                if step["model"] != sample["model"] or not step["accepted"]:
                    raise ValueError("The receipt does not bind this image to the selected target")
                path = folder / "whole_task" / "raw" / f"step_{step['step']:02d}.npz"
                digest = registered(path, pins)
                with np.load(path, allow_pickle=False) as raw:
                    source = [int(raw[k]) for k in ("wrist_rgb_stamp_ns", "depth_stamp_ns", "overview_stamp_ns")]
                    if (source[1:] != [step["wrist_stamp_ns"], step["overview_stamp_ns"]]
                            or max(source)-min(source) > 60_000_000):
                        continue
                    p, q = view_center(body, raw["base_in_world"], raw["tcp_in_base"], overview)
                    wrist, chassis = raw["wrist_rgb"], raw["overview_rgb"]
                    w = body_pixels(wrist, p, WRIST_FOV, raw["wrist_depth_m"])
                    c = body_pixels(chassis, q, OVERVIEW_FOV) if step["action"] == "PREGRASP" else None
                    yield dict(site=site, tree=tree, role=split_role(tree, withheld), step=step["step"],
                               stamps_ns=source, labels=[w, c], source=str(path), source_sha256=digest,
                               evidence=evidence), (wrist, chassis)


def build(ledger_path, coverage_path, out, withheld, extra=0):
    ledger = read(ledger_path)
    if extra < 0:
        raise ValueError("Additional test trees must be nonnegative")
    withheld = expand_test_trees(ledger, withheld, extra)
    coverage_pin = registered(coverage_path, ledger["inputs"])
    images, pixels, rows = [], [], []
    coverage = read(coverage_path)
    negatives = Counter()
    for record, rgb in frames(ledger, coverage, withheld):
        if not any(record["labels"]):
            negatives[record["role"]] += 1
            continue
        rows.append(record)
        images.append(np.stack([sized_rgb(view) for view in rgb]))
        pixels.append([[-1., -1.] if item is None else [item["uv"][0]*.4, 32.+item["uv"][1]*.4]
                       for item in record["labels"]])
    if not images:
        raise ValueError("No visible annotated apple body was confirmed in original raw RGB")
    out.mkdir(parents=True, exist_ok=False)
    archive = out / "frames.npz"
    np.savez_compressed(archive, views=np.stack(images), pixels=np.asarray(pixels, dtype=np.float32),
                        tree=np.asarray([r["tree"] for r in rows]), role=np.asarray([r["role"] for r in rows]))
    counts = {k: dict(frames=sum(r["role"] == k for r in rows),
                      trees=len({r["tree"] for r in rows if r["role"] == k}),
                      no_label=negatives[k],
                      **{v: sum(r["role"] == k and r["labels"][i] is not None for r in rows)
                         for i, v in enumerate(VIEWS)}) for k in ROLES}
    report = dict(schema=SCHEMA, counts=counts, withheld_trees=sorted(withheld),
                  inputs={str(ledger_path): sha256(ledger_path), str(coverage_path): coverage_pin,
                          str(archive): sha256(archive), str(Path(__file__).resolve()): sha256(Path(__file__))}, rows=rows)
    (out / "dataset.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("ledger", "coverage", "output"):
        parser.add_argument("--" + option, type=lambda raw: Path(raw).resolve(), required=True)
    parser.add_argument("--test-trees", nargs="+", type=int, required=True)
    parser.add_argument("--extra-test-trees", default=0, type=int)
    args = parser.parse_args()
    build(args.ledger, args.coverage, args.output, frozenset(args.test_trees), args.extra_test_trees)
