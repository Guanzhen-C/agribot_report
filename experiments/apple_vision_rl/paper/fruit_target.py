"""Select a target from RGB-D before checking the simulator object identity."""

import argparse
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import label
from scipy.spatial.transform import Rotation

from .catalog import file_hash
from .joint_stations import read, save


RADIAL_APPLE_M = .032
NEAR_SHOULDER_M, FAR_SHOULDER_M = .12, .52
BIND_RADIUS_M, AMBIGUITY_M = .045, .02
DEPTH_LAYER_M = .040
MIN_COMPONENT = 12
LITE6_SHOULDER = (.252327, .000972, .383715)
PAIR_MIN_PIXELS, PAIR_MIN_METRES = 24, .085  # At 320x240 detector resolution.


def candidates(probability, depth, camera, fov, shoulder, threshold, *, far_shoulder=FAR_SHOULDER_M, margin=7):
    """Operate only on calibrated depth, mask scores and fixed robot geometry."""
    if (depth.shape != (240, 320) or probability.shape != (120, 160) or len(camera) != 7 or len(shoulder) != 3 or
            not np.isfinite(probability).all() or not np.isfinite([*camera, *shoulder, fov, threshold]).all() or
            not 0. < fov < math.pi or not 0. < threshold < 1. or
            not FAR_SHOULDER_M <= far_shoulder <= 1. or not 7 <= margin <= 32):
        raise ValueError("Invalid orchard target image or calibration")
    components, count = label(probability >= threshold, structure=np.ones((3, 3)))
    focal = depth.shape[1]/(2*math.tan(fov/2.))
    rotation = Rotation.from_quat(camera[3:])
    archive = []
    for component in range(1, count+1):
        rows, cols = np.nonzero(components == component)
        if len(rows) < MIN_COMPONENT:
            continue
        ranges = depth[2*rows, 2*cols]
        valid = np.isfinite(ranges) & (ranges > .04) & (ranges < 2.)
        if valid.sum() < max(MIN_COMPONENT, .6*len(rows)):
            continue
        valid &= np.abs(ranges-np.median(ranges[valid])) < DEPTH_LAYER_M
        if valid.sum() < max(MIN_COMPONENT, .6*len(rows)):
            continue
        u, v, z = 2*cols[valid], 2*rows[valid], ranges[valid]
        optical = np.column_stack((z, (160.-u)*z/focal, (120.-v)*z/focal))
        extent = max(np.ptp(np.quantile(optical[:, 1:], [.1, .9], axis=0), axis=0))
        if not .012 <= extent <= .098:
            continue
        surface = np.median(optical, axis=0)
        center = np.asarray(camera[:3])+rotation.apply(surface+RADIAL_APPLE_M*surface/np.linalg.norm(surface))
        distance = math.dist(center, shoulder)
        xy = [int(round(float(np.median(axis)))) for axis in (u, v)]
        if not (margin <= xy[0] < 320-margin and margin <= xy[1] < 240-margin):
            continue
        archive.append(dict(uv=xy, center_in_base=center.tolist(), distance_to_shoulder_m=distance,
                            coarse_reach=bool(NEAR_SHOULDER_M <= distance <= far_shoulder and center[2] > .22),
                            corroborating_pixels=int(valid.sum()), confidence=float(probability[rows[valid], cols[valid]].mean()),
                            depth_extent_m=float(extent)))
    return sorted(archive, key=lambda row: (not row["coarse_reach"], row["distance_to_shoulder_m"], -row["confidence"], row["uv"]))


def bind(selected, centers):
    """Confirm identity for simulated loading; never suggest an alternative target."""
    distances = sorted((math.dist(selected["center_in_base"], point), model) for model, point in centers.items())
    if not distances or distances[0][0] > BIND_RADIUS_M:
        raise ValueError("The RGB-D target does not match an enabled simulation object")
    if len(distances) > 1 and distances[1][0]-distances[0][0] < AMBIGUITY_M:
        raise ValueError("RGB-D target association is ambiguous")
    distance, model = distances[0]
    return model, distance


def ordered_pair(results):
    """Require two separable RGB-D components; never choose a subset with oracle help."""
    eligible = [r for r in results if r["coarse_reach"]]
    if len(eligible) != 2:
        raise ValueError(f"Expected exactly two qualified fruit, observed {len(eligible)}")
    left, right = sorted(eligible, key=lambda r: r["uv"][0])
    if (right["uv"][0]-left["uv"][0] < PAIR_MIN_PIXELS or
            math.dist(left["center_in_base"], right["center_in_base"]) < PAIR_MIN_METRES):
        raise ValueError("The two visual candidates cannot be separately resolved")
    return left, right


def bind_pair(choices, centers):
    """Verify a fixed optical pair one-to-one; the caller's order cannot change here."""
    if len(choices) != 2 or len(centers) != 2:
        raise ValueError("A paired grasp needs two observed physical candidates")
    matches = [bind(candidate, centers) for candidate in choices]
    if len({name for name, _ in matches}) != 2:
        raise ValueError("Two detections cannot refer to the same physical fruit")
    return matches


class TargetDetector:
    def __init__(self, fit, variant, fit_sha256):
        import torch
        from .fruit_viewnet import ViewNet, image_tensor

        spec = fit / "fit.json"
        if file_hash(spec) != fit_sha256:
            raise ValueError("The registered detector configuration changed")
        settings = read(spec)["variants"][variant]
        weights = (fit / settings["file"]).resolve()
        if weights.parent != fit.resolve() or file_hash(weights) != settings["sha256"]:
            raise ValueError("The registered detector checkpoint changed")
        torch.set_num_threads(2)
        self.torch, self.image_tensor = torch, image_tensor
        self.model = ViewNet().eval()
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.threshold, self.use_depth = settings["threshold"], settings["depth"]
        self.provenance = dict(fit_sha256=fit_sha256, weights_sha256=settings["sha256"], variant=variant,
                               threshold=self.threshold, weight_file=str(weights))

    def predict(self, rgb, depth, camera, fov, shoulder, **envelope):
        x = self.torch.from_numpy(self.image_tensor(rgb, depth)[None]).float()
        if not self.use_depth:
            x[:, 3:] = 0.
        with self.torch.no_grad():
            probability = self.model(x).sigmoid()[0, 0].numpy()
        return candidates(probability, depth, camera, fov, shoulder, self.threshold, **envelope), probability


def replay(args):
    detector = TargetDetector(args.fit, args.variant, file_hash(args.fit / "fit.json"))
    rows = []
    for file in args.frame:
        with np.load(file, allow_pickle=False) as sample:
            results, _ = detector.predict(sample["rgb"], sample["depth_m"], sample["camera_in_base"],
                                          sample["fov"].item(), LITE6_SHOULDER)
            cue = sample["target_pixel"].tolist()
        selected = next((row for row in results if row["coarse_reach"]), None)
        rows.append(dict(frame=str(file.resolve()), frame_sha256=file_hash(file), choice=selected, candidates=results,
                         reference_cue=cue, choice_cue_error_px=None if selected is None else math.dist(cue, selected["uv"])))
    save(args.output, dict(provenance=detector.provenance, frames=rows,
                           scope="Frozen RGB-D target selection; the simulator cue is used only after selection for scoring"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--variant", default="rgbd_counterfactual")
    parser.add_argument("--frame", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    replay(parser.parse_args())


if __name__ == "__main__":
    main()
