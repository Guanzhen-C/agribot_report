"""Keep the original orchard map geometry while cropping private mobile trials."""

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import yaml

from .catalog import file_hash


def blocked_segment(grid, poses, footprint):
    if not poses or not grid.covers_footprint(poses[0], footprint):
        return poses[0] if poses else []
    cell = grid.config["resolution"]
    for a, b in zip(poses, poses[1:]):
        dx, dy = b[0]-a[0], b[1]-a[1]
        angle = math.remainder(b[2]-a[2], math.tau)
        count = max(1, math.ceil(math.hypot(dx, dy)/(.5*cell)), math.ceil(abs(angle)/.04))
        for i in range(1, count+1):
            u = i/count
            pose = [a[0]+u*dx, a[1]+u*dy, a[2]+u*angle]
            if not grid.covers_footprint(pose, footprint):
                return pose
    return None


@dataclass(frozen=True)
class Grid:
    path: Path
    image_path: Path
    config: dict
    pixels: Image.Image

    @classmethod
    def read(cls, path):
        path = path.resolve()
        config = yaml.safe_load(path.read_text())
        resolution = config["resolution"]
        origin = config["origin"]
        if (not math.isfinite(resolution) or resolution <= 0. or len(origin) != 3 or
                not all(map(math.isfinite, origin)) or abs(origin[2]) > 1e-8 or
                config.get("mode", "trinary") != "trinary" or config["negate"] not in (0, 1) or
                not 0 <= config["free_thresh"] < config["occupied_thresh"] <= 1):
            raise ValueError("Unsupported orchard occupancy map")
        image = (path.parent / config["image"]).resolve()
        with Image.open(image) as source:
            if source.mode != "L":
                raise ValueError("Expected the original grayscale orchard raster")
            pixels = source.copy()
        return cls(path, image, config, pixels)

    def pixel(self, x, y):
        ox, oy, _ = self.config["origin"]
        r = self.config["resolution"]
        return (x-ox)/r, self.pixels.height-(y-oy)/r

    def verify_parent(self, cropped):
        for name in ("resolution", "negate", "free_thresh", "occupied_thresh"):
            if self.config[name] != cropped.config[name]:
                raise ValueError(f"Original orchard raster differs in {name}")
        x, bottom = self.pixel(*cropped.config["origin"][:2])
        top = bottom-cropped.pixels.height
        x0, y0 = round(x), round(top)
        x1, y1 = x0+cropped.pixels.width, y0+cropped.pixels.height
        if (abs(x-x0) > 1e-5 or abs(top-y0) > 1e-5 or not 0 <= x0 < x1 <= self.pixels.width or
                not 0 <= y0 < y1 <= self.pixels.height):
            raise ValueError("Installed crop is not aligned to the asserted full map")
        if self.pixels.crop((x0, y0, x1, y1)).tobytes() != cropped.pixels.tobytes():
            raise ValueError("Installed crop pixels do not match the asserted full map")
        return [x0, y0, x1, y1]

    def covers_footprint(self, pose, footprint):
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        uv = [self.pixel(x+c*dx-s*dy, y+s*dx+c*dy) for dx, dy in footprint]
        cols, rows = zip(*uv, strict=True)
        left, top = math.floor(min(cols)), math.floor(min(rows))
        right, bottom = math.floor(max(cols))+1, math.floor(max(rows))+1
        if not 0 <= left < right <= self.pixels.width or not 0 <= top < bottom <= self.pixels.height:
            return False
        mask = Image.new("1", (right-left, bottom-top), 0)
        ImageDraw.Draw(mask).polygon([(u-left, v-top) for u, v in uv], fill=1)
        values = np.asarray(self.pixels.crop((left, top, right, bottom)))[np.asarray(mask)]/255.
        occupancy = values if self.config["negate"] else 1.-values
        return bool(occupancy.size and np.all(occupancy < self.config["free_thresh"]))

    def crop_route(self, poses, directory, *, margin=6.):
        xs, ys, _ = zip(*poses, strict=True)
        x0, y0 = self.pixel(min(xs)-margin, max(ys)+margin)
        x1, y1 = self.pixel(max(xs)+margin, min(ys)-margin)
        x0, y0 = max(0, math.floor(x0)), max(0, math.floor(y0))
        x1, y1 = min(self.pixels.width, math.ceil(x1)), min(self.pixels.height, math.ceil(y1))
        if not x0 < x1 or not y0 < y1:
            raise ValueError("Research route is outside the full orchard map")
        ox, oy, _ = self.config["origin"]
        r = self.config["resolution"]
        config = self.config | dict(image="map.pgm", mode="trinary",
                                    origin=[ox+x0*r, oy+(self.pixels.height-y1)*r, 0.])
        directory.mkdir()
        self.pixels.crop((x0, y0, x1, y1)).save(directory / "map.pgm")
        (directory / "map.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        return dict(source=str(self.path), source_image_sha256=file_hash(self.image_path),
                    source_yaml_sha256=file_hash(self.path), research_crop=[x0, y0, x1, y1],
                    research_yaml=str(directory / "map.yaml"))

    def collision_projection(self, vertices, faces, band):
        """Conservatively occupy pixels covered by source faces intersecting a height band."""
        triangles = np.asarray(vertices)[faces]
        bottom = triangles.min(axis=1)
        top = triangles.max(axis=1)
        lo, hi = band
        ox, oy, _ = self.config["origin"]
        r = self.config["resolution"]
        selected = triangles[(bottom[:, 2] <= hi) & (top[:, 2] >= lo) & (bottom[:, 0] <= ox+r*self.pixels.width) &
                             (top[:, 0] >= ox) & (bottom[:, 1] <= oy+r*self.pixels.height) & (top[:, 1] >= oy)]
        occupied = 255 if self.config["negate"] else 0
        result = self.pixels.copy()
        draw = ImageDraw.Draw(result)
        for face in selected:
            draw.polygon([self.pixel(*vertex[:2]) for vertex in face], fill=occupied)
        before = np.asarray(self.pixels)/255.
        was_free = (before if self.config["negate"] else 1.-before) < self.config["free_thresh"]
        newly_blocked = int((was_free & (np.asarray(result) == occupied)).sum())
        return result, dict(height_band_m=list(band), selected_faces=len(selected), newly_blocked_free_pixels=newly_blocked)
