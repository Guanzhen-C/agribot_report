import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import yaml

from .mobile_map import Grid


def grid_file(directory, image, origin=(0., 0., 0.)):
    directory.mkdir()
    image.save(directory / "map.pgm")
    filename = directory / "map.yaml"
    filename.write_text(yaml.safe_dump(dict(image="map.pgm", resolution=.1, origin=list(origin), negate=0,
                                            occupied_thresh=.65, free_thresh=.196)))
    return Grid.read(filename)


class ResearchMapTest(unittest.TestCase):
    def test_only_byte_identical_aligned_crops_can_identify_the_full_map(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            alpha = Image.fromarray(np.arange(100, dtype=np.uint8).reshape(10, 10))
            full = grid_file(root / "full", alpha)
            rect = alpha.crop((2, 3, 6, 7))
            crop = grid_file(root / "crop", rect, (.2, .3, 0.))
            self.assertEqual(full.verify_parent(crop), [2, 3, 6, 7])
            alter = rect.copy()
            alter.putpixel((2, 2), 255)
            different = grid_file(root / "different", alter, (.2, .3, 0.))
            with self.assertRaisesRegex(ValueError, "pixels do not match"):
                full.verify_parent(different)

    def test_footprint_does_not_accept_unknown_or_outside_cells(self):
        with tempfile.TemporaryDirectory() as folder:
            pixels = Image.new("L", (20, 20), 254)
            pixels.putpixel((9, 10), 205)
            grid = grid_file(Path(folder) / "grid", pixels)
            hull = [(.19, .14), (.19, -.14), (-.19, -.14), (-.19, .14)]
            self.assertTrue(grid.covers_footprint([.5, .5, .2], hull))
            self.assertFalse(grid.covers_footprint([1., 1., .2], hull))
            self.assertFalse(grid.covers_footprint([0., 1., .2], hull))

    def test_wood_projection_is_occupancy_only_and_height_selective(self):
        with tempfile.TemporaryDirectory() as folder:
            pixels = Image.new("L", (20, 20), 254)
            pixels.putpixel((3, 3), 205)
            grid = grid_file(Path(folder) / "grid", pixels)
            vertices = [[.5,.5,.1],[.7,.5,.1],[.6,.7,.2], [1.1,1.1,1.],[1.5,1.1,1.],[1.3,1.4,1.]]
            updated, result = grid.collision_projection(vertices, [[0,1,2], [3,4,5]], [-.1,.3])
            self.assertEqual(Grid.read(grid.path).pixels.tobytes(), pixels.tobytes())
            self.assertEqual(updated.getpixel((3, 3)), 205)
            self.assertEqual(updated.getpixel((13, 8)), 254)
            self.assertEqual(result["selected_faces"], 1)
            self.assertGreater(result["newly_blocked_free_pixels"], 0)
