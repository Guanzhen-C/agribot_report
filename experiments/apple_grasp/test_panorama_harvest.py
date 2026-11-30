"""Check the geometry handoff and prevent the selector from inventing targets."""

import json

import numpy as np
import pytest

from panorama_harvest import Sighting, motion_track, spots
from panorama_selector import check_side, parse_choice


def test_red_fruit_detection_returns_pixel_centroid():
    image = np.zeros((90, 120, 3), np.uint8)
    y, x = np.ogrid[:90, :120]
    image[(x-61)**2 + (y-44)**2 < 9**2] = [120, 27, 12]
    (fruit,) = list(spots(image))
    assert fruit[0] == (61., 44.)


def test_saturated_fruit_is_detected_when_red_bark_touches_it():
    image = np.zeros((90, 120, 3), np.uint8)
    image[42:48, :65] = [90, 48, 40]
    y, x = np.ogrid[:90, :120]
    image[(x-65)**2 + (y-45)**2 < 10**2] = [247, 41, 54]
    (fruit,) = list(spots(image))
    assert fruit[0] == (65., 45.)


def test_parking_target_requires_motion_parallax():
    apple = np.array([.70, -.20, .60])

    def observed(stamp, x, moving):
        origin = np.array([x, 0., .95])
        ray = apple-origin
        distance = np.linalg.norm(ray)
        return Sighting(stamp, "front", (61., 44.), 220, origin, ray/distance, distance, moving)

    final = observed(8, 0., False)
    history = [observed(i, x, True) for i, x in enumerate((-.12, -.22, -.34, -.46), 1)]
    center, support, _ = motion_track(final, history)
    np.testing.assert_allclose(center, apple)
    assert support == 4
    assert motion_track(final, [observed(i, 0., False) for i in range(1, 8)]) is None
    assert motion_track(final, history[:1]) is None


@pytest.mark.parametrize("value", [0, 3, True, "1"])
def test_deepseek_selection_cannot_add_a_target(value):
    candidates = [{"id": 1}, {"id": 2}]

    def response(argument):
        function = {"name": "select_apple", "arguments": argument}
        return {"choices": [{"message": {"tool_calls": [{"function": function}]}}]}

    assert parse_choice(response('{"target_id":1}'), candidates) == 1
    with pytest.raises(ValueError, match="apple|valid selection"):
        parse_choice(response(json.dumps({"target_id": value})), candidates)


def test_side_instruction_rejects_the_other_panoramic_apple():
    candidates = [dict(id=1, sector="front", center_in_base_m=[.395, -.21, .667]),
                  dict(id=2, sector="front", center_in_base_m=[.468, -.111, .68]),
                  dict(id=3, sector="rear", center_in_base_m=[-.35, -.4, .68])]
    check_side("选择前方画面中更靠右侧的苹果", candidates, 1)
    check_side("选择前方画面中更靠左侧的苹果", candidates, 2)
    with pytest.raises(ValueError, match="left/right position"):
        check_side("选择前方画面中更靠右侧的苹果", candidates, 2)
