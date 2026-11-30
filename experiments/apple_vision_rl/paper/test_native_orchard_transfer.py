import xml.etree.ElementTree as ET

import pytest

from . import native_orchard_transfer as study


ORCHARD = '<model name="tree"><pose>2 3 0 0 0 0</pose></model><include><uri>model://sun</uri></include>'


def parse(models):
    return ET.fromstring(f'<world>{models}</world>')


def test_clone_allows_one_drive_model_but_not_extra_vegetation():
    source = study.originals(parse(ORCHARD))
    assert len(source) == 2
    actual = parse(ORCHARD+'<model name="hil_ackermann"/>')
    assert study.originals(actual,"hil_ackermann") == source
    actual.append(ET.fromstring('<model name="drawn_tree"/>'))
    assert study.originals(actual,"hil_ackermann") != source


def test_tree_pose_and_existing_fruit_are_material_to_original_scene():
    fruit = '<model name="harvest_apple_7"><pose>8 6 .5 0 0 0</pose></model>'
    source = study.originals(parse(ORCHARD+fruit))
    assert study.originals(parse(ORCHARD.replace("2 3 0","2 4 0")+fruit)) != source
    assert study.originals(parse(ORCHARD+fruit.replace("8 6 .5","8 7 .5"))) != source


def test_original_scene_rejects_substituted_route(tmp_path):
    first = tmp_path / "rdk"
    first.mkdir()
    study.save(first / "mission.json",dict(source_scenario="orchard",source_world=study.WORLD,
               source_map=study.SOURCE_MAP,route_sequence=[1,2,4]))
    with pytest.raises(ValueError,match="existing software apple orchard"):
        study.source_manifest(tmp_path)
