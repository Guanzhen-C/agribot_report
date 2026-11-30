from .full_orchard_retimed_header_capture import SourceFrames


FRUIT = "harvest_apple_8"


def pad(side):
    return (f"{FRUIT}::fruit::grasp_stem", f"hil_ackermann::manipulator_finger{side}::stem_soft_pad_collision")


def test_joint_sample_waits_until_both_sensors_cover_its_source_time():
    frames = SourceFrames(FRUIT)
    for t in (1_010_000_000, 1_060_000_000):
        frames.add(frames.joints, t, t/1.e9, [0.] * 8)
    frames.add(frames.pads[1], 1_080_000_000, [pad(1)])
    assert not frames.ready_joints(1_000_000_000)
    frames.add(frames.pads[2], 1_012_000_000, [pad(2)])
    assert [r[0] for r in frames.ready_joints(1_000_000_000)] == [1_010_000_000]
    frames.add(frames.pads[2], 1_079_000_000, [pad(2)])
    assert [r[0] for r in frames.ready_joints(1_010_000_000)] == [1_060_000_000]


def test_missing_contact_between_joint_samples_resets_even_when_latest_has_contact():
    frames = SourceFrames(FRUIT)
    for side in (1, 2):
        frames.add(frames.pads[side], 1_011_000_000, [pad(side)])
    frames.add(frames.pads[2], 1_034_000_000, [])
    frames.add(frames.pads[2], 1_049_000_000, [pad(2)])
    frames.add(frames.pads[1], 1_050_000_000, [pad(1)])
    assert frames.bracket(1_010_000_000, 1_052_000_000, 1_000_000_000) == (
        [(1_050_000_000, pad(1)), (1_049_000_000, pad(2))], True)
    assert frames.bracket(1_040_000_000, 1_052_000_000, 1_000_000_000)[1] is False


def test_sensor_association_does_not_use_future_stale_or_duplicate_receipts():
    frames = SourceFrames(FRUIT)
    frames.add(frames.pads[1], 0, [pad(1)])
    frames.add(frames.pads[1], 1_010_000_000, [pad(1)])
    frames.add(frames.pads[1], 1_010_000_000, [])
    frames.add(frames.pads[2], 1_105_000_000, [pad(2)])
    assert frames.rejected_stamps == 2
    assert frames.bracket(1_010_000_000, 1_090_000_000, 1_000_000_000)[0] is None
    assert frames.bracket(1_010_000_000, 1_106_000_000, 1_000_000_000)[0] is None
