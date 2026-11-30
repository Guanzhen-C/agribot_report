"""Keep off-lane proposals tied to the original route and one common approach."""

import math

import numpy as np
import pytest

from .full_orchard_offlane_recovery import common_chain, route_offset


def test_route_support_must_match_registered_arc_and_heading():
    samples = np.array([[2.,1.,1.,0.],[3.,2.,1.,0.],[23.,2.,2.,math.pi],[24.,1.,2.,math.pi]])
    assert route_offset(samples,2.5,[2.,2.,0.]) == pytest.approx(1.)
    assert math.isinf(route_offset(samples,2.5,[2.,2.,math.pi]))
    assert route_offset(samples,23.,[2.,2.,-math.pi]) == pytest.approx(0.)


def fake_check(choices):
    class Oracle:
        def check(self,az,el):
            ok = (az,el) in choices.get(self.pose,())
            return dict(labels=[1]*4 if ok else [0,None,None,None])

    oracle = Oracle()

    def setup(site,pose):
        assert site == "original"
        oracle.pose = pose

    return oracle,setup


def park():
    return dict(models=["nominal","expected","short","long"],old_native_angle=[0.,-.2],route_offset_m=.6)


def test_second_angle_can_pass_when_the_earlier_one_fails_expected_pose():
    older,alternate = (0.,-.2),(-.15,-.2)
    oracle,setup = fake_check(dict(nominal=[older,alternate],expected=[alternate],short=[alternate]))
    result = common_chain(oracle,setup,"original",park(),0,2)
    assert result["state"] == "complete_chain_found"
    assert result["angle"] == alternate
    assert result["perturbations"][0]["labels"] == [1]*4
    assert result["perturbations"][1]["labels"] is None
    assert result["checked"][0]["expected"]["labels"][0] == 0


def test_never_mix_successful_but_incompatible_angles_between_poses():
    older,alternate = (0.,-.2),(-.15,-.2)
    oracle,setup = fake_check(dict(nominal=[older],expected=[older],short=[alternate]))
    result = common_chain(oracle,setup,"original",park(),0,2)
    assert result["state"] == "unresolved_common_approach"
    assert result["perturbations_passing"] == 0
