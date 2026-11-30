"""Offset compensation must preserve the signed, ordered route neighbourhood."""

import math

import numpy as np
import pytest

from .full_orchard_clearance_retarget import ANCHOR_MARGIN_M,MAX_SHIFT_M,compensated_request,neighbourhood,project


def pose(x,y,yaw):
    return [x,y,.08,0.,0.,math.sin(yaw/2),math.cos(yaw/2)]


def test_inverts_body_relative_position_and_yaw_offsets():
    residual=[-.085,.032,0.,0.,0.,-.034]
    command=compensated_request(pose(8.,3.,math.pi/2-.034),residual)
    assert command==pytest.approx([8.032,3.085,math.pi/2])


def test_only_poses_from_successful_perturbations_can_seed_recovery():
    nominal=pose(8.,3.,0.)
    good=pose(7.93,3.,0.)
    bad=pose(8.07,3.,0.)
    proof=dict(park=dict(pose=[8.,3.,0.]),estimated_base=nominal,perturbations=[
        dict(labels=[1]*4,base=good),dict(labels=[1,0,None,None],base=bad)])
    result=list(neighbourhood(proof,[-.08,0.,0.,0.,0.,0.]))
    assert {tuple(base) for _,_,base in result}=={tuple(nominal),tuple(good)}
    assert all(math.dist([8.,3.],p[:2])<=MAX_SHIFT_M for _,p,_ in result)


def test_projection_preserves_route_branch_and_anchor_distance():
    sample=np.array([[4.,1.,1.,0.],[6.,2.,1.,0.],[9.,3.,1.,0.],[30.,3.,1.,math.pi]])
    assert project(sample,8.5,[3.,1.,0.],[6.])==(9.,0.)
    assert project(sample,6.,[2.,1.,0.],[6.]) is None
    assert project(sample,8.5,[3.,1.,math.pi],[6.]) is None
    assert ANCHOR_MARGIN_M>1.6
