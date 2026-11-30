"""Terrain offers cannot replace witnessed stops or drop historical guards."""

import pytest

from .full_orchard_hybrid_queue import fill, terrain_offers


def row(site, *distance):
    return dict(site=site,tree=1,parks=[dict(arc_m=d,pose=[d,2.,0.],rank=.1) for d in distance])


def test_hybrid_inserts_only_terrain_options_spaced_from_every_original_choice():
    lane = [row("lane",10.,13.)]
    terrain = [row("lane",50.),row("close",18.),row("plus",20.,25.)]
    batch = fill(lane,terrain,5)
    assert batch == [lane[0],row("plus",25.)]
    assert fill(lane,terrain,1)==lane


def test_requires_exact_sealed_pose_both_forecasts_and_no_old_refusal():
    orig = dict(site="a",tree=1,atlas_parks=[dict(pose=[.1,2.,0.],arc_m=20.,rank_cost=.1)])
    checked = dict(park=orig["atlas_parks"][0],state="complete_chain_found",median_forecast=dict(labels=[1]*4),
                   perturbations=[dict(labels=[1]*4),dict(labels=[0,None,None,None])])
    report = dict(site="a",tree=1,passing=[checked])
    assert len(terrain_offers([report],{"a":orig},[],0))==1
    assert not terrain_offers([report],{"a":orig},[],1)
    failed = dict(site="a",status="pick_refused",park=checked["park"])
    assert not terrain_offers([report],{"a":orig},[failed],0)
    other = report|dict(passing=[checked|dict(park=checked["park"]|dict(pose=[.15,2.,0.]))])
    with pytest.raises(ValueError,match="sealed parking"):
        terrain_offers([other],{"a":orig},[],0)
