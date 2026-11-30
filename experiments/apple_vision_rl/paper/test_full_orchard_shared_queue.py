"""One shared stop cannot absorb a near pose or retry a completed capture."""

import pytest

from .full_orchard_shared_queue import combined_batch,shared_members


def park(arc,x=None):
    return dict(arc_m=arc,pose=[arc if x is None else x,2.,0.],rank=.1)


def row(site,*poses):
    return dict(site=site,tree=1,parks=list(poses))


def passing(p):
    return dict(park=p,state="complete_chain_found",median_forecast=dict(labels=[1]*4),
                perturbations=[dict(labels=[1]*4),dict(labels=[0,None,None,None])])


def test_shared_stop_counts_two_targets_but_preserves_station_spacing():
    shared=[row("one",park(10.)),row("two",park(10.))]
    result=combined_batch(shared,[row("one",park(50.)),row("other",park(17.),park(18.))],[],3)
    assert result==[*shared,row("other",park(18.))]
    with pytest.raises(ValueError,match="identical"):
        combined_batch([shared[0],row("two",park(10.,10.01))],[],[],3)


def test_reopens_only_the_uncollected_member_with_the_matching_arrival_side():
    p=park(10.)
    stop=p|dict(sites=["one","two"])
    proof=dict(results=[dict(site=s,tree=1,passing=[passing(p)]) for s in stop["sites"]])
    complete=dict(site="one",status="captured_full_route",park=p)
    assert [r["site"] for r in shared_members(stop,proof,0,[complete])]==["two"]
    assert not shared_members(stop,proof,1,[])
    earlier=dict(site="two",status="pick_refused",park=p)
    assert not shared_members(stop,proof,0,[complete,earlier])
