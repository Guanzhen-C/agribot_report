"""Ground-based hypotheses still follow the original direction and witnessed car geometry."""

import math

import numpy as np
import pytest

from .full_orchard_ground_parks import calibrate, directed_parks, predicted_states, route_station
from .terrain_replay import HeightMesh


def test_route_station_matches_direction_without_exceeding_detour():
    samples=np.array([[3.,1.,1.,0.],[9.,1.,3.,-3.12]])
    assert route_station([.08,.8],[0,1],samples,3.10,1.2)==(9.,.8)
    assert route_station([.08,.8],[0,1],samples,3.10,.6) is None
    assert route_station([.08,.8],[0,1],samples,.9,1.2) is None


def test_generated_parks_face_the_fruit_from_both_directions():
    stations=directed_parks([12.,17.,1.])
    directed=np.column_stack((np.cos(stations[:,2]),np.sin(stations[:,2])))
    along=np.sum((np.array([12.,17.])-stations[:,:2])*directed,axis=1)
    assert len(stations)==450 and min(along)==pytest.approx(.14)
    assert max(along)==pytest.approx(.66)
    assert any(directed[:,0]<0.) and any(directed[:,0]>0.)


def test_calibration_excludes_entire_drive_during_heldout_ground_forecast():
    ground=HeightMesh.make([[-20,-20,0],[20,-20,0],[20,20,0],[-20,20,0]],[[0,1,2],[0,2,3]])
    offsets=np.array([[.40,.20],[.40,-.20],[-.40,.20],[-.40,-.20]])
    records=[]
    for run in ("a","b","c"):
        for x in (1.,2.,3.,4.):
            records.append(dict(run=run,request=[x,5.,0.],base=[x-.08,5.,.126,0.,0.,0.,1.]))
    median,peak,held=calibrate(ground,offsets,.125,records)
    assert median.tolist()==pytest.approx([-.08,0.,.001,0.,0.,0.])
    assert peak.tolist()==pytest.approx([0.]*6,abs=1e-9) and len(held)==12
    nominal,arrived,variants=predicted_states(ground,offsets,.125,[1.,5.,math.pi],median)
    assert nominal[:3]==pytest.approx([1.,5.,.126])
    assert arrived[:3]==pytest.approx([1.08,5.,.126])
    assert variants[0][0]==pytest.approx(1.075)
