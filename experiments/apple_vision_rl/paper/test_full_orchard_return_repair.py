from .full_orchard_return_repair import qualify_with_return
from .full_orchard_selective_ingress import qualify_legs


def test_failed_last_stop_keeps_earlier_work_and_every_mandatory_waypoint():
    coords=[[1,0,0],[2,0,0],[3,0,0]]
    entries=[dict(passes=[1],harvest=dict(pose=[1.3,0,0],sites=["a"])),
             dict(passes=[2],harvest=dict(pose=[2.3,0,0],sites=["b"])),dict(passes=[3],harvest=None)]
    spec=dict(fixed_waypoints=coords,start=[0,0,0],legs=entries)
    def stop(start,row):
        return row,[dict(start=start,accepted=True)]

    def finish(start,goals):
        return dict(start=start,goals=goals,native=dict(accepted=start!=[2.3,0,0]))

    legs, choices, checked, history = qualify_with_return(spec,stop,finish,qualify_legs)
    assert [i for row in legs for i in row["passes"]] == [1,2,3]
    assert [c["sites"] for c in choices if c["admitted"]] == [["a"]]
    assert len(history)==1 and history[0]["deferred"]==["b"]
    assert checked["start"]==[1.3,0,0] and checked["goals"]==coords[1:]


def test_return_repair_cannot_invent_a_valid_route_after_all_stations_fail():
    spec=dict(fixed_waypoints=[[1,0,0],[2,0,0]],start=[0,0,0],legs=[
        dict(passes=[1],harvest=dict(pose=[1.1,0,0],sites=["a"])),dict(passes=[2],harvest=None)])
    legs, candidates, _, history = qualify_with_return(spec,lambda _,row:(row,[]),
        lambda *_:dict(native=dict(accepted=False)),qualify_legs)
    assert legs is None and len(history)==1 and not any(x["admitted"] for x in candidates)
