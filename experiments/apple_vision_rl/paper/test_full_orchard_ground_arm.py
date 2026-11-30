"""Terrain estimates may nominate a full-chain plan, never actual contact."""

from . import full_orchard_ground_arm as ground


class Oracle:
    def __init__(self, labels):
        self.labels = iter(labels)
        self.calls = []

    def check(self, *angle):
        self.calls.append(angle)
        return dict(labels=next(self.labels))


def test_same_native_grasp_has_to_work_at_both_predicted_arrivals(monkeypatch):
    monkeypatch.setattr(ground, "qualify", lambda *_: dict(state="complete_chain_found",angle=[.3,-.2]))
    park=dict(models=[[0],[1],[2],[3]],route_offset_m=1.1)
    configs=[]
    oracle=Oracle([[1]*4,[1]*4])
    valid=ground.inspect_park(oracle,lambda s,p:configs.append((s,p)),"site",park,0,12)
    assert [base for _,base in configs]==[[0],[1],[2]]
    assert oracle.calls==[(.3,-.2),(.3,-.2)]
    assert valid["state"]=="complete_chain_found" and valid["perturbations_passing"]==1
    assert valid["perturbations"][1]["labels"] is None
    bad=ground.inspect_park(Oracle([[1,1,0,1],[1]*4]),lambda *_:None,"site",park,0,12)
    assert bad["state"]=="unresolved_at_expected_ground_pose"
