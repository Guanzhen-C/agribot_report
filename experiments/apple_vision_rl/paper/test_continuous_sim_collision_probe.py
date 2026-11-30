from types import SimpleNamespace as Record

import pytest

from experiments.apple_vision_rl.paper.continuous_sim_collision_probe import (
    CollisionChecks, ENFORCE, OBSERVE_ONLY, SERVICE, private_simulator,
)


CONTACT = Record(contact_body_1="manipulator_link5", contact_body_2="orchard_branches", depth=.006,
                 body_type_1=0, body_type_2=1)
REQUEST = Record(robot_state=Record(joint_state=Record(position=[0.] * 8)))


@pytest.mark.parametrize("mode, contacts, constraints, allowed", [
    (ENFORCE, [CONTACT], [], False),
    (OBSERVE_ONLY, [CONTACT], [], True),
    (OBSERVE_ONLY, [], [], False),
    (OBSERVE_ONLY, [CONTACT], [Record(result=False)], False),
])
def test_only_confirmed_collision_vetoes_in_the_opt_in_run_are_skipped(mode, contacts, constraints, allowed):
    raw = Record(valid=False, contacts=contacts, constraint_result=constraints)
    guarded = []
    observer = CollisionChecks(lambda *args, **kwargs: raw, lambda: guarded.append(True), mode)
    result = observer(SERVICE, None, REQUEST)
    assert guarded == [True] and observer.queried == 1
    assert result.valid is allowed
    assert raw.valid is False
    assert observer.invalid[0]["collision_veto_skipped"] is allowed
    if contacts:
        assert observer.invalid[0]["contact_pairs"][0]["body_2"] == "orchard_branches"


def test_unrelated_calls_are_unmodified_and_native_service_errors_are_not_masked():
    def call(service, kind, request, timeout=20.):
        if service == SERVICE:
            raise TimeoutError(service)
        return timeout

    def guard():
        return None

    observer = CollisionChecks(call, guard, OBSERVE_ONLY)
    assert observer("/unpause_physics", None, None, timeout=4.) == 4.
    with pytest.raises(TimeoutError):
        observer(SERVICE, None, REQUEST)
    assert observer.queried == 0 and not observer.invalid


def test_diagnostic_fails_closed_outside_the_parked_localhost_simulator(monkeypatch):
    monkeypatch.setenv("ROS_DOMAIN_ID", "97")
    monkeypatch.setenv("ROS_LOCALHOST_ONLY", "1")
    monkeypatch.delenv("ROS_DISCOVERY_SERVER", raising=False)
    arm = Record(report={"physical_can": False}, parking_engaged=True, get_parameter=lambda _: Record(value=True))
    private_simulator(arm)
    arm.report["physical_can"] = True
    with pytest.raises(RuntimeError, match="parked simulated arm"):
        private_simulator(arm)
    monkeypatch.setenv("ROS_LOCALHOST_ONLY", "0")
    with pytest.raises(RuntimeError, match="private localhost"):
        private_simulator()
