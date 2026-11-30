import pytest

from .continuous_original_any_fruit import local_sites, taken_model


def row(i,x,z=.7):
    return dict(site=f"background_{i}",socket_pose=[x,0.,z,0.,0.,0.])


def test_cohort_uses_only_the_existing_local_origins():
    candidates = [row(2,.15),row(1,.6),row(3,.85),row(4,.4,1.2),row(5,-.73)]
    assert local_sites(candidates,[0.,0.,0.],"background_1") == ["background_1","background_2","background_5"]
    with pytest.raises(ValueError):
        local_sites(candidates,[0.,0.,0.],"background_3")


def test_physical_selection_follows_contact_and_not_the_reference_identity():
    active = {"apple8":"background_1", "apple9":"background_2"}
    events = [dict(event="established_grip",fruit="unregistered"),
              dict(event="established_grip",fruit="apple9")]
    assert taken_model(events,active) == "apple9"
    assert taken_model(events,active,contact_only=True) is None
    assert taken_model(events+[dict(event="break",fruit="apple9")],active,contact_only=True) == "apple9"
    with pytest.raises(RuntimeError):
        taken_model(events+[dict(event="break",fruit=name) for name in active],active)
