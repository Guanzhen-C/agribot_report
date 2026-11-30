import pytest

from .full_orchard_batch_receipt import UNLOAD_MODE, custody


def test_custody_closes_each_capture_and_counts_no_unsuccessful_apple():
    a = dict(model="a", site="original_a")
    b = dict(model="b", site="original_b")
    unload = a | dict(mode=UNLOAD_MODE, inside_tray=True)
    terminal = dict(captures=[a, b], unloads=[unload])
    actual = dict(unloads=[unload], final_cargo=[b | dict(inside_tray=True)], events=[
        row | dict(event="collection_pick_verified", sim_time=10.) for row in (a, b)] + [
        unload | dict(event="collection_simulation_unloaded", sim_time=11.)])
    assert custody(terminal, actual) == dict(picks=["original_a", "original_b"], audited_unloads=["original_a"],
                                           retained_at_end=["original_b"])
    with pytest.raises(ValueError, match="custody"):
        custody(terminal, actual | {"final_cargo": []})
    actual["events"][-1]["sim_time"] = 9.
    with pytest.raises(ValueError, match="pre-unload"):
        custody(terminal, actual)
