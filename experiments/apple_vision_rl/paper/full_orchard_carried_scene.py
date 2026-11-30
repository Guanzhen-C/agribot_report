"""Reproduce original MoveIt tray proxies from confirmed simulator custody."""

from contextlib import contextmanager
import math
from unittest.mock import patch


DEPOSIT_HEIGHT = .38
FRUIT_RADIUS_M = .035


def tray_slot(index):
    if not 0 <= index < 3:
        raise ValueError("The unchanged tray must have a free slot")
    return [-.06, -.08+.08*index, DEPOSIT_HEIGHT]


def carried_before(mission, harvest, model_for, stamp):
    """The proxy remains at the measured release position even if the free body rolls."""
    accepted = {}
    for row in mission["events"]:
        if row["sim_time"] >= stamp:
            break
        if row["event"] not in ("collection_pick_verified", "collection_simulation_unloaded"):
            continue
        model = row["model"]
        if model_for[row["site"]] != model:
            raise ValueError("The recorded tray contents belong to a different fruit")
        if row["event"] == "collection_pick_verified":
            if model in accepted:
                raise ValueError("Cannot register the same deposited fruit twice")
            accepted[model] = row
        else:
            if model not in accepted:
                raise ValueError("Unloading requires an earlier confirmed deposit")
            del accepted[model]
    cargo = []
    for model, pick in accepted.items():
        position = [e for e in harvest["events"] if e["event"] == "released_fruit_position"
                    and e["model"] == model and e["sim_time"] <= pick["sim_time"]]
        if len(position) != 1:
            raise ValueError("A retained proxy requires exactly one measured release")
        release, = position
        x, y, z = map(float, release["center_in_base"])
        if not (all(map(math.isfinite, (x, y, z))) and -.15<x<.03 and abs(y)<.14 and .22<z<.32):
            raise ValueError("The deposited fruit must have been measured inside the original tray")
        if not any(release["sim_time"] <= e["sim_time"] <= pick["sim_time"]
                   and e["event"] == "fruit_deposited" and e["model"] == model for e in harvest["events"]):
            raise ValueError("A released pose without deposited custody is not an accepted proxy")
        cargo.append(dict(site=pick["site"], model=model, center_in_base=[x, y, z], release_sec=release["sim_time"]))
    return cargo


@contextmanager
def use_tray_proxy(oracle, cargo, slot):
    from moveit_msgs.msg import AttachedCollisionObject, CollisionObject
    import numpy as np
    from shape_msgs.msg import SolidPrimitive

    from . import chain_oracle

    center = tray_slot(slot)
    attached = []
    for item in cargo:
        obj = CollisionObject(id=item["model"], operation=CollisionObject.ADD,
            primitives=[SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[FRUIT_RADIUS_M])],
            primitive_poses=[chain_oracle.pose(item["center_in_base"])])
        obj.header.frame_id = "base_link"
        attached.append(AttachedCollisionObject(link_name="base_link", object=obj, touch_links=["base_link"]))
    apply = oracle.apply

    def same_slot_stow(world=(), attachments=(), acm=None):
        for item in world:
            if item.id == "research_deposited" and item.operation == CollisionObject.ADD:
                item.primitive_poses[0].position.y = center[1]
        return apply(world=world, attachments=attachments, acm=acm)

    if attached:
        apply(attachments=attached)
    try:
        with (patch.object(chain_oracle, "TRAY_DROP_CENTER", np.asarray(center)),
              patch.object(oracle, "apply", same_slot_stow)):
            yield
    finally:
        if attached:
            apply(attachments=[AttachedCollisionObject(link_name="base_link", object=chain_oracle.mark_remove(c["model"]))
                               for c in cargo])
