"""Keep an IK branch continuous, then collision-check the complete loaded spline."""

from itertools import product
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from ..parked_scene import FINGERS, JOINTS
from . import orchard_min_turn_carry_probe as hold, orchard_orbit_carry_probe as orbit
from . import orchard_physical_pick as physical


ROTATIONS = ((0.,0.,0.), (0.,0.,-.28), (0.,0.,.28), (.26,0.,0.), (-.26,0.,0.),
             (0.,.26,0.), (0.,-.26,0.), (.16,.16,.16), (-.16,-.16,.16), (.16,-.16,-.16), (-.16,.16,-.16))
CONTINUATION_STEP_RAD = .26
SPLINE_COLLISION_STEP_RAD = .018
MAX_LOADED_FK_ERROR_M = .0025
MAX_LOADED_FK_ERROR_RAD = .025


def layouts(start, finish, shoulder):
    yield "direct", [(finish,1.)]
    for radius, direction in product((.14,.20,.26,.32),(1,-1)):
        yield f"orbit_{radius:.2f}_{direction:+d}", orbit.orbit(start,finish,shoulder,radius,.025,direction)
    for lift in (.05,.115):
        z = max(float(start[2]),float(finish[2]))+lift
        if z>.87:
            continue
        up, down = start.copy(),finish.copy()
        up[2] = down[2] = z
        yield f"lift_{lift:.2f}", [(up,.2),(down,.8),(finish,1.)]


def continue_ik(plant, q_start, p_start, r_start, waypoints, rotvec):
    q, p, phase = q_start.copy(), p_start, 0.
    states, targets, rotations = [q], [p], [r_start]
    travel = np.zeros(len(q))
    for target, alpha in waypoints:
        ticks = max(1,int(np.ceil(max(np.linalg.norm(target-p)/.018,np.linalg.norm(rotvec)*(alpha-phase)/.04))))
        for t in np.linspace(0.,1.,ticks+1)[1:]:
            point = (1.-t)*p+t*target
            relative = ((1.-t)*phase+t*alpha)*rotvec
            rot = Rotation.from_rotvec(relative)*r_start
            solved = plant.solve(point,rot,q)
            step = np.abs(solved-q)
            travel += step
            if step.max()>CONTINUATION_STEP_RAD or travel.max()>orbit.MAX_JOINT_PATH_RAD:
                raise RuntimeError("Reject a branch jump or excessive accumulated loaded joint travel")
            states.append(solved)
            targets.append(point)
            rotations.append(rot)
            q = solved
        p,phase = target,alpha
    return np.asarray(states),np.asarray(targets),rotations,travel


def checked_path(plant, states, points, rotations, collision):
    if len(states)<2 or not collision(states[0]):
        raise RuntimeError("The observed loaded starting state is invalid")
    r0 = rotations[0]
    total, peak_distance, peak_error, maximum, checked = 0.,0.,0.,0.,1
    for i,(a,b) in enumerate(zip(states,states[1:])):
        r = rotations[i]
        delta = (rotations[i+1]*r.inv()).as_rotvec()
        n = max(2,int(np.ceil(np.max(np.abs(b-a))/SPLINE_COLLISION_STEP_RAD)))
        for u in np.linspace(0.,1.,n+1)[1:]:
            joints = a+u*(b-a)
            if not collision(joints):
                raise RuntimeError("The carried fruit or arm intersects the native MoveIt scene")
            measured, angle = plant.pose(joints)
            expected = (1.-u)*points[i]+u*points[i+1]
            expected_rotation = Rotation.from_rotvec(u*delta)*r
            drift = float(np.linalg.norm(measured-expected))
            error = float((angle*expected_rotation.inv()).magnitude())
            if drift>MAX_LOADED_FK_ERROR_M or error>MAX_LOADED_FK_ERROR_RAD:
                raise RuntimeError("The servo spline departs from its certified Cartesian corridor")
            peak_distance,peak_error = max(peak_distance,drift),max(peak_error,error)
            maximum = max(maximum,float((angle*r0.inv()).magnitude()))
            if maximum>hold.MAX_TILT_FROM_CLOSE_RAD:
                raise RuntimeError("The physical wrist orientation exceeds the retained-grip envelope")
            checked += 1
        total += float(np.linalg.norm(delta))
    if total>hold.MAX_WRIST_PATH_RAD:
        raise RuntimeError("The entire loaded motion exceeds the wrist travel envelope")
    return dict(checked_states=checked, cartesian_peak_m=peak_distance, angular_peak_rad=peak_error,
                wrist_travel_rad=total, maximum_wrist_offset_rad=maximum)


def trajectory(states, points, rotations, limits):
    from builtin_interfaces.msg import Duration
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

    secs = [0.]
    for i,(a,b) in enumerate(zip(states,states[1:])):
        length = float(np.linalg.norm(points[i+1]-points[i]))
        turn = float((rotations[i+1]*rotations[i].inv()).magnitude())
        dt = max(.04, 1.5*np.max(np.abs(a-b)/(.75*limits)), 1.5*length/.050, 1.5*turn/.22)
        secs.append(secs[-1]+float(dt))
    points = []
    for state,t in zip(states,secs,strict=True):
        ns = int(round(1.e9*t))
        # Zero end derivatives keep each CubicHermite joint interpolation on the checked segment.
        points.append(JointTrajectoryPoint(positions=state.tolist(),velocities=[0.]*6,
            time_from_start=Duration(sec=ns//1_000_000_000,nanosec=ns%1_000_000_000)))
    return JointTrajectory(joint_names=JOINTS,points=points)


def carry(arm, model, plant, trace):
    from agribot_hil_apple.harvest import world_to_base
    from moveit_msgs.srv import GetStateValidity

    if arm.report.get("harvested") or not arm.parking_engaged or arm.report.get("physical_can") is not False:
        raise RuntimeError("Use a fixed, empty-tray simulator with the actual attached MoveIt object")
    hold.verify_retained(trace,model)
    observed = arm.wait_observation()
    q = np.array([arm.joints[name] for name in JOINTS+FINGERS])
    start,attitude = plant.pose(q[:6])
    joints = {j.attrib["name"]:j for j in ET.parse(Path(arm.scenario).parent/"vehicle.urdf").getroot().findall("joint")}
    rates = np.array([float(joints[name].find("limit").attrib["velocity"]) for name in JOINTS])
    if np.any(rates<=0.) or not np.isfinite(rates).all():
        raise ValueError("Require original finite velocity limits for all six joints")
    shoulder = arm.fk(link="manipulator_link1").position
    center = np.array([shoulder.x,shoulder.y,shoulder.z])
    fruit = physical.same_fruit(observed,model)
    body = np.asarray(fruit["socket_in_world"])+Rotation.from_quat(fruit["orientation_in_world"]).apply([0.,0.,-.032])
    local = attitude.inv().apply(world_to_base(body,observed["base_in_world"])-start)
    feasible, attempts = [],0
    for delta in ROTATIONS:
        r = np.asarray(delta)
        for slot in orbit.SLOTS:
            goal = np.asarray(slot)-(Rotation.from_rotvec(r)*attitude).apply(local)
            for name,way in layouts(start,goal,center):
                attempts+=1
                try:
                    states,points,rotations,travel = continue_ik(plant,q[:6],start,attitude,way,r)
                except (ValueError,RuntimeError):
                    continue
                feasible.append((float(travel.max()),float(travel.sum()),tuple(slot),delta,name,states,points,rotations))
        if len(feasible)>=18:
            break

    def collision(values):
        request = GetStateValidity.Request(robot_state=arm.state([*values,*q[-2:]]),group_name="arm")
        return arm.call("/check_state_validity",GetStateValidity,request,timeout=3.).valid

    failures = []
    for worst,_,slot,delta,name,states,points,rotations in sorted(feasible,key=lambda r:r[:2])[:24]:
        try:
            checked = checked_path(plant,states,points,rotations,collision)
        except RuntimeError as error:
            failures.append(dict(slot=slot,rotation=delta,path=name,reason=str(error)))
            continue
        ready = arm.wait_observation()
        fresh = np.array([arm.joints[k] for k in JOINTS+FINGERS])
        if np.max(np.abs(fresh[:6]-q[:6]))>.005 or np.max(np.abs(fresh[-2:]-q[-2:]))>.00030 or abs(ready["base_speed"])>.02:
            raise RuntimeError("The physically held starting configuration changed during preflight")
        hold.verify_retained(trace,model)
        arm.event("loaded_continuation_checked", model=model, route=name, slot=slot, rotation=delta,
                  candidates=len(feasible), checked_geometry=attempts, max_joint_travel_rad=worst, rejected=failures, **checked)
        arm.execute(trajectory(states,points,rotations,rates))
        hold.verify_retained(trace,model)
        return
    arm.event("loaded_continuation_refused", model=model, geometric_attempts=attempts, geometric_valid=len(feasible), rejects=failures)
    raise RuntimeError("No branch-continuous MoveIt-checked loaded path fits the original tray")
