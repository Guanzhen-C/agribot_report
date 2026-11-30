"""Learn native joint-space motion and expose its exact seven-channel TCP trajectory."""

import math
import xml.etree.ElementTree as ET

import numpy as np

from .continuous_chunk import HORIZON, MAX_GAP_M, MAX_STEP_M, MAX_STEP_RAD, PERIOD_NS
from .continuous_chunk import pose_array, relative_actions, safe_actions
from .continuous_time_scaling import RATE_FRACTION
from .parked_scene import JOINTS, MountedArm


SCHEMA = "lite6-bounded-native-joint-flow-to-tcp-v1"
DT_SECONDS = PERIOD_NS/1.e9
JOINT_TOLERANCE = 1.e-6


class NativeChunk:
    def __init__(self,urdf):
        root = ET.parse(urdf).getroot()
        self.arm = MountedArm(root)
        nodes = {j.get("name"):j for j in root.findall("joint")}
        speed = np.asarray([float(nodes[n].find("limit").get("velocity")) for n in JOINTS])
        self.rate_step = RATE_FRACTION*speed*DT_SECONDS/1.5
        if not np.isfinite(self.rate_step).all() or np.any(self.rate_step<=0.):
            raise ValueError("Expected a mounted Lite6 with actual finite URDF limits")

    def positions(self,q):
        q = np.asarray(q,dtype=np.float64)
        if (q.shape[-1:]!=(6,) or not np.isfinite(q).all() or
                np.any(q<self.arm.lower-JOINT_TOLERANCE) or np.any(q>self.arm.upper+JOINT_TOLERANCE)):
            raise ValueError("Joint state is outside the installed physical arm limits")
        return np.clip(q,self.arm.lower,self.arm.upper)

    def sides(self,q):
        return np.minimum(self.rate_step,q-self.arm.lower),np.minimum(self.rate_step,self.arm.upper-q)

    def encode(self,actual,samples):
        samples = np.asarray(samples,dtype=np.float64)
        if (samples.shape!=(HORIZON,8) or not np.isfinite(samples).all() or
                np.any(np.abs(samples[:,6]-samples[:,7])>1.e-7) or
                np.any(samples[:,6:] < -1.e-7) or np.any(samples[:,6:] > MAX_GAP_M/2.+1.e-7)):
            raise ValueError("Require physical six motor targets and the original symmetric jaw commands")
        q = self.positions(samples[:,:6])
        prev = np.vstack([self.positions(actual),q[:-1]])
        low,high = self.sides(prev)
        d = q-prev
        magnitude = np.where(d>=0.,high,low)
        if np.any(np.abs(d)>magnitude+1.e-7):
            raise ValueError("Recorded action does not fit the native per-tick joint rate contract")
        scaled = np.divide(d,magnitude,out=np.zeros_like(d),where=magnitude>0.)
        jaws = 2.*np.clip(samples[:,6:].sum(axis=1)/MAX_GAP_M,0.,1.)-1.
        return np.column_stack((np.clip(scaled,-1.,1.),jaws)).astype(np.float32)

    def decode(self,packet,forecast):
        packet = np.asarray(packet,dtype=np.float64)
        action = np.asarray(forecast,dtype=np.float64)
        if packet.shape!=(14,) or action.shape!=(HORIZON,7) or not np.isfinite(action).all():
            raise ValueError("Expected one measured frame and sixteen modeled seven-channel steps")
        anchor = pose_array(packet[:8])
        q = self.positions(packet[8:])
        p,r = self.arm.pose(q)
        if (np.linalg.norm(p-anchor[:3])>1.e-6 or
                abs(float(np.dot(r.as_quat(),anchor[3:7]))) < 1.-1.e-8):
            raise ValueError("The registered native feedback and TCP anchor disagree")
        targets,joints,scaled_steps = [],[],0
        for row in np.clip(action,-1.,1.):
            low,high = self.sides(q)
            d = row[:6]*np.where(row[:6]>=0.,high,low)
            # Exact FK bounds the public TCP increment without a new goal or external IK.
            fraction = 1.
            for _ in range(12):
                next_q = self.positions(q+fraction*d)
                p2,r2 = self.arm.pose(next_q)
                if (math.dist(p,p2)<=MAX_STEP_M*(1.-1.e-7) and
                        (r2*r.inv()).magnitude()<=MAX_STEP_RAD*(1.-1.e-7)):
                    break
                fraction *= .5
            else:
                raise RuntimeError("The native forecast cannot fit the fixed action envelope")
            scaled_steps += int(fraction!=1.)
            q,p,r = next_q,p2,r2
            jaw = (row[6]+1.)*.5*MAX_GAP_M
            joints.append(q)
            targets.append([*p,*r.as_quat(),jaw])
        return safe_actions(relative_actions(anchor,np.asarray(targets))),np.asarray(joints),scaled_steps
