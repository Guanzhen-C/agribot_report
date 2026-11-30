import json
import math
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from .orchard_branch_view_capture import BRANCH, N_SIDES, branch_mesh, install
from .orchard_branch_view_design import cylinder_hits, physical_clearance, wrist
from .orchard_branch_view_evidence import optical_hit, verify_private_scene
from .orchard_depth_parallax_policy import foreground, predicted_block, project
from .orchard_direct_canonical_return import validate as direct_validate
from .orchard_oblique_views import CAMERA_RESERVE_S as OBSERVATION_RESERVE, destinations
from .orchard_same_pose_branch_evidence import contrast_for_case, shapes
from .orchard_same_pose_branch_probe import PROBE, probe_reason, stash_fixtures
from .orchard_stem_evidence_transport import recovered, target_audit


class BranchViewTests(unittest.TestCase):
    fixture = dict(pose=[.1,.0,.0,0.,0.,0.,1.],length_m=.044,radius_m=.0045)

    def test_finite_cylinder_side_and_caps(self):
        eye = np.array([0.,0.,0.])
        targets = np.array([[.2,0,0],[.2,.04,0],[.045,0,0],[.2,0,.11]])
        p = np.asarray(self.fixture["pose"])
        hit = cylinder_hits(eye,targets,p[None,:3],np.array([[0,0,1.]]),
                           np.array([.0045]),np.array([.022]))
        np.testing.assert_array_equal(hit[0],[True,False,False,False])
        depth = optical_hit(eye,np.array([[1.,0,0],[1.,.2,0]]),self.fixture)
        self.assertAlmostEqual(depth[0],.0955)
        self.assertTrue(math.isinf(depth[1]))
        cap = optical_hit(np.array([.1,0,.1]),np.array([[0.,0.,-1.]]),self.fixture)
        self.assertAlmostEqual(cap[0],.078)

    def test_clearance_accounts_for_whole_fixture_length(self):
        p = np.array([0.,0.,0.,0.,0.,0.,1.])
        dist = physical_clearance(p,{"stay":p},np.array([[-.040,0.,0.],[-.040,0.,0.]]),
                                  np.array([[0.,0.,1.],[1.,0.,0.]]),
                                  np.array([.0045,.0045]),np.array([.022,.022]))
        np.testing.assert_allclose(dist,[.0355,.0135],atol=1e-9)

    def test_mesh_is_circumscribed_and_closed(self):
        xyz,triangles = branch_mesh(self.fixture)
        self.assertEqual((len(xyz),len(triangles)),(2*N_SIDES+2,4*N_SIDES))
        semi = np.linalg.norm((xyz[0]+xyz[1])[:2]/2-np.array([.1,0]))
        self.assertAlmostEqual(semi,.0045)
        e = {}
        for tri in triangles:
            for a,b in zip(tri,np.roll(tri,-1)):
                k = tuple(sorted((a,b)))
                e[k] = e.get(k,0)+1
        self.assertEqual(set(e.values()),{2})

    def test_records_scene_mesh_and_collider_not_just_visual(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/"rdk").mkdir()
            world = root/"world.sdf"
            world.write_text("<sdf><world name='private'/></sdf>")
            env = root/"rdk/arm_environment.json"
            env.write_text(json.dumps(dict(vertices_in_world=[[0,0,0]],triangles=[])))
            task = dict(id="p",tree=10,profile="plus",fixture=self.fixture)
            install(root,task)
            signed = {}
            verify_private_scene(root,task,signed)
            self.assertIn(str(env),signed)
            model, = ET.parse(world).findall(f"world/model[@name='{BRANCH}']")
            self.assertIsNotNone(model.find("link/collision/geometry/cylinder"))

    def test_assay_never_confuses_ordinary_output_with_native_error(self):
        self.assertEqual(probe_reason("ADVANCE",.42),PROBE)
        self.assertEqual(probe_reason("CLOSE",.42),"premature_close")

    def test_stash_declares_identical_render_and_collision_shapes(self):
        with tempfile.TemporaryDirectory() as d:
            world = Path(d)/"world.sdf"
            world.write_text("<sdf><world name='private'/></sdf>")
            stash_fixtures(world)
            shapes(world)

    def test_optical_gain_is_not_vla_recovery(self):
        p = [0.,0.,0.,0.,0.,0.,1.]
        controls = dict(stay=[dict(observed_fraction=.8)],retreat=[dict(observed_fraction=.7)])
        a,b = (dict(profile=s,tree=3,context=dict(advance_m=.016),outcomes={},
                    initial_depth=dict(observed_fraction=.85,view_tcp=p),
                    view_depth=controls|{"aimed_"+s:[dict(observed_fraction=.1)],
                                         "aimed_"+o:[dict(observed_fraction=.75)]})
               for s,o in (("minus","plus"),("plus","minus")))
        clear = dict(profile="clear",tree=3,context=dict(advance_m=.016),outcomes={},
                     initial_depth=dict(observed_fraction=0.,view_tcp=p))
        result, = contrast_for_case([a,b,clear])
        self.assertTrue(result["two_sided_optical_switch"])
        self.assertFalse(result["matched_side_switch"])
        self.assertFalse(any(result["extra_over_fixed"].values()))

    def test_foreground_roundtrip_uses_camera_axis_depth(self):
        pose = np.array([0.,0.,0.,0.,0.,0.,1.])
        eye,rot = wrist(pose)
        anchor = eye+rot.apply([.15,0.,0.])
        depth = np.full((480,640),.5,dtype=np.float32)
        depth[236:241,315:320] = .060
        cloud = foreground(depth,pose,anchor)
        self.assertEqual(len(cloud),25)
        xy,z = project(cloud,eye,rot,depth.shape)
        np.testing.assert_allclose(z,.060,atol=1e-8)
        self.assertEqual({tuple(x) for x in np.rint(xy).astype(int)},{
                         (c,r) for c in range(315,320) for r in range(236,241)})

    def test_only_current_foreground_can_block_a_predicted_ray(self):
        pose = np.array([0.,0.,0.,0.,0.,0.,1.])
        eye,rot = wrist(pose)
        stem = (eye+rot.apply([.15,0.,0.]))[None,:]
        hand = (eye+rot.apply([.070,0.,0.]))[None,:]
        opposite = pose.copy()
        opposite[:3] += rot.apply([0.,-.012,0.])
        self.assertEqual(predicted_block(hand,stem,pose,(480,640)),1.)
        self.assertEqual(predicted_block(hand,stem,opposite,(480,640)),0.)
        farther = (eye+rot.apply([.2,0.,0.]))[None,:]
        self.assertEqual(predicted_block(farther,stem,pose,(480,640)),0.)

    def test_stem_transport_rejects_background_and_same_pixel_wrong_depth(self):
        queries = np.array([[128.,200.],[160.,200.],[192.,200.]])
        source = np.array([[127.,200.],[160.,200.],[196.,200.]])
        result = recovered(queries,np.full(3,.14),source,np.array([.141,.071,.14]))
        np.testing.assert_array_equal(result,[True,False,False])

    def test_reference_must_show_visible_surface_and_masked_view_physical_foreground(self):
        pose = np.array([0.,0.,0.,0.,0.,0.,1.])
        eye,rot = wrist(pose)
        point = (eye+rot.apply([.14,0.,0.]))[None,:]
        clean = np.zeros((480,640))
        blocked = clean.copy()
        clean[240,320],blocked[240,320] = .139,.07
        good,d = target_audit((pose,pose,clean),(pose,pose,blocked),point)
        self.assertEqual(len(good),1)
        self.assertEqual(d[0],.139)
        blocked[240,320] = .14
        self.assertEqual(len(target_audit((pose,pose,clean),(pose,pose,blocked),point)[0]),0)

    def test_direct_return_cannot_reuse_the_stressed_pose(self):
        canonical = [0.,0.,0.,0.,0.,0.,1.]
        shifted = [0.,0.,.029,0.,0.,0.,1.]
        goal = destinations(np.array(shifted))["retreat"]
        events = [
            dict(event="phase_challenge_position",initial=canonical,present_ns=99_000_000),
            dict(event="oblique_gate_trigger",option="retreat",action="CLOSE",reason="premature_close",margin=.8,
                 wrist_ns=100_000_000,canonical=canonical,origin=shifted,body=canonical),
            dict(event="oblique_gate_plan",goal=goal,return_goal=canonical,planned_motion_s=2.,
                 reserve_s=2.+OBSERVATION_RESERVE,decision_ns=150_000_000,elapsed_wall_ns=80_000_000),
            dict(event="phase_gate_motion",leg="out",target=goal,actual=goal,from_ns=200_000_000,to_ns=600_000_000),
            dict(event="phase_gate_motion",leg="return",target=shifted,actual=shifted,
                 from_ns=900_000_000,to_ns=1_200_000_000),
        ]
        with self.assertRaisesRegex(ValueError,"did not end directly"):
            direct_validate(events,dict(role="retreat"),{}, {})


if __name__=="__main__":
    unittest.main()
