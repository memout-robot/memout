"""Geometric rod/receptacle/contact regressions; no benchmark state fixtures."""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from robomem.code_controller import skills
from test_verified_skills import KinematicRobot


def plane_scene():
    return {"front_rgb": np.full((100,100,3), [180,90,20], dtype=np.uint8),
            "front_depth": np.full((100,100), 1000, dtype=np.uint16),
            "front_intrinsic": np.array([[500.,0,50],[0,500.,50],[0,0,1]]),
            "front_extrinsic": np.column_stack((np.eye(3), [0,0,1]))}


class ContactGeometryTests(unittest.TestCase):
    def test_two_colored_rod_returns_measured_axis_and_both_end_centers(self):
        self.assertTrue(hasattr(skills, "rod_candidates"), "rod geometry is missing")
        o = plane_scene()
        o["front_depth"][47:53,30:70] = 1020
        o["front_rgb"][47:53,30:50] = [10,30,210]
        o["front_rgb"][47:53,50:70] = [230,210,20]
        rods = skills.rod_candidates(o)
        self.assertEqual(len(rods), 1)
        self.assertAlmostEqual(rods[0]["length"], 0.07956, delta=0.005)
        self.assertEqual(len(rods[0]["ends"]), 2)
        self.assertGreater(abs(rods[0]["axis"][0]), 0.98)

    def test_box_top_fit_reports_four_public_metric_faces(self):
        self.assertTrue(hasattr(skills, "box_candidates"), "box geometry is missing")
        o = plane_scene()
        o["front_depth"][35:65,30:70] = 1080
        o["front_rgb"][35:65,30:70] = [220,190,120]
        boxes = skills.box_candidates(o)
        self.assertEqual(len(boxes), 1)
        self.assertAlmostEqual(boxes[0]["top"], 0.08, places=5)
        self.assertEqual(len(boxes[0]["faces"]), 4)
        self.assertLess(np.linalg.norm(boxes[0]["center"]), 0.005)

    def test_contact_advance_reports_blockage_instead_of_claiming_arrival(self):
        self.assertTrue(hasattr(skills, "advance_contact"), "contact advance is missing")
        class Wall(KinematicRobot):
            def step_pose(self, position, rpy, gripper=1):
                super().step_pose(position, rpy, gripper)
                self.position[0] = min(self.position[0], 0.03)
                return self.observe()
        s = skills.Skills(Wall())
        result = skills.advance_contact(s, [0.10,0,0])
        self.assertTrue(result["blocked"])
        self.assertFalse(result["goal_reached"])
        self.assertFalse(result["effect_verified"])
        self.assertAlmostEqual(result["achieved"], 0.03, places=3)

    def test_insert_interface_requires_explicit_entry_and_visual_confirmation(self):
        self.assertTrue(hasattr(skills, "insert_rod"), "reusable insertion is missing")
        rod = {"axis":[1.,0], "position":[0.,0.,0.01], "top":0.02,
               "ends":[{"position":[-0.03,0,0.01],"projection":-0.05,"sign":-1},
                       {"position":[0.03,0,0.01],"projection":0.05,"sign":1}]}
        s = skills.Skills(KinematicRobot())
        result = skills.insert_rod(s,rod,0,[0.,0.,0.04],[0.,1.],
                                   confirmation=lambda o: True)
        self.assertTrue(result["effect_verified"])
        self.assertTrue(result["attempts"])

    def test_arc_waypoints_and_path_following_keep_metric_geometry(self):
        self.assertTrue(hasattr(skills, "arc_waypoints"), "arc geometry is missing")
        points=skills.arc_waypoints([0,0,0.2],0.1,0,np.pi/2)
        np.testing.assert_allclose(points[0],[0.1,0,0.2],atol=1e-9)
        np.testing.assert_allclose(points[-1],[0,0.1,0.2],atol=1e-9)
        np.testing.assert_allclose(np.linalg.norm(points[:,:2],axis=1),0.1,atol=1e-9)
        self.assertTrue(hasattr(skills, "trace_path"), "path following is missing")
        s=skills.Skills(KinematicRobot())
        result=skills.trace_path(s,points)
        self.assertEqual(result["waypoints_reached"],len(points))
        self.assertLess(np.linalg.norm(s.obs["eef"][:3]-points[-1]),0.007)

    def test_metric_components_split_image_neighbors_at_different_depths(self):
        self.assertTrue(hasattr(skills,"metric_components"),"metric RGB-D proposals are missing")
        o=plane_scene()
        angle=np.deg2rad(80)
        rotation=np.array([[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]])
        o["front_extrinsic"]=np.column_stack((rotation,[0,0,1]))
        mask=np.zeros((100,100),dtype=bool)
        mask[45:55,30:70]=True
        o["front_rgb"][mask]=[20,210,20]
        o["front_depth"][45:55,30:50]=1020
        o["front_depth"][45:55,50:70]=1080
        proposals=skills.metric_components(o,mask=mask,z_range=(-.2,.2),min_area=10)
        self.assertEqual(len(proposals),2)
        self.assertGreater(np.linalg.norm(np.array(proposals[0]["position"][:2])-proposals[1]["position"][:2]),.03)


if __name__ == "__main__":
    unittest.main()
