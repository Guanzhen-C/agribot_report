import unittest

import numpy as np

from .build_observed_panorama_fruit_instances import supervise


class Sight:
    def __init__(self, blocked=False):
        self.blocked = blocked

    def occluded(self, eye, endpoints):
        return np.full(len(endpoints),self.blocked,dtype=bool)


class ObservedFruitInstancesTest(unittest.TestCase):
    def setUp(self):
        u,v = np.meshgrid(np.linspace(-.24,.24,41),np.linspace(-.24,.24,41))
        directions = np.stack((np.ones_like(u),u,v),axis=-1)
        self.rays = directions/np.linalg.norm(directions,axis=-1,keepdims=True)
        self.valid = np.ones_like(u,dtype=bool)
        self.image = np.full((3,41,41),25,dtype=np.uint8)
        self.image[0,17:24,17:24] = 190
        self.eye = np.zeros(3)

    def check(self, static, dynamic=(), wood=None):
        return supervise(self.image,self.rays,self.valid,self.eye,static,dynamic,
                         Sight() if wood is None else wood,Sight(),lambda tree:tree==3)

    def test_real_color_and_clear_geometry_support_only_body(self):
        body = ("accepted",3,np.array([.6,0,0]))
        positive,negative,objects = self.check([body])
        self.assertEqual([r["site"] for r in objects],["accepted"])
        self.assertGreater(positive.sum(),5)
        self.assertFalse(np.any(negative & positive))
        self.assertFalse(negative[20,20])
        self.assertTrue(negative[0,0])
        positive,_,_ = self.check([body],wood=Sight(True))
        self.assertFalse(positive.any())

    def test_excluded_or_dynamic_foreground_cannot_label_rear_fruit(self):
        rear = ("eligible",3,np.array([.8,0,0]))
        foreground = ("withheld",14,np.array([.4,0,0]))
        for static,dynamic in (([rear,foreground],[]),([rear],[foreground[2]])):
            mask,negative,objects = self.check(static,dynamic)
            self.assertFalse(mask.any())
            self.assertFalse(negative[20,20])
            self.assertEqual(objects,[])
