import struct
import unittest

from native_conv import spatial_program
from native_link import link_convolutions
from routed_link import Region, Task, link_routed


class RoutedLinkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = spatial_program(bytes(2*128*128*9),bytes(256),(1,1),1,1)

    def test_simultaneous_branch_values_and_join(self):
        src,left,right,out=map(Region,("input","left","right","output"))
        join=Region("join")
        high=Region("join",64*64)
        tasks=[Task(self.p,src,left),Task(self.p,src,right),Task(self.p,left,join),
               Task(self.p,right,high),Task(self.p,join,out)]
        # Task 1 reads the input between left's producer and its reader:
        # the read order needs input_dependency (check_read_order).
        data,stats=link_routed(tasks,input_dependency=True)
        word=lambda i,r: struct.unpack_from("<I",data,4096+768*i+r)[0]
        self.assertNotEqual(word(0,0x25c),word(1,0x25c))
        self.assertEqual(word(0,0x25c),word(2,0x174))
        self.assertEqual(word(1,0x25c),word(3,0x174))
        self.assertEqual(word(3,0x25c)-word(2,0x25c),4096)
        self.assertEqual(word(4,0x174),word(2,0x25c))
        self.assertEqual(5,stats["descriptors"])
        self.assertEqual(word(0,0x74),word(4,0x74))

    def test_reject_unwritten_and_alias(self):
        t=Task(self.p,Region("input"),Region("a"))
        with self.assertRaisesRegex(ValueError,"uninitialized"):
            link_routed([t,Task(self.p,Region("a",64),Region("output"))])
        with self.assertRaisesRegex(ValueError,"overlapping"):
            link_routed([t,Task(self.p,Region("a"),Region("a")),Task(self.p,Region("a"),Region("output"))])
        with self.assertRaisesRegex(ValueError,"budget"):
            link_routed([t,Task(self.p,Region("a"),Region("output"))],scratch_limit=1)

    def test_long_sequential_chain(self):
        data=link_convolutions([self.p]*17)
        self.assertEqual(struct.unpack_from("<I",data,12)[0],17)
        for i in range(16):
            self.assertEqual(struct.unpack_from("<I",data,4096+i*768+28)[0],768*(i+1))
        different=spatial_program(bytes(2*128*128*9),bytes(256),(2,1),1,1)
        with self.assertRaisesRegex(ValueError,"layouts differ"):
            link_convolutions([self.p]*16+[different])

    def test_point_kernel_emits_one_tap_without_changing_surfaces(self):
        point = spatial_program(bytes(2*128*128), bytes(256), (14,14), 1, 14, kernel=1)
        padded = spatial_program(bytes(2*128*128*9), bytes(256), (14,14), 1, 14)
        self.assertEqual(point[52:456], padded[52:456])
        geometry, = struct.unpack_from("<I", point, 4096+0x144)
        self.assertEqual((geometry & 3, (geometry >> 5) & 3), (1,1))
        self.assertEqual(geometry & (1 << 17 | 1 << 22), 0)
        self.assertLess(len(point), len(padded))
        linked = link_convolutions([point, padded])
        self.assertEqual(struct.unpack_from("<I", linked, 12)[0], 2)


if __name__=="__main__":
    unittest.main()
