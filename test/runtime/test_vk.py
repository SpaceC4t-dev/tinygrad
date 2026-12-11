import unittest
import numpy as np
from tinygrad import Tensor, Device, GlobalCounters
from tinygrad.helpers import Context
from test.runtime.test_gl import GLSLBackendTests

@unittest.skipUnless(Device.DEFAULT == "VK", "testing VK backend")
class TestVK(GLSLBackendTests, unittest.TestCase):
  def test_copyin_waits_for_inflight_kernel(self):
    # a host write into mapped memory must not race a kernel still reading that buffer
    n = 1 << 24
    a = Tensor.ones(n).contiguous().realize()
    for _ in range(3):
      out = (a*2).contiguous().realize()
      Device[Device.DEFAULT].allocator._copyin(a.uop.buffer._buf, memoryview(np.zeros(n, np.float32)))
      self.assertTrue((out.numpy() == 2).all())
      Device[Device.DEFAULT].allocator._copyin(a.uop.buffer._buf, memoryview(np.ones(n, np.float32)))

  def test_timestamp(self):
    GlobalCounters.reset()
    with Context(DEBUG=2):
      out = (Tensor.ones(1 << 20).contiguous() * 3).sum()
      self.assertEqual(out.item(), 3 * (1 << 20))
    # timestamp queries scaled by timestampPeriod: positive and well under a second
    self.assertTrue(0 < GlobalCounters.time_sum_s < 1)

  def test_push_constant_dtypes(self):
    from tinygrad import Variable, dtypes
    a = Tensor.arange(16, dtype=dtypes.int32).realize()
    for val in (3, 9):
      v = Variable("v", 1, 16).bind(val)
      np.testing.assert_equal(a[:v].sum().item(), sum(range(val)))

if __name__ == "__main__":
  unittest.main()
