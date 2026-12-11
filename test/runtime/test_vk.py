import unittest
import numpy as np
from tinygrad import Tensor, Device, GlobalCounters
from tinygrad.device import BufferSpec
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

  def test_batched_launches(self):
    from tinygrad.runtime.ops_vk import VK_MAX_BATCH
    # dependent kernels spanning several command buffer submissions, no sync in between
    x = Tensor.zeros(256).contiguous().realize()
    for _ in range(VK_MAX_BATCH * 3 + 5): x = (x + 1).contiguous().realize()
    np.testing.assert_equal(x.numpy(), VK_MAX_BATCH * 3 + 5)
    # one program launched with different buffers in the same batch needs one descriptor set per launch
    srcs = [Tensor.full((256,), float(i)).contiguous().realize() for i in range(8)]
    outs = [(s * 2).contiguous().realize() for s in srcs]
    for i, o in enumerate(outs): np.testing.assert_equal(o.numpy(), 2.0 * i)

  def test_small_buffers_share_memory(self):
    # one vkAllocateMemory per buffer would hit maxMemoryAllocationCount (4096 on some drivers)
    alloc = Device[Device.DEFAULT].vk_allocator
    bufs = [alloc._alloc(64, BufferSpec()) for _ in range(5000)]
    self.assertLessEqual(sum(len(c) for c in alloc.chunks.values()), 2)
    for i, b in enumerate(bufs[:50]): alloc._copyin(b.buf, memoryview(np.full(16, i, dtype=np.float32)))
    out = np.empty(16, dtype=np.float32)
    for i, b in enumerate(bufs[:50]):
      alloc._copyout(memoryview(out), b.buf)
      np.testing.assert_equal(out, i)
    # freed ranges are reused
    offsets = {b.buf[4] for b in bufs[:100]}
    for b in bufs: alloc._free(b, BufferSpec())
    self.assertTrue(offsets & {alloc._alloc(64, BufferSpec()).buf[4] for _ in range(100)})

  def test_copy_larger_than_staging(self):
    # dedicated allocation, and more than one staging round trip when VK_STAGING=1
    from tinygrad.runtime.ops_vk import VK_STAGING_SIZE
    a = np.random.default_rng(0).random((VK_STAGING_SIZE * 2 + 12344) // 4, dtype=np.float32)
    t = Tensor(a).realize()
    np.testing.assert_equal(t.numpy(), a)
    np.testing.assert_equal((t * 2).numpy(), a * 2)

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
