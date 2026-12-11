import unittest
import numpy as np
from tinygrad import Tensor, Device, dtypes
from tinygrad.helpers import Context
from tinygrad.uop.ops import UOp

# shared by the GLSL based backends, see test_vk.py
class GLSLBackendTests:
  def test_basic_ops(self):
    a = Tensor([1.0, 2.0, -3.5, 4.25])
    b = Tensor([0.5, -1.0, 2.0, 8.0])
    np.testing.assert_allclose((a + b).numpy(), [1.5, 1.0, -1.5, 12.25])
    np.testing.assert_allclose((a * b).numpy(), [0.5, -2.0, -7.0, 34.0])
    np.testing.assert_allclose((a / b).numpy(), [2.0, -2.0, -1.75, 0.53125], rtol=1e-5)

  def test_matmul_and_reduce(self):
    rng = np.random.default_rng(42)
    a_np = rng.standard_normal((32, 64), dtype=np.float32)
    b_np = rng.standard_normal((64, 48), dtype=np.float32)
    out = (Tensor(a_np) @ Tensor(b_np)).numpy()
    np.testing.assert_allclose(out, a_np @ b_np, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(Tensor(a_np).sum(axis=1).numpy(), a_np.sum(axis=1), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(Tensor(a_np).max(axis=0).numpy(), a_np.max(axis=0), atol=1e-5, rtol=1e-5)

  def test_packed_dtypes(self):
    np_dtypes = {dtypes.int8: np.int8, dtypes.uint8: np.uint8, dtypes.int16: np.int16,
                 dtypes.uint16: np.uint16, dtypes.int32: np.int32, dtypes.uint32: np.uint32}
    for dt in (dtypes.bool, *np_dtypes):
      if dt is dtypes.bool:
        a_np = np.array([True, False, True, True, False, False, True], dtype=bool)
        b_np = np.array([False, True, True, False, True, False, True], dtype=bool)
        np.testing.assert_array_equal((Tensor(a_np) ^ Tensor(b_np)).numpy(), a_np ^ b_np)
        np.testing.assert_array_equal((Tensor(a_np) & Tensor(b_np)).numpy(), a_np & b_np)
        np.testing.assert_array_equal((Tensor(a_np) | Tensor(b_np)).numpy(), a_np | b_np)
      else:
        np_dt = np_dtypes[dt]
        a_np = np.array([0, 1, 2, 7, 13, 42, 127], dtype=np_dt)
        b_np = np.array([1, 2, 3, 4, 5, 6, 7], dtype=np_dt)
        np.testing.assert_array_equal((Tensor(a_np) + Tensor(b_np)).numpy(), a_np + b_np)
        if dt in dtypes.sints:
          neg_np = np.array([-5, -4, -3, 0, 3, 4, 5], dtype=np_dt)
          np.testing.assert_array_equal((Tensor(neg_np) % 3).numpy(), np.mod(neg_np, 3).astype(np_dt))
          np.testing.assert_array_equal((Tensor(neg_np).fmod(3)).numpy(), np.fmod(neg_np, 3).astype(np_dt))

  def test_symbolic_var_uniform(self):
    v = UOp.variable("v", 1, 10)
    # numpy data, an arange sum folds into a formula of v and runs on CPU
    a_np = np.random.default_rng(1).integers(0, 100, 10).astype(np.float32)
    a = Tensor(a_np).realize()
    for val in (1, 4, 7):
      b = a[:v.bind(val)].sum().numpy()
      self.assertAlmostEqual(float(b), float(a_np[:val].sum()), places=5)

  def test_two_symbolic_vars(self):
    # two scalar args in one kernel: swapping them changes the result, so a mixed up binding shows
    a_np = np.random.default_rng(0).integers(0, 100, (10, 10)).astype(np.float32)
    a = Tensor(a_np).realize()
    vi, vj = UOp.variable("vi", 1, 10), UOp.variable("vj", 1, 10)
    for i, j in ((2, 7), (7, 2), (3, 3)):
      self.assertEqual(a[:vi.bind(i), :vj.bind(j)].sum().item(), float(a_np[:i, :j].sum()))

  def test_zero_size_and_timing(self):
    empty = Tensor.empty(0, dtype=dtypes.float32).realize()
    self.assertEqual(empty.numpy().size, 0)
    with Context(DEBUG=0):
      a = Tensor.ones(16).contiguous().realize()
      self.assertEqual(a.numpy().sum(), 16.0)

@unittest.skipUnless(Device.DEFAULT == "GL", "testing GL backend")
class TestGL(GLSLBackendTests, unittest.TestCase): pass

if __name__ == "__main__":
  unittest.main()
