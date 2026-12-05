import functools, moderngl
from tinygrad.device import BufferStorage, Compiled, Allocator, BufferSpec, Program
from tinygrad.renderer import TinyELF
from tinygrad.dtype import AddrSpace
from tinygrad.renderer.glsl import GLSLRenderer
from tinygrad.helpers import round_up, suppress_finalizing

@functools.cache
def _get_ctx() -> moderngl.Context:
  try: return moderngl.create_standalone_context(require=430)
  except Exception: return moderngl.create_standalone_context(require=430, backend='egl')  # type: ignore[arg-type]

class ModernGLProgram(Program['ModernGLDevice']):
  def __init__(self, dev:'ModernGLDevice', obj:TinyELF, links=None):
    self.dev, self.name, self.signature = dev, obj.name, obj.signature
    self.cs = dev.ctx.compute_shader(obj.lib.decode())

  @suppress_finalizing
  def __del__(self): self.cs.release()

  def __call__(self, *args, global_size:tuple[int,int,int]=(1,1,1), local_size:tuple[int,int,int]=(1,1,1), wait=False, **kw) -> float|None:
    binding = 0
    for i, ((name, addrspace, dtype, shape), arg) in enumerate(zip(self.signature, args)):
      if addrspace is AddrSpace.ALU:
        u_name = (name.replace(":", "_") if name is not None else f"data{i}") + "_" + "_".join(str(x) for x in shape)
        if isinstance(u := self.cs.get(u_name, None), moderngl.Uniform): u.value = arg
      else:
        arg.bind_to_storage_buffer(binding)
        binding += 1
    if wait:
      q = self.dev.ctx.query(time=True)
      with q:
        self.cs.run(*global_size)
        self.dev.ctx.memory_barrier()
      self.dev.ctx.finish()
      return q.elapsed / 1e9
    self.cs.run(*global_size)
    self.dev.ctx.memory_barrier()
    return None

class ModernGLAllocator(Allocator['ModernGLDevice']):
  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    return BufferStorage(self.dev.ctx.buffer(reserve=max(round_up(size, 4), 4)))
  def _copyin(self, dest:moderngl.Buffer, src:memoryview):
    if src.nbytes: dest.write(src)
  def _copyout(self, dest:memoryview, src:moderngl.Buffer):
    if dest.nbytes:
      self.dev.synchronize()
      src.read_into(dest, size=dest.nbytes)
  def _free(self, storage:BufferStorage, options:BufferSpec): storage.buf.release()

class ModernGLDevice(Compiled):
  renderers = [GLSLRenderer]
  def __init__(self, device:str):
    self.ctx = _get_ctx()
    super().__init__(device, ModernGLAllocator(self), ModernGLProgram)

  def synchronize(self, timeout:int|None=None): self.ctx.finish()
