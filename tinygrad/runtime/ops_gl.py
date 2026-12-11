import ctypes, functools
from tinygrad.device import BufferStorage, Compiled, Allocator, BufferSpec, Program
from tinygrad.renderer import TinyELF
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.renderer.glsl import GLSLRenderer
from tinygrad.helpers import round_up, suppress_finalizing, from_mv
from tinygrad.runtime.support import c

# EGL / OpenGL 4.30 constants
EGL_OPENGL_API = 0x30A2
EGL_CONTEXT_MAJOR_VERSION = 0x3098
EGL_CONTEXT_MINOR_VERSION = 0x30FB
EGL_CONTEXT_OPENGL_PROFILE_MASK = 0x30FD
EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT = 0x00000001
EGL_RENDERABLE_TYPE = 0x3040
EGL_OPENGL_BIT = 0x0008
EGL_NONE = 0x3038

GL_COMPUTE_SHADER = 0x91B9
GL_COMPILE_STATUS = 0x8B81
GL_LINK_STATUS = 0x8B82
GL_INFO_LOG_LENGTH = 0x8B84
GL_SHADER_STORAGE_BUFFER = 0x90D2
GL_DYNAMIC_DRAW = 0x88E8
GL_BUFFER_UPDATE_BARRIER_BIT = 0x00000200
GL_SHADER_STORAGE_BARRIER_BIT = 0x00002000
GL_TIME_ELAPSED = 0x88BF
GL_QUERY_RESULT = 0x8866

class _GL:
  def __init__(self):
    self.egl = c.DLL('EGL', 'EGL')
    self.gl_dll = c.DLL('OpenGL', ['OpenGL', 'GL'])

    def egl_fn(name:str, restype, *argtypes):
      fn = getattr(self.egl, name)
      fn.restype, fn.argtypes = restype, argtypes
      return fn

    eglGetDisplay = egl_fn('eglGetDisplay', ctypes.c_void_p, ctypes.c_void_p)
    eglInitialize = egl_fn('eglInitialize', ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int))
    eglBindAPI = egl_fn('eglBindAPI', ctypes.c_uint, ctypes.c_uint)
    eglChooseConfig = egl_fn('eglChooseConfig', ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
                             ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.POINTER(ctypes.c_int))
    eglCreateContext = egl_fn('eglCreateContext', ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                              ctypes.c_void_p, ctypes.POINTER(ctypes.c_int))
    eglMakeCurrent = egl_fn('eglMakeCurrent', ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
    eglGetProcAddress = egl_fn('eglGetProcAddress', ctypes.c_void_p, ctypes.c_char_p)
    eglGetError = egl_fn('eglGetError', ctypes.c_int)

    self.dpy = eglGetDisplay(None)
    if not self.dpy or not eglInitialize(self.dpy, None, None):
      if (addr := eglGetProcAddress(b'eglGetPlatformDisplayEXT')):
        get_plat = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p)(addr)
        self.dpy = get_plat(0x31DD, None, None)  # EGL_PLATFORM_SURFACELESS_MESA
      if not self.dpy or not eglInitialize(self.dpy, None, None):
        raise RuntimeError(f"EGL initialization failed: 0x{eglGetError():x}")
    if not eglBindAPI(EGL_OPENGL_API):
      raise RuntimeError(f"eglBindAPI(EGL_OPENGL_API) failed: 0x{eglGetError():x}")

    ctx_attribs = (ctypes.c_int * 7)(
      EGL_CONTEXT_MAJOR_VERSION, 4,
      EGL_CONTEXT_MINOR_VERSION, 3,
      EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
      EGL_NONE,
    )
    self.ctx = eglCreateContext(self.dpy, None, None, ctx_attribs)
    if not self.ctx:
      cfg, num_cfg = ctypes.c_void_p(), ctypes.c_int()
      cfg_attribs = (ctypes.c_int * 3)(EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE)
      if eglChooseConfig(self.dpy, cfg_attribs, ctypes.byref(cfg), 1, ctypes.byref(num_cfg)) and num_cfg.value > 0:
        self.ctx = eglCreateContext(self.dpy, cfg, None, ctx_attribs)
    if not self.ctx:
      raise RuntimeError(f"eglCreateContext(4.3) failed: 0x{eglGetError():x}")
    if not eglMakeCurrent(self.dpy, None, None, self.ctx):
      raise RuntimeError(f"eglMakeCurrent failed: 0x{eglGetError():x}")

    def gl_fn(name:str, restype, *argtypes):
      addr = eglGetProcAddress(name.encode())
      if addr:
        return ctypes.CFUNCTYPE(restype, *argtypes)(addr)
      fn = getattr(self.gl_dll, name)
      fn.restype, fn.argtypes = restype, argtypes
      return fn

    self.glCreateShader = gl_fn('glCreateShader', ctypes.c_uint, ctypes.c_uint)
    self.glShaderSource = gl_fn('glShaderSource', None, ctypes.c_uint, ctypes.c_int,
                                ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_int))
    self.glCompileShader = gl_fn('glCompileShader', None, ctypes.c_uint)
    self.glGetShaderiv = gl_fn('glGetShaderiv', None, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_int))
    self.glGetShaderInfoLog = gl_fn('glGetShaderInfoLog', None, ctypes.c_uint, ctypes.c_int,
                                    ctypes.POINTER(ctypes.c_int), ctypes.c_char_p)
    self.glDeleteShader = gl_fn('glDeleteShader', None, ctypes.c_uint)
    self.glCreateProgram = gl_fn('glCreateProgram', ctypes.c_uint)
    self.glAttachShader = gl_fn('glAttachShader', None, ctypes.c_uint, ctypes.c_uint)
    self.glLinkProgram = gl_fn('glLinkProgram', None, ctypes.c_uint)
    self.glGetProgramiv = gl_fn('glGetProgramiv', None, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_int))
    self.glGetProgramInfoLog = gl_fn('glGetProgramInfoLog', None, ctypes.c_uint, ctypes.c_int,
                                     ctypes.POINTER(ctypes.c_int), ctypes.c_char_p)
    self.glUseProgram = gl_fn('glUseProgram', None, ctypes.c_uint)
    self.glDeleteProgram = gl_fn('glDeleteProgram', None, ctypes.c_uint)
    self.glUniform1i = gl_fn('glUniform1i', None, ctypes.c_int, ctypes.c_int)
    self.glUniform1ui = gl_fn('glUniform1ui', None, ctypes.c_int, ctypes.c_uint)
    self.glUniform1f = gl_fn('glUniform1f', None, ctypes.c_int, ctypes.c_float)
    self.glGenBuffers = gl_fn('glGenBuffers', None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
    self.glDeleteBuffers = gl_fn('glDeleteBuffers', None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
    self.glBindBuffer = gl_fn('glBindBuffer', None, ctypes.c_uint, ctypes.c_uint)
    self.glBufferData = gl_fn('glBufferData', None, ctypes.c_uint, ctypes.c_ssize_t, ctypes.c_void_p, ctypes.c_uint)
    self.glBufferSubData = gl_fn('glBufferSubData', None, ctypes.c_uint, ctypes.c_ssize_t, ctypes.c_ssize_t, ctypes.c_void_p)
    self.glGetBufferSubData = gl_fn('glGetBufferSubData', None, ctypes.c_uint, ctypes.c_ssize_t, ctypes.c_ssize_t, ctypes.c_void_p)
    self.glBindBufferBase = gl_fn('glBindBufferBase', None, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint)
    self.glDispatchCompute = gl_fn('glDispatchCompute', None, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint)
    self.glMemoryBarrier = gl_fn('glMemoryBarrier', None, ctypes.c_uint)
    self.glFinish = gl_fn('glFinish', None)
    self.glGenQueries = gl_fn('glGenQueries', None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
    self.glDeleteQueries = gl_fn('glDeleteQueries', None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
    self.glBeginQuery = gl_fn('glBeginQuery', None, ctypes.c_uint, ctypes.c_uint)
    self.glEndQuery = gl_fn('glEndQuery', None, ctypes.c_uint)
    self.glGetQueryObjectui64v = gl_fn('glGetQueryObjectui64v', None, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint64))

@functools.cache
def _get_gl() -> _GL: return _GL()

class GLProgram(Program['GLDevice']):
  def __init__(self, dev:'GLDevice', obj:TinyELF, links=None):
    self.dev, self.name, self.signature = dev, obj.name, obj.signature
    gl = dev.gl
    shader = gl.glCreateShader(GL_COMPUTE_SHADER)
    src_p = ctypes.c_char_p(obj.lib)
    gl.glShaderSource(shader, 1, ctypes.byref(src_p), None)
    gl.glCompileShader(shader)
    ok = ctypes.c_int()
    gl.glGetShaderiv(shader, GL_COMPILE_STATUS, ctypes.byref(ok))
    if not ok.value:
      log_len = ctypes.c_int()
      gl.glGetShaderiv(shader, GL_INFO_LOG_LENGTH, ctypes.byref(log_len))
      log = ctypes.create_string_buffer(max(log_len.value, 1))
      gl.glGetShaderInfoLog(shader, len(log), None, log)
      gl.glDeleteShader(shader)
      raise RuntimeError(f"GLSL compile failed: {log.value.decode()}")

    self.prg = gl.glCreateProgram()
    gl.glAttachShader(self.prg, shader)
    gl.glLinkProgram(self.prg)
    gl.glDeleteShader(shader)
    gl.glGetProgramiv(self.prg, GL_LINK_STATUS, ctypes.byref(ok))
    if not ok.value:
      log_len = ctypes.c_int()
      gl.glGetProgramiv(self.prg, GL_INFO_LOG_LENGTH, ctypes.byref(log_len))
      log = ctypes.create_string_buffer(max(log_len.value, 1))
      gl.glGetProgramInfoLog(self.prg, len(log), None, log)
      gl.glDeleteProgram(self.prg)
      raise RuntimeError(f"GLSL link failed: {log.value.decode()}")

    # GLSLRenderer gives the scalar args layout(location=N) in argument order
    self.uniforms = {i: loc for loc, i in enumerate(i for i, (_, addrspace, _, _) in enumerate(self.signature) if addrspace is AddrSpace.ALU)}

  @suppress_finalizing
  def __del__(self):
    if hasattr(self, "prg"): self.dev.gl.glDeleteProgram(self.prg)

  def __call__(self, *args, global_size:tuple[int,int,int]=(1,1,1), local_size:tuple[int,int,int]=(1,1,1), wait=False, **kw) -> float|None:
    gl = self.dev.gl
    gl.glUseProgram(self.prg)
    binding = 0
    for i, ((_, addrspace, dtype, _), arg) in enumerate(zip(self.signature, args)):
      if addrspace is AddrSpace.ALU:
        loc = self.uniforms[i]
        if dtype in dtypes.floats: gl.glUniform1f(loc, float(arg))
        elif dtype in dtypes.uints: gl.glUniform1ui(loc, int(arg))
        else: gl.glUniform1i(loc, int(arg))
      else:
        gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER, binding, arg)
        binding += 1
    if wait:
      q = ctypes.c_uint()
      gl.glGenQueries(1, ctypes.byref(q))
      gl.glBeginQuery(GL_TIME_ELAPSED, q)
      gl.glDispatchCompute(*global_size)
      gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT)
      gl.glEndQuery(GL_TIME_ELAPSED)
      gl.glFinish()
      elapsed = ctypes.c_uint64()
      gl.glGetQueryObjectui64v(q, GL_QUERY_RESULT, ctypes.byref(elapsed))
      gl.glDeleteQueries(1, ctypes.byref(q))
      return elapsed.value / 1e9
    gl.glDispatchCompute(*global_size)
    gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT)
    return None

class GLAllocator(Allocator['GLDevice']):
  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    gl = self.dev.gl
    buf = ctypes.c_uint()
    gl.glGenBuffers(1, ctypes.byref(buf))
    gl.glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf.value)
    gl.glBufferData(GL_SHADER_STORAGE_BUFFER, max(round_up(size, 4), 4), None, GL_DYNAMIC_DRAW)
    return BufferStorage(buf.value)
  def _copyin(self, dest:int, src:memoryview):
    if src.nbytes:
      gl = self.dev.gl
      # buffer updates must wait for earlier shader writes to this buffer
      gl.glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT)
      gl.glBindBuffer(GL_SHADER_STORAGE_BUFFER, dest)
      buf = (ctypes.c_char * src.nbytes).from_buffer_copy(src) if src.readonly else from_mv(src)
      gl.glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, src.nbytes, buf)
  def _copyout(self, dest:memoryview, src:int):
    if dest.nbytes:
      gl = self.dev.gl
      # SSBO writes are incoherent, glGetBufferSubData only sees them after this barrier. it blocks until the data is ready
      gl.glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT)
      gl.glBindBuffer(GL_SHADER_STORAGE_BUFFER, src)
      gl.glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, dest.nbytes, from_mv(dest))
  def _free(self, storage:BufferStorage, options:BufferSpec):
    self.dev.gl.glDeleteBuffers(1, ctypes.byref(ctypes.c_uint(storage.buf)))

class GLDevice(Compiled):
  renderers = [GLSLRenderer]
  def __init__(self, device:str):
    self.gl = _get_gl()
    super().__init__(device, GLAllocator(self), GLProgram)

  def synchronize(self, timeout:int|None=None): self.gl.glFinish()
