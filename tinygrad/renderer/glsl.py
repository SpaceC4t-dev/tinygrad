import ctypes
from tinygrad.dtype import DType, dtypes, truncate, AddrSpace
from tinygrad.uop.ops import UOp, Ops, PatternMatcher, UPat
from tinygrad.renderer import Compiler, CompileError
from tinygrad.renderer.cstyle import CStyleLanguage, base_rewrite, pm_narrow_uint
from tinygrad.renderer.wgsl import packed_load, packed_store, is_packed, _packed_size, is_nan, packed_rmw
from tinygrad.helpers import Target, suppress_finalizing, prod
from tinygrad.runtime.support import c

glsl_matcher = PatternMatcher([
  (UPat((Ops.CMPLT, Ops.XOR), src=(UPat(name="a", dtype=dtypes.bool), UPat.var("b")), name="c"),
   lambda a,b,c: a.cast(dtypes.int).alu(c.op, b.cast(dtypes.int)).cast(dtypes.bool)),
  (UPat(Ops.LOAD, src=(UPat(Ops.INDEX),), allow_any_len=True, name="l"), lambda l: packed_load(l) if is_packed(l) else None),
  (UPat(Ops.STORE, name="s"), lambda s: packed_store(s) if is_packed(s) else None),
  (UPat.var("a", dtypes.floats).alu(Ops.CMPNE, UPat.var("a")), is_nan),
  (UPat.var("a", dtypes.floats).eq(UPat.var("a")), lambda a: is_nan(a).logical_not()),
  (UPat.var("a", dtypes.floats).alu(Ops.CMPNE, UPat.var("b")), lambda a,b: (a<b)|(b<a)|is_nan(a)|is_nan(b.cast(a.dtype))),
  # GLSL % on signed integers is not guaranteed to be truncated modulo
  (UPat(Ops.TRUNCMOD, dtypes.sints, src=(UPat.var("a"), UPat.var("b"))), lambda a,b: a - a.alu(Ops.TRUNCDIV, b) * b),
])

class GLSLRenderer(CStyleLanguage):
  global_max = (65535, 65535, 65535)
  local_max = (256, 256, 64)
  code_for_workitem = {"g": lambda x: f"int(gl_WorkGroupID.{'xyz'[int(x)]})", "l": lambda x: f"int(gl_LocalInvocationID.{'xyz'[int(x)]})"}
  extra_matcher = pm_narrow_uint + glsl_matcher
  supports_float4 = False
  barrier = "groupMemoryBarrier(); barrier();"
  code_for_op = {
    **CStyleLanguage.code_for_op,
    Ops.AND: lambda a,b,dtype: f"({a}&&{b})" if dtype == dtypes.bool else f"({a}&{b})",
    Ops.OR: lambda a,b,dtype: f"({a}||{b})" if dtype == dtypes.bool else f"({a}|{b})",
  }
  type_map = {
    dtypes.float: "float", dtypes.uchar: "uint", dtypes.ushort: "uint", dtypes.short: "int",
    dtypes.char: "int", dtypes.int32: "int", dtypes.uint32: "uint", dtypes.bool: "bool",
  }

  string_rewrite = PatternMatcher([
    (UPat(Ops.CAST, dtype=dtypes.uint32, src=(UPat(Ops.INDEX, name="x"),)), lambda ctx,x: ctx[x] if is_packed(x) else None),
    (UPat(Ops.NEG, dtypes.uints, src=(UPat.var("x"),)), lambda ctx,x: f"(0u-{ctx[x]})"),
    (UPat.cvar("c").cast(dtypes.bool), lambda c: "true" if c.val else "false"),
    (UPat.cvar("c").cast((dtypes.uchar, dtypes.ushort, dtypes.uint32)), lambda c: f"{c.val&0xFFFFFFFF}u"),
    (UPat.cvar("c").cast(dtypes.int32, name="x"),
     lambda ctx,x,c: "(-2147483647-1)" if (v:=truncate[x.dtype](c.val)) == dtypes.int32.min else f"({v})" if v < 0 else f"{v}"),
    (UPat(Ops.BUFFER, name="x"), lambda ctx,x: f"{'shared ' if x.addrspace == AddrSpace.LOCAL else ''}{ctx.buf_map(x)} {ctx[x]}[{_packed_size(x)}];"),
    (UPat(Ops.BITCAST, dtype=dtypes.uchar, name="x"), lambda ctx,x: f"(uint({ctx[x.src[0]]})&0xFFu)"),
    (UPat(Ops.BITCAST, dtype=dtypes.char, name="x"), lambda ctx,x: f"((int({ctx[x.src[0]]}&0xFF)<<24)>>24)"),
    (UPat(Ops.BITCAST, dtype=dtypes.ushort, name="x"), lambda ctx,x: f"(uint({ctx[x.src[0]]})&0xFFFFu)"),
    (UPat(Ops.BITCAST, dtype=dtypes.short, name="x"), lambda ctx,x: f"((int({ctx[x.src[0]]}&0xFFFF)<<16)>>16)"),
    (UPat(Ops.BITCAST, dtype=dtypes.float, name="x"),
     lambda ctx,x: f"intBitsToFloat({ctx[x.src[0]]})" if x.src[0].dtype == dtypes.int32 else f"uintBitsToFloat(uint({ctx[x.src[0]]}))"),
    (UPat(Ops.BITCAST, dtype=dtypes.int32, name="x"),
     lambda ctx,x: f"floatBitsToInt({ctx[x.src[0]]})" if x.src[0].dtype == dtypes.float else f"int({ctx[x.src[0]]})"),
    (UPat(Ops.BITCAST, dtype=dtypes.uint32, name="x"),
     lambda ctx,x: f"floatBitsToUint({ctx[x.src[0]]})" if x.src[0].dtype == dtypes.float else f"uint({ctx[x.src[0]]})"),
    (UPat(Ops.BITCAST, name="x"), lambda ctx,x: f"{ctx.type_map[x.dtype]}({ctx[x.src[0]]})"),
    (UPat.load(UPat.var("b"), UPat.var("v"), UPat.var("gate")), lambda ctx,b,v,gate: f"({ctx[gate]}?{ctx[b]}:{ctx[v]})"),
    (UPat.load(UPat.var("b")), lambda ctx,b: ctx[b]),
    (UPat.store(UPat(Ops.CAST, src=(UPat.var("b"),)), UPat.any(packed_rmw, packed_rmw | UPat.var("nv"))),
     lambda ctx,b,wmask,nv=None:
     f"atomicAnd({ctx[b]},{ctx[wmask]});"+(f"\n  atomicOr({ctx[b]},{ctx[nv]});" if nv is not None else "") if is_packed(b) else None),
    (UPat.store(UPat.var("b"), UPat.var("v")), lambda ctx,b,v: f"{ctx[b]} = {ctx[v]};"),
    (UPat(Ops.INDEX, src=(UPat.var("b"), UPat.var("idx"))), lambda ctx,b,idx: f"{ctx[b]}[{ctx[idx]}]"),
  ]) + base_rewrite

  def render_cast(self, u:UOp, val:str) -> str:
    ret = f"{self.type_map[u.dtype]}({val})"
    if u.dtype in (dtypes.uint8, dtypes.uint16): return f"({ret}&{(1 << (8*u.dtype.itemsize))-1}u)"
    if u.dtype in (dtypes.int8, dtypes.int16):
      bits = 8*u.dtype.itemsize
      return f"((({ret}&{(1 << bits)-1})^{1 << (bits-1)})-{1 << (bits-1)})"
    return ret

  def _render_dtype(self, dtype:DType, sz:int=1, addrspace=AddrSpace.REG, mutable=True, override_ptr=False, shape=None):
    return self.type_map[dtype]

  def buf_map(self, u:UOp) -> str: return "uint" if is_packed(u) else self.type_map[u.dtype]

  glsl_version = "#version 430"
  ssbo_prefix = ""
  use_push_constants = False

  def render_kernel(self, function_name:str, kernel:list[str], bufs:list[tuple[str,tuple[UOp,bool]]], uops:list[UOp], prefix=None) -> str:
    local_size = [u.src[0].ssimplify() for u in sorted([u for u in uops if u.op is Ops.SPECIAL and u.arg[0] == 'l'], key=lambda u: u.arg)]
    local_size = local_size + [1] * (3 - len(local_size))
    external_local_bufs = [line.lstrip() for line in kernel if line.lstrip().startswith("shared ")]
    kernel[:] = [line for line in kernel if not line.lstrip().startswith("shared ")]
    prg = f"{self.glsl_version}\n"
    prg += f"layout(local_size_x={local_size[0]}, local_size_y={local_size[1]}, local_size_z={local_size[2]}) in;\n"
    prg += "const float INFINITY = uintBitsToFloat(0x7f800000u);\n"
    prg += "const float NAN = uintBitsToFloat(0x7fc00000u);\n"
    # scalar args get explicit uniform locations in argument order, so the runtime binds them by position, not by name
    binding, location = 0, 0
    decls, push_consts = [], []
    for name, (u, _) in bufs:
      if u.addrspace == AddrSpace.GLOBAL:
        decls.append(f"layout(std430, {self.ssbo_prefix}binding={binding}) buffer B_{binding} {{ {self.buf_map(u)} {name}[]; }};")
        binding += 1
      elif self.use_push_constants:
        push_consts.append(f"  {self.buf_map(u)} {name};")
      else:
        decls.append(f"layout(location={location}) uniform {self.buf_map(u)} {name};")
        location += 1
    if push_consts:
      decls.append("layout(push_constant) uniform PushConstants {\n" + "\n".join(push_consts) + "\n};")
    prg += "\n".join(external_local_bufs + decls)
    prg += "\nvoid main() {\n" + "\n".join(kernel) + "\n}"
    return prg

  def supported_dtypes(self):
    return {dtypes.bool, dtypes.char, dtypes.uchar, dtypes.short, dtypes.ushort, dtypes.int32, dtypes.uint32, dtypes.float}

class VKCompiler(Compiler):
  def __init__(self):
    super().__init__("compile_vk")
    self.sc = c.DLL('shaderc_shared', 'shaderc_shared')
    self.sc.shaderc_compiler_initialize.restype = ctypes.c_void_p
    self.sc.shaderc_compile_options_initialize.restype = ctypes.c_void_p
    self.sc.shaderc_compile_options_set_optimization_level.argtypes = [ctypes.c_void_p, ctypes.c_int]
    self.sc.shaderc_compile_into_spv.restype = ctypes.c_void_p
    self.sc.shaderc_compile_into_spv.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int,
                                                 ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p]
    self.sc.shaderc_result_get_compilation_status.restype = ctypes.c_int
    self.sc.shaderc_result_get_compilation_status.argtypes = [ctypes.c_void_p]
    self.sc.shaderc_result_get_length.restype = ctypes.c_size_t
    self.sc.shaderc_result_get_length.argtypes = [ctypes.c_void_p]
    self.sc.shaderc_result_get_bytes.restype = ctypes.c_void_p
    self.sc.shaderc_result_get_bytes.argtypes = [ctypes.c_void_p]
    self.sc.shaderc_result_get_error_message.restype = ctypes.c_char_p
    self.sc.shaderc_result_get_error_message.argtypes = [ctypes.c_void_p]
    self.sc.shaderc_result_release.argtypes = [ctypes.c_void_p]
    self.sc.shaderc_compile_options_release.argtypes = [ctypes.c_void_p]
    self.sc.shaderc_compiler_release.argtypes = [ctypes.c_void_p]
    self.comp = self.sc.shaderc_compiler_initialize()
    self.opts = self.sc.shaderc_compile_options_initialize()
    self.sc.shaderc_compile_options_set_optimization_level(self.opts, 2)  # shaderc_optimization_level_performance

  def compile(self, src:str) -> bytes:
    src_b = src.encode()
    res = self.sc.shaderc_compile_into_spv(self.comp, src_b, len(src_b), 2, b"shader.comp", b"main", self.opts)
    try:
      if self.sc.shaderc_result_get_compilation_status(res) != 0:
        raise CompileError(self.sc.shaderc_result_get_error_message(res).decode())
      return ctypes.string_at(self.sc.shaderc_result_get_bytes(res), self.sc.shaderc_result_get_length(res))
    finally:
      self.sc.shaderc_result_release(res)

  @suppress_finalizing
  def __del__(self):
    if hasattr(self, "opts"): self.sc.shaderc_compile_options_release(self.opts)
    if hasattr(self, "comp"): self.sc.shaderc_compiler_release(self.comp)

class VKRenderer(GLSLRenderer):
  glsl_version = "#version 450"
  ssbo_prefix = "set=0, "
  use_push_constants = True

  def __init__(self, target:Target):
    super().__init__(target)
    self.compiler = VKCompiler()
    # VKDevice puts its limits in the arch, the defaults are the minimums the Vulkan spec guarantees
    opts = dict(x.split("=", 1) for x in target.arch.split(",") if "=" in x)
    self.local_invocations = int(opts.get("LOCAL_INVOCATIONS", 128))
    lx, ly, lz = (min(int(x), self.local_invocations) for x in opts.get("LOCAL_MAX", "128x128x64").split("x"))
    gx, gy, gz = (min(int(x), 0x7FFFFFFF) for x in opts.get("GLOBAL_MAX", "65535x65535x65535").split("x"))
    self.local_max, self.global_max = (lx, ly, lz), (gx, gy, gz)
    self.shared_max = int(opts.get("SHARED_MAX", 16384))

  def render(self, uops:list[UOp]) -> str:
    local_size = prod(u.src[0].vmax for u in uops if u.op is Ops.SPECIAL and u.arg[0] == 'l')
    if local_size > self.local_invocations:
      raise CompileError(f"local size {local_size} exceeds maxComputeWorkGroupInvocations {self.local_invocations}")
    return super().render(uops)
