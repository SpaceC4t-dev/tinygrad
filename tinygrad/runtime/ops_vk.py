import ctypes, struct
from tinygrad.device import BufferStorage, Compiled, Allocator, BufferSpec, Program
from tinygrad.renderer import TinyELF
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.renderer.glsl import VKRenderer
from tinygrad.helpers import round_up, suppress_finalizing, from_mv
from tinygrad.runtime.support import c

VkHandle = ctypes.c_uint64

# Vulkan constants
VK_API_VERSION_1_2 = (1 << 22) | (2 << 12)
VK_QUEUE_COMPUTE_BIT = 0x2
VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x80
VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 0x1
VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x2
VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x4
VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7
VK_SHADER_STAGE_COMPUTE_BIT = 0x20
VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 0x2
VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT = 0x1
VK_PIPELINE_BIND_POINT_COMPUTE = 1
VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT = 0x1
VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT = 0x2000
VK_QUERY_TYPE_TIMESTAMP = 2
VK_QUERY_RESULT_64_BIT = 0x1
VK_QUERY_RESULT_WAIT_BIT = 0x2
VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x800
VK_PIPELINE_STAGE_HOST_BIT = 0x4000
VK_ACCESS_SHADER_READ_BIT = 0x20
VK_ACCESS_SHADER_WRITE_BIT = 0x40
VK_ACCESS_HOST_READ_BIT = 0x2000

# Vulkan structures
class VkApplicationInfo(ctypes.Structure):
  _fields_ = [("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p), ("pApplicationName", ctypes.c_char_p),
              ("applicationVersion", ctypes.c_uint32), ("pEngineName", ctypes.c_char_p),
              ("engineVersion", ctypes.c_uint32), ("apiVersion", ctypes.c_uint32)]

class VkInstanceCreateInfo(ctypes.Structure):
  _fields_ = [("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
              ("pApplicationInfo", ctypes.POINTER(VkApplicationInfo)),
              ("enabledLayerCount", ctypes.c_uint32), ("ppEnabledLayerNames", ctypes.POINTER(ctypes.c_char_p)),
              ("enabledExtensionCount", ctypes.c_uint32), ("ppEnabledExtensionNames", ctypes.POINTER(ctypes.c_char_p))]

class VkDeviceQueueCreateInfo(ctypes.Structure):
  _fields_ = [("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
              ("queueFamilyIndex", ctypes.c_uint32), ("queueCount", ctypes.c_uint32),
              ("pQueuePriorities", ctypes.POINTER(ctypes.c_float))]

class VkDeviceCreateInfo(ctypes.Structure):
  _fields_ = [("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
              ("queueCreateInfoCount", ctypes.c_uint32), ("pQueueCreateInfos", ctypes.POINTER(VkDeviceQueueCreateInfo)),
              ("enabledLayerCount", ctypes.c_uint32), ("ppEnabledLayerNames", ctypes.POINTER(ctypes.c_char_p)),
              ("enabledExtensionCount", ctypes.c_uint32), ("ppEnabledExtensionNames", ctypes.POINTER(ctypes.c_char_p)),
              ("pEnabledFeatures", ctypes.c_void_p)]

class VkQueueFamilyProperties(ctypes.Structure):
  _fields_ = [("queueFlags", ctypes.c_uint32), ("queueCount", ctypes.c_uint32),
              ("timestampValidBits", ctypes.c_uint32), ("minImageTransferGranularity", ctypes.c_uint32 * 3)]

class VkMemoryType(ctypes.Structure):
  _fields_ = [("propertyFlags", ctypes.c_uint32), ("heapIndex", ctypes.c_uint32)]

class VkMemoryHeap(ctypes.Structure):
  _fields_ = [("size", ctypes.c_uint64), ("flags", ctypes.c_uint32)]

class VkPhysicalDeviceMemoryProperties(ctypes.Structure):
  _fields_ = [("memoryTypeCount", ctypes.c_uint32), ("memoryTypes", VkMemoryType * 32),
              ("memoryHeapCount", ctypes.c_uint32), ("memoryHeaps", VkMemoryHeap * 16)]

class VkMemoryRequirements(ctypes.Structure):
  _fields_ = [("size", ctypes.c_uint64), ("alignment", ctypes.c_uint64), ("memoryTypeBits", ctypes.c_uint32)]

class VkBufferCreateInfo(ctypes.Structure):
  _fields_ = [("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
              ("size", ctypes.c_uint64), ("usage", ctypes.c_uint32), ("sharingMode", ctypes.c_uint32),
              ("queueFamilyIndexCount", ctypes.c_uint32), ("pQueueFamilyIndices", ctypes.POINTER(ctypes.c_uint32))]

class VkMemoryAllocateInfo(ctypes.Structure):
  _fields_ = [("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p),
              ("allocationSize", ctypes.c_uint64), ("memoryTypeIndex", ctypes.c_uint32)]

class VkShaderModuleCreateInfo(ctypes.Structure):
  _fields_ = [("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
              ("codeSize", ctypes.c_size_t), ("pCode", ctypes.c_void_p)]

class VkDescriptorSetLayoutBinding(ctypes.Structure):
  _fields_ = [("binding", ctypes.c_uint32), ("descriptorType", ctypes.c_uint32), ("descriptorCount", ctypes.c_uint32),
              ("stageFlags", ctypes.c_uint32), ("pImmutableSamplers", ctypes.c_void_p)]

class VkDescriptorSetLayoutCreateInfo(ctypes.Structure):
  _fields_ = [("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
              ("bindingCount", ctypes.c_uint32), ("pBindings", ctypes.POINTER(VkDescriptorSetLayoutBinding))]

class VkPushConstantRange(ctypes.Structure):
  _fields_ = [("stageFlags", ctypes.c_uint32), ("offset", ctypes.c_uint32), ("size", ctypes.c_uint32)]

class VkPipelineLayoutCreateInfo(ctypes.Structure):
  _fields_ = [("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
              ("setLayoutCount", ctypes.c_uint32), ("pSetLayouts", ctypes.POINTER(VkHandle)),
              ("pushConstantRangeCount", ctypes.c_uint32), ("pPushConstantRanges", ctypes.POINTER(VkPushConstantRange))]

class VkPipelineShaderStageCreateInfo(ctypes.Structure):
  _fields_ = [("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
              ("stage", ctypes.c_uint32), ("module", VkHandle), ("pName", ctypes.c_char_p),
              ("pSpecializationInfo", ctypes.c_void_p)]

class VkComputePipelineCreateInfo(ctypes.Structure):
  _fields_ = [("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
              ("stage", VkPipelineShaderStageCreateInfo), ("layout", VkHandle),
              ("basePipelineHandle", VkHandle), ("basePipelineIndex", ctypes.c_int32)]

class VkDescriptorPoolSize(ctypes.Structure):
  _fields_ = [("type", ctypes.c_uint32), ("descriptorCount", ctypes.c_uint32)]

class VkDescriptorPoolCreateInfo(ctypes.Structure):
  _fields_ = [("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
              ("maxSets", ctypes.c_uint32), ("poolSizeCount", ctypes.c_uint32),
              ("pPoolSizes", ctypes.POINTER(VkDescriptorPoolSize))]

class VkDescriptorSetAllocateInfo(ctypes.Structure):
  _fields_ = [("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p), ("descriptorPool", VkHandle),
              ("descriptorSetCount", ctypes.c_uint32), ("pSetLayouts", ctypes.POINTER(VkHandle))]

class VkDescriptorBufferInfo(ctypes.Structure):
  _fields_ = [("buffer", VkHandle), ("offset", ctypes.c_uint64), ("range", ctypes.c_uint64)]

class VkWriteDescriptorSet(ctypes.Structure):
  _fields_ = [("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p), ("dstSet", VkHandle),
              ("dstBinding", ctypes.c_uint32), ("dstArrayElement", ctypes.c_uint32),
              ("descriptorCount", ctypes.c_uint32), ("descriptorType", ctypes.c_uint32),
              ("pImageInfo", ctypes.c_void_p), ("pBufferInfo", ctypes.POINTER(VkDescriptorBufferInfo)),
              ("pTexelBufferView", ctypes.c_void_p)]

class VkCommandPoolCreateInfo(ctypes.Structure):
  _fields_ = [("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
              ("queueFamilyIndex", ctypes.c_uint32)]

class VkCommandBufferAllocateInfo(ctypes.Structure):
  _fields_ = [("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p), ("commandPool", VkHandle),
              ("level", ctypes.c_uint32), ("commandBufferCount", ctypes.c_uint32)]

class VkCommandBufferBeginInfo(ctypes.Structure):
  _fields_ = [("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
              ("pInheritanceInfo", ctypes.c_void_p)]

class VkSubmitInfo(ctypes.Structure):
  _fields_ = [("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p),
              ("waitSemaphoreCount", ctypes.c_uint32), ("pWaitSemaphores", ctypes.c_void_p),
              ("pWaitDstStageMask", ctypes.c_void_p),
              ("commandBufferCount", ctypes.c_uint32), ("pCommandBuffers", ctypes.POINTER(ctypes.c_void_p)),
              ("signalSemaphoreCount", ctypes.c_uint32), ("pSignalSemaphores", ctypes.c_void_p)]

class VkFenceCreateInfo(ctypes.Structure):
  _fields_ = [("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32)]

class VkQueryPoolCreateInfo(ctypes.Structure):
  _fields_ = [("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
              ("queryType", ctypes.c_uint32), ("queryCount", ctypes.c_uint32), ("pipelineStatistics", ctypes.c_uint32)]

class VkMemoryBarrier(ctypes.Structure):
  _fields_ = [("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p), ("srcAccessMask", ctypes.c_uint32), ("dstAccessMask", ctypes.c_uint32)]

def _vk_check(res:int, msg:str="Vulkan error"):
  if res != 0: raise RuntimeError(f"{msg}: {res}")

class _VK:
  def __init__(self):
    self.lib = c.DLL('vulkan', 'vulkan')
    def fn(name:str, restype, *argtypes):
      f = getattr(self.lib, name)
      f.restype, f.argtypes = restype, argtypes
      return f

    self.vkCreateInstance = fn('vkCreateInstance', ctypes.c_int, ctypes.POINTER(VkInstanceCreateInfo),
                               ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))
    self.vkDestroyInstance = fn('vkDestroyInstance', None, ctypes.c_void_p, ctypes.c_void_p)
    self.vkEnumeratePhysicalDevices = fn('vkEnumeratePhysicalDevices', ctypes.c_int, ctypes.c_void_p,
                                         ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_void_p))
    self.vkGetPhysicalDeviceProperties = fn('vkGetPhysicalDeviceProperties', None, ctypes.c_void_p, ctypes.c_void_p)
    self.vkGetPhysicalDeviceMemoryProperties = fn('vkGetPhysicalDeviceMemoryProperties', None, ctypes.c_void_p,
                                                  ctypes.POINTER(VkPhysicalDeviceMemoryProperties))
    self.vkGetPhysicalDeviceQueueFamilyProperties = fn('vkGetPhysicalDeviceQueueFamilyProperties', None, ctypes.c_void_p,
                                                       ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(VkQueueFamilyProperties))
    self.vkCreateDevice = fn('vkCreateDevice', ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(VkDeviceCreateInfo),
                             ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))
    self.vkDestroyDevice = fn('vkDestroyDevice', None, ctypes.c_void_p, ctypes.c_void_p)
    self.vkGetDeviceQueue = fn('vkGetDeviceQueue', None, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p))
    self.vkDeviceWaitIdle = fn('vkDeviceWaitIdle', ctypes.c_int, ctypes.c_void_p)
    self.vkCreateBuffer = fn('vkCreateBuffer', ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(VkBufferCreateInfo),
                             ctypes.c_void_p, ctypes.POINTER(VkHandle))
    self.vkDestroyBuffer = fn('vkDestroyBuffer', None, ctypes.c_void_p, VkHandle, ctypes.c_void_p)
    self.vkGetBufferMemoryRequirements = fn('vkGetBufferMemoryRequirements', None, ctypes.c_void_p, VkHandle,
                                            ctypes.POINTER(VkMemoryRequirements))
    self.vkAllocateMemory = fn('vkAllocateMemory', ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(VkMemoryAllocateInfo),
                               ctypes.c_void_p, ctypes.POINTER(VkHandle))
    self.vkFreeMemory = fn('vkFreeMemory', None, ctypes.c_void_p, VkHandle, ctypes.c_void_p)
    self.vkBindBufferMemory = fn('vkBindBufferMemory', ctypes.c_int, ctypes.c_void_p, VkHandle, VkHandle, ctypes.c_uint64)
    self.vkMapMemory = fn('vkMapMemory', ctypes.c_int, ctypes.c_void_p, VkHandle, ctypes.c_uint64, ctypes.c_uint64,
                          ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p))
    self.vkUnmapMemory = fn('vkUnmapMemory', None, ctypes.c_void_p, VkHandle)
    self.vkCreateShaderModule = fn('vkCreateShaderModule', ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(VkShaderModuleCreateInfo),
                                   ctypes.c_void_p, ctypes.POINTER(VkHandle))
    self.vkDestroyShaderModule = fn('vkDestroyShaderModule', None, ctypes.c_void_p, VkHandle, ctypes.c_void_p)
    self.vkCreateDescriptorSetLayout = fn('vkCreateDescriptorSetLayout', ctypes.c_int, ctypes.c_void_p,
                                         ctypes.POINTER(VkDescriptorSetLayoutCreateInfo), ctypes.c_void_p, ctypes.POINTER(VkHandle))
    self.vkDestroyDescriptorSetLayout = fn('vkDestroyDescriptorSetLayout', None, ctypes.c_void_p, VkHandle, ctypes.c_void_p)
    self.vkCreatePipelineLayout = fn('vkCreatePipelineLayout', ctypes.c_int, ctypes.c_void_p,
                                     ctypes.POINTER(VkPipelineLayoutCreateInfo), ctypes.c_void_p, ctypes.POINTER(VkHandle))
    self.vkDestroyPipelineLayout = fn('vkDestroyPipelineLayout', None, ctypes.c_void_p, VkHandle, ctypes.c_void_p)
    self.vkCreateComputePipelines = fn('vkCreateComputePipelines', ctypes.c_int, ctypes.c_void_p, VkHandle, ctypes.c_uint32,
                                       ctypes.POINTER(VkComputePipelineCreateInfo), ctypes.c_void_p, ctypes.POINTER(VkHandle))
    self.vkDestroyPipeline = fn('vkDestroyPipeline', None, ctypes.c_void_p, VkHandle, ctypes.c_void_p)
    self.vkCreateDescriptorPool = fn('vkCreateDescriptorPool', ctypes.c_int, ctypes.c_void_p,
                                     ctypes.POINTER(VkDescriptorPoolCreateInfo), ctypes.c_void_p, ctypes.POINTER(VkHandle))
    self.vkDestroyDescriptorPool = fn('vkDestroyDescriptorPool', None, ctypes.c_void_p, VkHandle, ctypes.c_void_p)
    self.vkAllocateDescriptorSets = fn('vkAllocateDescriptorSets', ctypes.c_int, ctypes.c_void_p,
                                       ctypes.POINTER(VkDescriptorSetAllocateInfo), ctypes.POINTER(VkHandle))
    self.vkResetDescriptorPool = fn('vkResetDescriptorPool', ctypes.c_int, ctypes.c_void_p, VkHandle, ctypes.c_uint32)
    self.vkUpdateDescriptorSets = fn('vkUpdateDescriptorSets', None, ctypes.c_void_p, ctypes.c_uint32,
                                     ctypes.POINTER(VkWriteDescriptorSet), ctypes.c_uint32, ctypes.c_void_p)
    self.vkCreateCommandPool = fn('vkCreateCommandPool', ctypes.c_int, ctypes.c_void_p,
                                  ctypes.POINTER(VkCommandPoolCreateInfo), ctypes.c_void_p, ctypes.POINTER(VkHandle))
    self.vkDestroyCommandPool = fn('vkDestroyCommandPool', None, ctypes.c_void_p, VkHandle, ctypes.c_void_p)
    self.vkAllocateCommandBuffers = fn('vkAllocateCommandBuffers', ctypes.c_int, ctypes.c_void_p,
                                       ctypes.POINTER(VkCommandBufferAllocateInfo), ctypes.POINTER(ctypes.c_void_p))
    self.vkResetCommandBuffer = fn('vkResetCommandBuffer', ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32)
    self.vkBeginCommandBuffer = fn('vkBeginCommandBuffer', ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(VkCommandBufferBeginInfo))
    self.vkEndCommandBuffer = fn('vkEndCommandBuffer', ctypes.c_int, ctypes.c_void_p)
    self.vkCmdBindPipeline = fn('vkCmdBindPipeline', None, ctypes.c_void_p, ctypes.c_uint32, VkHandle)
    self.vkCmdBindDescriptorSets = fn('vkCmdBindDescriptorSets', None, ctypes.c_void_p, ctypes.c_uint32, VkHandle,
                                      ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(VkHandle), ctypes.c_uint32, ctypes.c_void_p)
    self.vkCmdPushConstants = fn('vkCmdPushConstants', None, ctypes.c_void_p, VkHandle, ctypes.c_uint32,
                                 ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p)
    self.vkCmdPipelineBarrier = fn('vkCmdPipelineBarrier', None, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                                   ctypes.c_uint32, ctypes.POINTER(VkMemoryBarrier), ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32,
                                   ctypes.c_void_p)
    self.vkCmdDispatch = fn('vkCmdDispatch', None, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32)
    self.vkQueueSubmit = fn('vkQueueSubmit', ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32,
                            ctypes.POINTER(VkSubmitInfo), VkHandle)
    self.vkCreateFence = fn('vkCreateFence', ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(VkFenceCreateInfo),
                            ctypes.c_void_p, ctypes.POINTER(VkHandle))
    self.vkDestroyFence = fn('vkDestroyFence', None, ctypes.c_void_p, VkHandle, ctypes.c_void_p)
    self.vkResetFences = fn('vkResetFences', ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(VkHandle))
    self.vkWaitForFences = fn('vkWaitForFences', ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32,
                              ctypes.POINTER(VkHandle), ctypes.c_uint32, ctypes.c_uint64)
    self.vkCreateQueryPool = fn('vkCreateQueryPool', ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(VkQueryPoolCreateInfo),
                                ctypes.c_void_p, ctypes.POINTER(VkHandle))
    self.vkDestroyQueryPool = fn('vkDestroyQueryPool', None, ctypes.c_void_p, VkHandle, ctypes.c_void_p)
    self.vkCmdResetQueryPool = fn('vkCmdResetQueryPool', None, ctypes.c_void_p, VkHandle, ctypes.c_uint32, ctypes.c_uint32)
    self.vkCmdWriteTimestamp = fn('vkCmdWriteTimestamp', None, ctypes.c_void_p, ctypes.c_uint32, VkHandle, ctypes.c_uint32)
    self.vkGetQueryPoolResults = fn('vkGetQueryPoolResults', ctypes.c_int, ctypes.c_void_p, VkHandle, ctypes.c_uint32,
                                    ctypes.c_uint32, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32)

# launches recorded into one command buffer before it is submitted
VK_MAX_BATCH = 64
# storage buffers per kernel are capped by DEVICE_MAX_BUFS, leave headroom
VK_MAX_BUFS_PER_LAUNCH = 16

class _VKFrame:
  """One command buffer with its fence and descriptor pool. The device cycles through these so the CPU records while the GPU runs."""
  def __init__(self, dev:'VKDevice'):
    vk = dev.vk
    cb_info = VkCommandBufferAllocateInfo(40, None, dev.cmd_pool, 0, 1)
    self.cmd_buf = ctypes.c_void_p()
    _vk_check(vk.vkAllocateCommandBuffers(dev.vk_dev, ctypes.byref(cb_info), ctypes.byref(self.cmd_buf)), "vkAllocateCommandBuffers")
    self.fence = VkHandle()
    _vk_check(vk.vkCreateFence(dev.vk_dev, ctypes.byref(VkFenceCreateInfo(8, None, 0)), None, ctypes.byref(self.fence)), "vkCreateFence")
    pool_size = VkDescriptorPoolSize(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_MAX_BATCH * VK_MAX_BUFS_PER_LAUNCH)
    dp_info = VkDescriptorPoolCreateInfo(33, None, 0, VK_MAX_BATCH, 1, ctypes.pointer(pool_size))
    self.desc_pool = VkHandle()
    _vk_check(vk.vkCreateDescriptorPool(dev.vk_dev, ctypes.byref(dp_info), None, ctypes.byref(self.desc_pool)), "vkCreateDescriptorPool")
    self.recording, self.submitted, self.launches = False, False, 0

class VKProgram(Program['VKDevice']):
  def __init__(self, dev:'VKDevice', obj:TinyELF, links=None):
    self.dev, self.name, self.signature = dev, obj.name, obj.signature
    vk = dev.vk

    buf_count = sum(1 for _, a, _, _ in self.signature if a is not AddrSpace.ALU)
    self.alu_sig = [(i, dtype) for i, (_, a, dtype, _) in enumerate(self.signature) if a is AddrSpace.ALU]

    # Shader module
    code_buf = ctypes.create_string_buffer(obj.lib, len(obj.lib))
    sm_info = VkShaderModuleCreateInfo(16, None, 0, len(obj.lib), ctypes.cast(code_buf, ctypes.c_void_p))
    self.shader = VkHandle()
    _vk_check(vk.vkCreateShaderModule(dev.vk_dev, ctypes.byref(sm_info), None, ctypes.byref(self.shader)), "vkCreateShaderModule")

    # Descriptor set layout
    bindings = (VkDescriptorSetLayoutBinding * buf_count)(
      *[VkDescriptorSetLayoutBinding(b, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, None) for b in range(buf_count)]
    ) if buf_count else None
    dsl_info = VkDescriptorSetLayoutCreateInfo(32, None, 0, buf_count, bindings)
    self.dsl = VkHandle()
    _vk_check(vk.vkCreateDescriptorSetLayout(dev.vk_dev, ctypes.byref(dsl_info), None, ctypes.byref(self.dsl)), "vkCreateDescriptorSetLayout")

    # Pipeline layout
    pc_range = VkPushConstantRange(VK_SHADER_STAGE_COMPUTE_BIT, 0, 4 * len(self.alu_sig)) if self.alu_sig else None
    pl_info = VkPipelineLayoutCreateInfo(30, None, 0, 1, ctypes.pointer(self.dsl),
                                         1 if pc_range else 0, ctypes.pointer(pc_range) if pc_range else None)
    self.pipe_layout = VkHandle()
    _vk_check(vk.vkCreatePipelineLayout(dev.vk_dev, ctypes.byref(pl_info), None, ctypes.byref(self.pipe_layout)), "vkCreatePipelineLayout")

    # Compute pipeline
    stage = VkPipelineShaderStageCreateInfo(18, None, 0, VK_SHADER_STAGE_COMPUTE_BIT, self.shader, b"main", None)
    cp_info = VkComputePipelineCreateInfo(29, None, 0, stage, self.pipe_layout, 0, 0)
    self.pipeline = VkHandle()
    _vk_check(vk.vkCreateComputePipelines(dev.vk_dev, 0, 1, ctypes.byref(cp_info), None, ctypes.byref(self.pipeline)), "vkCreateComputePipelines")

  @suppress_finalizing
  def __del__(self):
    vk = self.dev.vk
    # the pipeline may be referenced by recorded or in-flight command buffers
    self.dev.synchronize()
    if hasattr(self, "pipeline"): vk.vkDestroyPipeline(self.dev.vk_dev, self.pipeline, None)
    if hasattr(self, "pipe_layout"): vk.vkDestroyPipelineLayout(self.dev.vk_dev, self.pipe_layout, None)
    if hasattr(self, "dsl"): vk.vkDestroyDescriptorSetLayout(self.dev.vk_dev, self.dsl, None)
    if hasattr(self, "shader"): vk.vkDestroyShaderModule(self.dev.vk_dev, self.shader, None)

  def __call__(self, *args, global_size:tuple[int,int,int]=(1,1,1), local_size:tuple[int,int,int]=(1,1,1), wait=False, **kw) -> float|None:
    vk, dev = self.dev.vk, self.dev
    # timed launches run alone so the timestamps only cover this kernel
    if wait: dev.synchronize()
    frame = dev.recording_frame()
    bufs = [arg for (_, a, _, _), arg in zip(self.signature, args) if a is not AddrSpace.ALU]
    if bufs:
      # each launch gets its own descriptor set: a set bound in a pending command buffer must not be updated
      desc_set = VkHandle()
      ds_info = VkDescriptorSetAllocateInfo(34, None, frame.desc_pool, 1, ctypes.pointer(self.dsl))
      _vk_check(vk.vkAllocateDescriptorSets(dev.vk_dev, ctypes.byref(ds_info), ctypes.byref(desc_set)), "vkAllocateDescriptorSets")
      buf_infos = (VkDescriptorBufferInfo * len(bufs))(*[VkDescriptorBufferInfo(b[0], 0, b[3]) for b in bufs])
      writes = (VkWriteDescriptorSet * len(bufs))(
        *[VkWriteDescriptorSet(35, None, desc_set, idx, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                               None, ctypes.pointer(buf_infos[idx]), None) for idx in range(len(bufs))]
      )
      vk.vkUpdateDescriptorSets(dev.vk_dev, len(bufs), writes, 0, None)

    cmd = frame.cmd_buf
    vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, self.pipeline)
    if bufs:
      vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, self.pipe_layout, 0, 1, ctypes.byref(desc_set), 0, None)
    if self.alu_sig:
      packed = b"".join(struct.pack("<f" if dt in dtypes.floats else "<I" if dt in dtypes.uints else "<i",
                                    float(args[i]) if dt in dtypes.floats else int(args[i])) for i, dt in self.alu_sig)
      pc_buf = ctypes.create_string_buffer(packed, len(packed))
      vk.vkCmdPushConstants(cmd, self.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, len(packed), pc_buf)
    if wait:
      vk.vkCmdResetQueryPool(cmd, dev.query_pool, 0, 2)
      vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, dev.query_pool, 0)
    vk.vkCmdDispatch(cmd, *global_size)
    if wait:
      vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, dev.query_pool, 1)
    # the next kernel in the batch may read what this one wrote
    vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                            ctypes.byref(dev.compute_barrier), 0, None, 0, None)
    frame.launches += 1

    if wait:
      dev.synchronize()
      ts = (ctypes.c_uint64 * 2)()
      _vk_check(vk.vkGetQueryPoolResults(dev.vk_dev, dev.query_pool, 0, 2, ctypes.sizeof(ts), ts, 8,
                                         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "vkGetQueryPoolResults")
      return ((ts[1] - ts[0]) * dev.timestamp_period) / 1e9
    if frame.launches >= VK_MAX_BATCH: dev.submit()
    return None

class VKAllocator(Allocator['VKDevice']):
  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    vk, dev = self.dev.vk, self.dev
    sz = max(round_up(size, 4), 4)
    buf = VkHandle()
    b_info = VkBufferCreateInfo(12, None, 0, sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0, 0, None)
    _vk_check(vk.vkCreateBuffer(dev.vk_dev, ctypes.byref(b_info), None, ctypes.byref(buf)), "vkCreateBuffer")
    reqs = VkMemoryRequirements()
    vk.vkGetBufferMemoryRequirements(dev.vk_dev, buf, ctypes.byref(reqs))
    mem_idx = dev.find_memory_type(reqs.memoryTypeBits)
    mem = VkHandle()
    m_info = VkMemoryAllocateInfo(5, None, reqs.size, mem_idx)
    _vk_check(vk.vkAllocateMemory(dev.vk_dev, ctypes.byref(m_info), None, ctypes.byref(mem)), "vkAllocateMemory")
    _vk_check(vk.vkBindBufferMemory(dev.vk_dev, buf, mem, 0), "vkBindBufferMemory")
    mapped = ctypes.c_void_p()
    _vk_check(vk.vkMapMemory(dev.vk_dev, mem, 0, sz, 0, ctypes.byref(mapped)), "vkMapMemory")
    return BufferStorage((buf.value, mem.value, mapped.value, sz))

  def _copyin(self, dest:tuple[int, int, int, int], src:memoryview):
    if src.nbytes:
      # the mapped memory may still be read by an in-flight kernel
      self.dev.synchronize()
      buf = (ctypes.c_char * src.nbytes).from_buffer_copy(src) if src.readonly else from_mv(src)
      ctypes.memmove(dest[2], buf, src.nbytes)

  def _copyout(self, dest:memoryview, src:tuple[int, int, int, int]):
    if dest.nbytes:
      self.dev.synchronize()
      ctypes.memmove(from_mv(dest), src[2], dest.nbytes)

  def _free(self, storage:BufferStorage, options:BufferSpec):
    vk, dev = self.dev.vk, self.dev
    # the buffer may be referenced by recorded or in-flight command buffers
    dev.synchronize()
    buf, mem, _, _ = storage.buf
    vk.vkUnmapMemory(dev.vk_dev, mem)
    vk.vkDestroyBuffer(dev.vk_dev, buf, None)
    vk.vkFreeMemory(dev.vk_dev, mem, None)

class VKDevice(Compiled):
  renderers = [VKRenderer]
  def __init__(self, device:str):
    self.vk = vk = _VK()
    app = VkApplicationInfo(0, None, b"tinygrad", 1, b"tinygrad", 1, VK_API_VERSION_1_2)
    inst_info = VkInstanceCreateInfo(1, None, 0, ctypes.pointer(app), 0, None, 0, None)
    self.instance = ctypes.c_void_p()
    _vk_check(vk.vkCreateInstance(ctypes.byref(inst_info), None, ctypes.byref(self.instance)), "vkCreateInstance")

    cnt = ctypes.c_uint32()
    _vk_check(vk.vkEnumeratePhysicalDevices(self.instance, ctypes.byref(cnt), None), "vkEnumeratePhysicalDevices")
    if cnt.value == 0: raise RuntimeError("No Vulkan physical devices found")
    pdevs = (ctypes.c_void_p * cnt.value)()
    _vk_check(vk.vkEnumeratePhysicalDevices(self.instance, ctypes.byref(cnt), pdevs), "vkEnumeratePhysicalDevices")

    # Prefer discrete/integrated GPUs over CPU (Lavapipe)
    def dev_prio(pd):
      props = (ctypes.c_uint32 * 256)()
      vk.vkGetPhysicalDeviceProperties(pd, props)
      return {2: 0, 1: 1, 3: 2, 4: 3, 0: 4}.get(props[4], 5)
    sorted_pdevs = sorted(list(pdevs), key=dev_prio)
    self.device_id = int(idx) if ":" in device and (idx := device.split(":")[1]).isdigit() else 0
    self.phys_dev = ctypes.c_void_p(sorted_pdevs[self.device_id % len(sorted_pdevs)])

    props_buf = (ctypes.c_uint32 * 256)()
    vk.vkGetPhysicalDeviceProperties(self.phys_dev, props_buf)
    self.timestamp_period = struct.unpack("<f", bytes(props_buf)[720:724])[0] or 1.0

    self.mem_props = VkPhysicalDeviceMemoryProperties()
    vk.vkGetPhysicalDeviceMemoryProperties(self.phys_dev, ctypes.byref(self.mem_props))

    q_cnt = ctypes.c_uint32()
    vk.vkGetPhysicalDeviceQueueFamilyProperties(self.phys_dev, ctypes.byref(q_cnt), None)
    q_props = (VkQueueFamilyProperties * q_cnt.value)()
    vk.vkGetPhysicalDeviceQueueFamilyProperties(self.phys_dev, ctypes.byref(q_cnt), q_props)
    self.q_family = next(i for i, q in enumerate(q_props) if q.queueFlags & VK_QUEUE_COMPUTE_BIT)

    prio = ctypes.c_float(1.0)
    q_info = VkDeviceQueueCreateInfo(2, None, 0, self.q_family, 1, ctypes.pointer(prio))
    dev_info = VkDeviceCreateInfo(3, None, 0, 1, ctypes.pointer(q_info), 0, None, 0, None, None)
    self.vk_dev = ctypes.c_void_p()
    _vk_check(vk.vkCreateDevice(self.phys_dev, ctypes.byref(dev_info), None, ctypes.byref(self.vk_dev)), "vkCreateDevice")
    self.queue = ctypes.c_void_p()
    vk.vkGetDeviceQueue(self.vk_dev, self.q_family, 0, ctypes.byref(self.queue))

    cp_info = VkCommandPoolCreateInfo(39, None, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, self.q_family)
    self.cmd_pool = VkHandle()
    _vk_check(vk.vkCreateCommandPool(self.vk_dev, ctypes.byref(cp_info), None, ctypes.byref(self.cmd_pool)), "vkCreateCommandPool")

    self.frames = [_VKFrame(self) for _ in range(2)]
    self.frame_idx = 0
    self.compute_barrier = VkMemoryBarrier(46, None, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT)
    # makes kernel writes visible to the host before the fence signals
    self.host_barrier = VkMemoryBarrier(46, None, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT)

    qp_info = VkQueryPoolCreateInfo(11, None, 0, VK_QUERY_TYPE_TIMESTAMP, 2, 0)
    self.query_pool = VkHandle()
    _vk_check(vk.vkCreateQueryPool(self.vk_dev, ctypes.byref(qp_info), None, ctypes.byref(self.query_pool)), "vkCreateQueryPool")

    super().__init__(device, VKAllocator(self), VKProgram)

  def find_memory_type(self, type_bits:int) -> int:
    for req in (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT):
      for i in range(self.mem_props.memoryTypeCount):
        if (type_bits & (1 << i)) and (self.mem_props.memoryTypes[i].propertyFlags & req) == req:
          return i
    raise RuntimeError("No suitable host-visible Vulkan memory type found")

  def _wait(self, frame:_VKFrame):
    if frame.submitted:
      _vk_check(self.vk.vkWaitForFences(self.vk_dev, 1, ctypes.byref(frame.fence), 1, 0xFFFFFFFFFFFFFFFF), "vkWaitForFences")
      _vk_check(self.vk.vkResetFences(self.vk_dev, 1, ctypes.byref(frame.fence)), "vkResetFences")
      frame.submitted = False

  def recording_frame(self) -> _VKFrame:
    frame = self.frames[self.frame_idx]
    if not frame.recording:
      # reuse the frame only after the GPU is done with its command buffer and descriptor sets
      self._wait(frame)
      _vk_check(self.vk.vkResetDescriptorPool(self.vk_dev, frame.desc_pool, 0), "vkResetDescriptorPool")
      _vk_check(self.vk.vkResetCommandBuffer(frame.cmd_buf, 0), "vkResetCommandBuffer")
      begin_info = VkCommandBufferBeginInfo(42, None, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, None)
      _vk_check(self.vk.vkBeginCommandBuffer(frame.cmd_buf, ctypes.byref(begin_info)), "vkBeginCommandBuffer")
      frame.recording, frame.launches = True, 0
    return frame

  def submit(self):
    frame = self.frames[self.frame_idx]
    if not frame.recording or frame.launches == 0: return
    vk = self.vk
    vk.vkCmdPipelineBarrier(frame.cmd_buf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                            ctypes.byref(self.host_barrier), 0, None, 0, None)
    _vk_check(vk.vkEndCommandBuffer(frame.cmd_buf), "vkEndCommandBuffer")
    submit = VkSubmitInfo(4, None, 0, None, None, 1, ctypes.pointer(frame.cmd_buf), 0, None)
    _vk_check(vk.vkQueueSubmit(self.queue, 1, ctypes.byref(submit), frame.fence), "vkQueueSubmit")
    frame.recording, frame.submitted = False, True
    self.frame_idx = (self.frame_idx + 1) % len(self.frames)

  def synchronize(self, timeout:int|None=None):
    self.submit()
    for frame in self.frames: self._wait(frame)

  def finalize(self):
    self.synchronize()
    super().finalize()
    vk = self.vk
    vk.vkDestroyQueryPool(self.vk_dev, self.query_pool, None)
    for frame in self.frames:
      vk.vkDestroyFence(self.vk_dev, frame.fence, None)
      vk.vkDestroyDescriptorPool(self.vk_dev, frame.desc_pool, None)
    vk.vkDestroyCommandPool(self.vk_dev, self.cmd_pool, None)
    vk.vkDestroyDevice(self.vk_dev, None)
    vk.vkDestroyInstance(self.instance, None)
