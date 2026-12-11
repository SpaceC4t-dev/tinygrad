import ctypes, struct, collections, time
from tinygrad.device import BufferStorage, Compiled, Allocator, BufferSpec, Program
from tinygrad.renderer import TinyELF
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.renderer.glsl import VKRenderer
from tinygrad.helpers import round_up, suppress_finalizing, from_mv, getenv, unwrap
from tinygrad.runtime.support import c
from tinygrad.runtime.support.memory import TLSFAllocator
from tinygrad.codegen.rangeify import DEVICE_MAX_BUFS

VkHandle = ctypes.c_uint64

# Vulkan constants
VK_API_VERSION_1_2 = (1 << 22) | (2 << 12)
VK_QUEUE_COMPUTE_BIT = 0x2
VK_BUFFER_USAGE_TRANSFER_SRC_BIT = 0x1
VK_BUFFER_USAGE_TRANSFER_DST_BIT = 0x2
VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x80
VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 0x1
VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x2
VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x4
VK_MEMORY_PROPERTY_HOST_CACHED_BIT = 0x8
# AMD device coherent/uncached types, slow for normal use
VK_MEMORY_PROPERTY_AMD_MASK = 0xC0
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
VK_PIPELINE_STAGE_TRANSFER_BIT = 0x1000
VK_PIPELINE_STAGE_HOST_BIT = 0x4000
VK_ACCESS_SHADER_READ_BIT = 0x20
VK_ACCESS_SHADER_WRITE_BIT = 0x40
VK_ACCESS_TRANSFER_READ_BIT = 0x800
VK_ACCESS_TRANSFER_WRITE_BIT = 0x1000
VK_ACCESS_HOST_READ_BIT = 0x2000

# buffers are sub-allocated from chunks of device memory, drivers cap the number of vkAllocateMemory calls (maxMemoryAllocationCount)
VK_CHUNK_SIZE = 256 << 20
# buffers this large get their own allocation
VK_DEDICATED_MIN = VK_CHUNK_SIZE // 4
VK_STAGING_SIZE = 64 << 20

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

class VkPhysicalDeviceLimits(ctypes.Structure):
  _fields_ = [("maxImageDimension1D", ctypes.c_uint32), ("maxImageDimension2D", ctypes.c_uint32), ("maxImageDimension3D", ctypes.c_uint32),
              ("maxImageDimensionCube", ctypes.c_uint32), ("maxImageArrayLayers", ctypes.c_uint32),
              ("maxTexelBufferElements", ctypes.c_uint32), ("maxUniformBufferRange", ctypes.c_uint32),
              ("maxStorageBufferRange", ctypes.c_uint32), ("maxPushConstantsSize", ctypes.c_uint32),
              ("maxMemoryAllocationCount", ctypes.c_uint32), ("maxSamplerAllocationCount", ctypes.c_uint32),
              ("bufferImageGranularity", ctypes.c_uint64), ("sparseAddressSpaceSize", ctypes.c_uint64),
              ("maxBoundDescriptorSets", ctypes.c_uint32), ("maxPerStageDescriptorSamplers", ctypes.c_uint32),
              ("maxPerStageDescriptorUniformBuffers", ctypes.c_uint32), ("maxPerStageDescriptorStorageBuffers", ctypes.c_uint32),
              ("maxPerStageDescriptorSampledImages", ctypes.c_uint32), ("maxPerStageDescriptorStorageImages", ctypes.c_uint32),
              ("maxPerStageDescriptorInputAttachments", ctypes.c_uint32), ("maxPerStageResources", ctypes.c_uint32),
              ("maxDescriptorSetSamplers", ctypes.c_uint32), ("maxDescriptorSetUniformBuffers", ctypes.c_uint32),
              ("maxDescriptorSetUniformBuffersDynamic", ctypes.c_uint32), ("maxDescriptorSetStorageBuffers", ctypes.c_uint32),
              ("maxDescriptorSetStorageBuffersDynamic", ctypes.c_uint32), ("maxDescriptorSetSampledImages", ctypes.c_uint32),
              ("maxDescriptorSetStorageImages", ctypes.c_uint32), ("maxDescriptorSetInputAttachments", ctypes.c_uint32),
              ("maxVertexInputAttributes", ctypes.c_uint32), ("maxVertexInputBindings", ctypes.c_uint32),
              ("maxVertexInputAttributeOffset", ctypes.c_uint32), ("maxVertexInputBindingStride", ctypes.c_uint32),
              ("maxVertexOutputComponents", ctypes.c_uint32), ("maxTessellationGenerationLevel", ctypes.c_uint32),
              ("maxTessellationPatchSize", ctypes.c_uint32), ("maxTessellationControlPerVertexInputComponents", ctypes.c_uint32),
              ("maxTessellationControlPerVertexOutputComponents", ctypes.c_uint32),
              ("maxTessellationControlPerPatchOutputComponents", ctypes.c_uint32),
              ("maxTessellationControlTotalOutputComponents", ctypes.c_uint32), ("maxTessellationEvaluationInputComponents", ctypes.c_uint32),
              ("maxTessellationEvaluationOutputComponents", ctypes.c_uint32), ("maxGeometryShaderInvocations", ctypes.c_uint32),
              ("maxGeometryInputComponents", ctypes.c_uint32), ("maxGeometryOutputComponents", ctypes.c_uint32),
              ("maxGeometryOutputVertices", ctypes.c_uint32), ("maxGeometryTotalOutputComponents", ctypes.c_uint32),
              ("maxFragmentInputComponents", ctypes.c_uint32), ("maxFragmentOutputAttachments", ctypes.c_uint32),
              ("maxFragmentDualSrcAttachments", ctypes.c_uint32), ("maxFragmentCombinedOutputResources", ctypes.c_uint32),
              ("maxComputeSharedMemorySize", ctypes.c_uint32), ("maxComputeWorkGroupCount", ctypes.c_uint32 * 3),
              ("maxComputeWorkGroupInvocations", ctypes.c_uint32), ("maxComputeWorkGroupSize", ctypes.c_uint32 * 3),
              ("subPixelPrecisionBits", ctypes.c_uint32), ("subTexelPrecisionBits", ctypes.c_uint32), ("mipmapPrecisionBits", ctypes.c_uint32),
              ("maxDrawIndexedIndexValue", ctypes.c_uint32), ("maxDrawIndirectCount", ctypes.c_uint32), ("maxSamplerLodBias", ctypes.c_float),
              ("maxSamplerAnisotropy", ctypes.c_float), ("maxViewports", ctypes.c_uint32), ("maxViewportDimensions", ctypes.c_uint32 * 2),
              ("viewportBoundsRange", ctypes.c_float * 2), ("viewportSubPixelBits", ctypes.c_uint32),
              ("minMemoryMapAlignment", ctypes.c_size_t), ("minTexelBufferOffsetAlignment", ctypes.c_uint64),
              ("minUniformBufferOffsetAlignment", ctypes.c_uint64), ("minStorageBufferOffsetAlignment", ctypes.c_uint64),
              ("minTexelOffset", ctypes.c_int32), ("maxTexelOffset", ctypes.c_uint32), ("minTexelGatherOffset", ctypes.c_int32),
              ("maxTexelGatherOffset", ctypes.c_uint32), ("minInterpolationOffset", ctypes.c_float),
              ("maxInterpolationOffset", ctypes.c_float), ("subPixelInterpolationOffsetBits", ctypes.c_uint32),
              ("maxFramebufferWidth", ctypes.c_uint32), ("maxFramebufferHeight", ctypes.c_uint32), ("maxFramebufferLayers", ctypes.c_uint32),
              ("framebufferColorSampleCounts", ctypes.c_uint32), ("framebufferDepthSampleCounts", ctypes.c_uint32),
              ("framebufferStencilSampleCounts", ctypes.c_uint32), ("framebufferNoAttachmentsSampleCounts", ctypes.c_uint32),
              ("maxColorAttachments", ctypes.c_uint32), ("sampledImageColorSampleCounts", ctypes.c_uint32),
              ("sampledImageIntegerSampleCounts", ctypes.c_uint32), ("sampledImageDepthSampleCounts", ctypes.c_uint32),
              ("sampledImageStencilSampleCounts", ctypes.c_uint32), ("storageImageSampleCounts", ctypes.c_uint32),
              ("maxSampleMaskWords", ctypes.c_uint32), ("timestampComputeAndGraphics", ctypes.c_uint32), ("timestampPeriod", ctypes.c_float),
              ("maxClipDistances", ctypes.c_uint32), ("maxCullDistances", ctypes.c_uint32),
              ("maxCombinedClipAndCullDistances", ctypes.c_uint32), ("discreteQueuePriorities", ctypes.c_uint32),
              ("pointSizeRange", ctypes.c_float * 2), ("lineWidthRange", ctypes.c_float * 2), ("pointSizeGranularity", ctypes.c_float),
              ("lineWidthGranularity", ctypes.c_float), ("strictLines", ctypes.c_uint32), ("standardSampleLocations", ctypes.c_uint32),
              ("optimalBufferCopyOffsetAlignment", ctypes.c_uint64), ("optimalBufferCopyRowPitchAlignment", ctypes.c_uint64),
              ("nonCoherentAtomSize", ctypes.c_uint64)]

class VkPhysicalDeviceSparseProperties(ctypes.Structure):
  _fields_ = [(n, ctypes.c_uint32) for n in ("residencyStandard2DBlockShape", "residencyStandard2DMultisampleBlockShape",
              "residencyStandard3DBlockShape", "residencyAlignedMipSize", "residencyNonResidentStrict")]

class VkPhysicalDeviceProperties(ctypes.Structure):
  _fields_ = [("apiVersion", ctypes.c_uint32), ("driverVersion", ctypes.c_uint32), ("vendorID", ctypes.c_uint32), ("deviceID", ctypes.c_uint32),
              ("deviceType", ctypes.c_uint32), ("deviceName", ctypes.c_char * 256), ("pipelineCacheUUID", ctypes.c_uint8 * 16),
              ("limits", VkPhysicalDeviceLimits), ("sparseProperties", VkPhysicalDeviceSparseProperties)]
assert ctypes.sizeof(VkPhysicalDeviceProperties) == 824 and VkPhysicalDeviceProperties.limits.offset + \
  VkPhysicalDeviceLimits.timestampPeriod.offset == 720, "VkPhysicalDeviceProperties layout mismatch"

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

class VkBufferCopy(ctypes.Structure):
  _fields_ = [("srcOffset", ctypes.c_uint64), ("dstOffset", ctypes.c_uint64), ("size", ctypes.c_uint64)]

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
    self.vkGetPhysicalDeviceProperties = fn('vkGetPhysicalDeviceProperties', None, ctypes.c_void_p, ctypes.POINTER(VkPhysicalDeviceProperties))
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
    self.vkCmdCopyBuffer = fn('vkCmdCopyBuffer', None, ctypes.c_void_p, VkHandle, VkHandle, ctypes.c_uint32, ctypes.POINTER(VkBufferCopy))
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
# storage buffers per kernel, the scheduler splits kernels with more
VK_MAX_BUFS_PER_LAUNCH = DEVICE_MAX_BUFS["VK"]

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
    if 4 * len(self.alu_sig) > dev.limits.maxPushConstantsSize:
      raise RuntimeError(f"{self.name}: {len(self.alu_sig)} scalar args need {4*len(self.alu_sig)} bytes of push constants, "
                         f"max {dev.limits.maxPushConstantsSize}")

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
    st = time.perf_counter()
    frame = dev.recording_frame()
    bufs = [arg for (_, a, _, _), arg in zip(self.signature, args) if a is not AddrSpace.ALU]
    if (big:=max((b[3] for b in bufs), default=0)) > dev.limits.maxStorageBufferRange:
      raise RuntimeError(f"{self.name}: buffer of {big} bytes exceeds maxStorageBufferRange {dev.limits.maxStorageBufferRange}")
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
    if wait and dev.timestamp_bits:
      vk.vkCmdResetQueryPool(cmd, dev.query_pool, 0, 2)
      vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, dev.query_pool, 0)
    vk.vkCmdDispatch(cmd, *global_size)
    if wait and dev.timestamp_bits:
      vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, dev.query_pool, 1)
    # the next kernel in the batch may read what this one wrote
    vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                            ctypes.byref(dev.compute_barrier), 0, None, 0, None)
    frame.launches += 1

    if wait:
      dev.synchronize()
      if not dev.timestamp_bits: return time.perf_counter() - st
      ts = (ctypes.c_uint64 * 2)()
      _vk_check(vk.vkGetQueryPoolResults(dev.vk_dev, dev.query_pool, 0, 2, ctypes.sizeof(ts), ts, 8,
                                         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "vkGetQueryPoolResults")
      # only the low timestampValidBits count, the difference wraps with them
      return (((ts[1] - ts[0]) & ((1 << dev.timestamp_bits) - 1)) * dev.timestamp_period) / 1e9
    if frame.launches >= VK_MAX_BATCH: dev.submit()
    return None

class _VKChunk:
  """A vkAllocateMemory allocation. Shared chunks hand out ranges with a TLSF allocator, dedicated ones hold one buffer."""
  def __init__(self, dev:'VKDevice', size:int, mem_type:int, shared:bool):
    self.size, self.mem_type = size, mem_type
    self.mem = VkHandle()
    _vk_check(dev.vk.vkAllocateMemory(dev.vk_dev, ctypes.byref(VkMemoryAllocateInfo(5, None, size, mem_type)), None, ctypes.byref(self.mem)),
              "vkAllocateMemory")
    self.ptr = 0
    if dev.mem_props.memoryTypes[mem_type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT:
      mapped = ctypes.c_void_p()
      _vk_check(dev.vk.vkMapMemory(dev.vk_dev, self.mem, 0, size, 0, ctypes.byref(mapped)), "vkMapMemory")
      self.ptr = mapped.value or 0
    self.tlsf = TLSFAllocator(size) if shared else None

  def free(self, dev:'VKDevice'): dev.vk.vkFreeMemory(dev.vk_dev, self.mem, None)  # implicitly unmaps

# storage: (vkbuffer, chunk, host pointer or 0, size, offset in chunk)
VKBuf = tuple[int, _VKChunk, int, int, int]

class VKAllocator(Allocator['VKDevice']):
  def __init__(self, dev:'VKDevice'):
    super().__init__(dev)
    self.chunks:dict[int, list[_VKChunk]] = collections.defaultdict(list)
    self.staging:VKBuf|None = None

  def _create(self, size:int, flags:tuple[int, ...], shared:bool) -> VKBuf:
    vk, dev = self.dev.vk, self.dev
    buf = VkHandle()
    usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT
    _vk_check(vk.vkCreateBuffer(dev.vk_dev, ctypes.byref(VkBufferCreateInfo(12, None, 0, size, usage, 0, 0, None)), None, ctypes.byref(buf)),
              "vkCreateBuffer")
    try:
      reqs = VkMemoryRequirements()
      vk.vkGetBufferMemoryRequirements(dev.vk_dev, buf, ctypes.byref(reqs))
      mem_type = dev.find_memory_type(reqs.memoryTypeBits, *flags)
      if not shared or reqs.size >= VK_DEDICATED_MIN: chunk, off = _VKChunk(dev, reqs.size, mem_type, shared=False), 0
      else:
        for chunk in self.chunks[mem_type]:
          try:
            off = unwrap(chunk.tlsf).alloc(reqs.size, reqs.alignment)
            break
          except MemoryError: pass
        else:
          self.chunks[mem_type].append(chunk:=_VKChunk(dev, VK_CHUNK_SIZE, mem_type, shared=True))
          off = unwrap(chunk.tlsf).alloc(reqs.size, reqs.alignment)
      _vk_check(vk.vkBindBufferMemory(dev.vk_dev, buf, chunk.mem, off), "vkBindBufferMemory")
    except BaseException:
      vk.vkDestroyBuffer(dev.vk_dev, buf, None)
      raise
    return (buf.value, chunk, chunk.ptr + off if chunk.ptr else 0, size, off)

  def _release(self, b:VKBuf):
    buf, chunk, _, _, off = b
    self.dev.vk.vkDestroyBuffer(self.dev.vk_dev, buf, None)
    if chunk.tlsf is not None: chunk.tlsf.free(off)
    else: chunk.free(self.dev)

  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    return BufferStorage(self._create(max(round_up(size, 4), 4), (self.dev.buffer_flags,), shared=True))

  def _free(self, storage:BufferStorage, options:BufferSpec):
    # the buffer may be referenced by recorded or in-flight command buffers
    self.dev.synchronize()
    self._release(storage.buf)

  def free_memory(self):
    if self.staging is not None: self._release(self.staging)
    for chunks in self.chunks.values():
      for chunk in chunks: chunk.free(self.dev)
    self.chunks.clear()

  def _copy(self, src:int, dst:int, src_off:int, dst_off:int, size:int):
    dev = self.dev
    frame = dev.recording_frame()
    dev.vk.vkCmdCopyBuffer(frame.cmd_buf, src, dst, 1, ctypes.byref(VkBufferCopy(src_off, dst_off, size)))
    dev.vk.vkCmdPipelineBarrier(frame.cmd_buf, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                0, 1, ctypes.byref(dev.transfer_barrier), 0, None, 0, None)
    frame.launches += 1
    dev.synchronize()

  def _staging(self) -> VKBuf:
    if self.staging is None:
      host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
      self.staging = self._create(VK_STAGING_SIZE, (host | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, host), shared=False)
    return self.staging

  def _copyin(self, dest:VKBuf, src:memoryview):
    if not src.nbytes: return
    host = (ctypes.c_char * src.nbytes).from_buffer_copy(src) if src.readonly else from_mv(src)
    if dest[2]:
      # the mapped memory may still be read by an in-flight kernel
      self.dev.synchronize()
      ctypes.memmove(dest[2], host, src.nbytes)
      return
    staging = self._staging()
    for off in range(0, src.nbytes, VK_STAGING_SIZE):
      n = min(VK_STAGING_SIZE, src.nbytes - off)
      ctypes.memmove(staging[2], ctypes.addressof(host) + off, n)
      self._copy(staging[0], dest[0], 0, off, n)

  def _copyout(self, dest:memoryview, src:VKBuf):
    if not dest.nbytes: return
    host = from_mv(dest)
    if src[2]:
      self.dev.synchronize()
      ctypes.memmove(host, src[2], dest.nbytes)
      return
    staging = self._staging()
    for off in range(0, dest.nbytes, VK_STAGING_SIZE):
      n = min(VK_STAGING_SIZE, dest.nbytes - off)
      self._copy(src[0], staging[0], off, 0, n)
      ctypes.memmove(ctypes.addressof(host) + off, staging[2], n)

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
      vk.vkGetPhysicalDeviceProperties(pd, ctypes.byref(props:=VkPhysicalDeviceProperties()))
      return {2: 0, 1: 1, 3: 2, 4: 3, 0: 4}.get(props.deviceType, 5)
    sorted_pdevs = sorted(list(pdevs), key=dev_prio)
    self.device_id = int(idx) if ":" in device and (idx := device.split(":")[1]).isdigit() else 0
    self.phys_dev = ctypes.c_void_p(sorted_pdevs[self.device_id % len(sorted_pdevs)])

    vk.vkGetPhysicalDeviceProperties(self.phys_dev, ctypes.byref(props:=VkPhysicalDeviceProperties()))
    self.device_name, self.limits = props.deviceName.decode(), props.limits
    lim = self.limits
    self.timestamp_period = lim.timestampPeriod or 1.0
    if lim.maxPerStageDescriptorStorageBuffers < VK_MAX_BUFS_PER_LAUNCH:
      raise RuntimeError(f"{self.device_name}: {lim.maxPerStageDescriptorStorageBuffers} storage buffers per stage, "
                         f"VK needs {VK_MAX_BUFS_PER_LAUNCH}")

    self.mem_props = VkPhysicalDeviceMemoryProperties()
    vk.vkGetPhysicalDeviceMemoryProperties(self.phys_dev, ctypes.byref(self.mem_props))

    q_cnt = ctypes.c_uint32()
    vk.vkGetPhysicalDeviceQueueFamilyProperties(self.phys_dev, ctypes.byref(q_cnt), None)
    q_props = (VkQueueFamilyProperties * q_cnt.value)()
    vk.vkGetPhysicalDeviceQueueFamilyProperties(self.phys_dev, ctypes.byref(q_cnt), q_props)
    self.q_family = next(i for i, q in enumerate(q_props) if q.queueFlags & VK_QUEUE_COMPUTE_BIT)
    # 0 means the queue has no timestamps
    self.timestamp_bits = q_props[self.q_family].timestampValidBits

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
    gpu_access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT
    self.compute_barrier = VkMemoryBarrier(46, None, VK_ACCESS_SHADER_WRITE_BIT, gpu_access)
    self.transfer_barrier = VkMemoryBarrier(46, None, VK_ACCESS_TRANSFER_WRITE_BIT, gpu_access)
    # makes kernel and copy writes visible to the host before the fence signals
    self.host_barrier = VkMemoryBarrier(46, None, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT)

    # map buffers directly when the main device-local heap is host visible (APUs, resizable BAR, lavapipe), else copy through staging
    mp = self.mem_props
    local_heaps = [i for i in range(mp.memoryHeapCount) if mp.memoryHeaps[i].flags & 1] or list(range(mp.memoryHeapCount))
    main_heap = max(local_heaps, key=lambda i: mp.memoryHeaps[i].size)
    mapped_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
    self.mapped = not getenv("VK_STAGING") and any(mp.memoryTypes[i].heapIndex == main_heap and self._type_ok(i, mapped_flags)
                                                    for i in range(mp.memoryTypeCount))
    self.buffer_flags = mapped_flags if self.mapped else VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT

    qp_info = VkQueryPoolCreateInfo(11, None, 0, VK_QUERY_TYPE_TIMESTAMP, 2, 0)
    self.query_pool = VkHandle()
    _vk_check(vk.vkCreateQueryPool(self.vk_dev, ctypes.byref(qp_info), None, ctypes.byref(self.query_pool)), "vkCreateQueryPool")

    self.vk_allocator = VKAllocator(self)
    # the renderer is built from the target alone, so device limits travel in the arch string
    arch = ",".join(f"{k}={v}" for k, v in {"LOCAL_MAX": "x".join(map(str, lim.maxComputeWorkGroupSize)),
                                           "LOCAL_INVOCATIONS": lim.maxComputeWorkGroupInvocations,
                                           "GLOBAL_MAX": "x".join(map(str, lim.maxComputeWorkGroupCount)),
                                           "SHARED_MAX": lim.maxComputeSharedMemorySize}.items())
    super().__init__(device, self.vk_allocator, VKProgram, arch=arch)

  def _type_ok(self, i:int, flags:int) -> bool:
    return (f:=self.mem_props.memoryTypes[i].propertyFlags) & flags == flags and not f & VK_MEMORY_PROPERTY_AMD_MASK

  def find_memory_type(self, type_bits:int, *flag_options:int) -> int:
    for flags in flag_options:
      for i in range(self.mem_props.memoryTypeCount):
        if (type_bits & (1 << i)) and self._type_ok(i, flags): return i
    raise RuntimeError(f"No Vulkan memory type with flags {[hex(f) for f in flag_options]} in {type_bits:#x}")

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
    vk.vkCmdPipelineBarrier(frame.cmd_buf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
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
    self.vk_allocator.free_memory()
    vk = self.vk
    vk.vkDestroyQueryPool(self.vk_dev, self.query_pool, None)
    for frame in self.frames:
      vk.vkDestroyFence(self.vk_dev, frame.fence, None)
      vk.vkDestroyDescriptorPool(self.vk_dev, frame.desc_pool, None)
    vk.vkDestroyCommandPool(self.vk_dev, self.cmd_pool, None)
    vk.vkDestroyDevice(self.vk_dev, None)
    vk.vkDestroyInstance(self.instance, None)
