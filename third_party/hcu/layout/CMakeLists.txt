add_triton_library(TritonHCULayout
  lib/LayoutPlanning.cpp
  lib/LayoutMaterializer.cpp
  lib/LayoutVerification.cpp
  lib/LayoutAccelerateMatmul.cpp

  DEPENDS
  TritonHCUGPUTransformsIncGen
  TritonGPUTransformsIncGen
  TritonHCUGPUIR
  TritonGPUIR
  TritonHCUAnalysis

  LINK_LIBS
  MLIRAsmParser
  MLIRTransforms
  MLIRTransformUtils
  TritonAnalysis
  TritonGPUTransforms
  TritonHCUGPUTransforms
  TritonHCUGPUToLLVM
)
target_include_directories(TritonHCULayout PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
