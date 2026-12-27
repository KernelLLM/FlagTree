add_triton_library(TritonHCULayout
  lib/LayoutPlanning.cpp
  lib/LayoutMaterializer.cpp
  lib/LayoutVerification.cpp
  lib/LayoutAccelerateMatmul.cpp
  lib/LayoutFp8Conversions.cpp
  lib/LayoutSpecializeLaunch.cpp
  lib/LayoutActiveTile.cpp
  lib/LayoutCtaPartition.cpp
  lib/LayoutRepeatedReads.cpp
  lib/LayoutMatrixFeeds.cpp
  lib/LayoutPrivateStores.cpp
  lib/LayoutReductionPayload.cpp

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
