set(_hcu_projection_header_dependencies)
if(TRITON_BUILD_PYTHON_MODULE)
  # The HCU Python build also configures the NVIDIA dialect used by common
  # TTGPU pass declarations. Its headers must precede projection compilation.
  list(APPEND _hcu_projection_header_dependencies NVWSTableGen NVWSAttrDefsIncGen)
endif()

add_triton_library(TritonHCUGPUTransforms
  # AccelerateHCUMatmul.cpp
  BlockPingpong.cpp
  CanonicalizePointers.cpp
  CoalesceAsyncCopy.cpp
  ConvertToBufferOps.cpp
  OptimizeEpilogue.cpp
  OptimizeDotOperands.cpp
  HoistLayoutConversions.cpp
  ReorderInstructions.cpp
  Pipeline.cpp
  ScheduleLoops.cpp
  LowerLoops.cpp
  # MfmaGroup.cpp
  WmmaGroup.cpp
  InThreadTranspose.cpp
  FoldTrueCmpIOp.cpp
  UpdateAsyncWaitCount.cpp
  Utility.cpp
  # ---- HCU code ---- #
  AccelerateHCUMatmul.cpp
  MmacGroup.cpp
  MlsStreamPipeline.cpp
  MlsGroup.cpp
  MlsEncodingInsertion.cpp
  MlsLowering.cpp
  NiceTreeLayoutDP.cpp
  # ---- 论文 §3.2.1 的 layout 选择 DP（无 MLIR 依赖，见 LayoutDPCore.h） ---- #
  LayoutDPCore.cpp
  LayoutDPJson.cpp
  # ---- 属性 <-> 价签 的桥（这一块用 MLIR） ---- #
  LayoutDPBridge.cpp
  # ---- TTGIR -> 决策图（这一块用 MLIR） ---- #
  LayoutDPGraph.cpp
  LayoutTuningCost.cpp
  LayoutTuningJoint.cpp
  LayoutTuningCandidate.cpp
  LayoutTuningDomain.cpp
  LayoutTuningDP.cpp
  LayoutTuningFacts.cpp
  LayoutTuningAnalytic.cpp
  LayoutTuningAnalyticMmac.cpp
  LayoutTuningMmacDependency.cpp
  LayoutTuningAnalyticAccess.cpp
  LayoutTuningAnalyticResources.cpp
  LayoutTuningAnalyticProfile.cpp
  LayoutTuningAnalyticTiming.cpp
  LayoutTuningAnalyticExecution.cpp
  LayoutTuningAnalyticScore.cpp
  layout_opt/MatrixPricing.cpp
  layout_opt/ServiceProfile.cpp
  LayoutTuningServiceDemand.cpp
  LayoutTuningWaveExposure.cpp
  LayoutTuningReadyWindow.cpp
  LayoutTuningProjection.cpp
  LayoutTuningCastPlacement.cpp
  LayoutTuningBeforeBroadcast.cpp
  LayoutTuningReplicatedReads.cpp
  LayoutTuningTransport.cpp
  LayoutTuningCollective.cpp
  LayoutExecutionContext.cpp
  LayoutTuningLearned.cpp
  LayoutTuningUnified.cpp
  LayoutTuning.cpp
  LayoutTuningResources.cpp
  LayoutTuningIndex.cpp
  LayoutTuningPass.cpp

  DEPENDS
  TritonHCUGPUIR
  TritonHCUGPUTransformsIncGen
  TritonHCUGPUConversionPassIncGen
  TritonTransformsIncGen
  TritonGPUTransformsIncGen
  GluonTransformsIncGen
  ${_hcu_projection_header_dependencies}
  TritonGPUIR
  TritonHCUUtils
  TritonHCUAnalysis
  DistributedIR
  TritonTLETransformsIncGen

  LINK_LIBS PUBLIC
  TritonTLETransforms
  TritonHCUAnalysis
  TritonHCUUtils
)

target_include_directories(TritonHCUGPUTransforms PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
target_include_directories(TritonHCUGPUTransforms PUBLIC ${CMAKE_CURRENT_BINARY_DIR}/../../include)
