set(TRITON_LIBRARIES
  TritonAnalysis
  TritonToTritonGPU
  TritonGPUToLLVM
  TritonIR
  TritonTransforms
  TritonGPUIR
  TritonGPUTransforms
  GluonIR
  GluonTransforms
  TritonLLVMIR
  TritonTools
  TritonHCUAnalysis
  TritonHCUGPUIR
  TritonHCUUtils
  TritonHCUGPUToLLVM
  TritonHCUGPUDialectToLLVM
  TritonHCUGPUTransforms
  TleIR
  TritonTLETransforms
)

if(TRITON_BUILD_FLAGPRISM)
  list(APPEND TRITON_LIBRARIES
    ProtonIR ProtonGPUIR ProtonGPUTransforms ProtonToProtonGPU
    ProtonRegistration TritonInstrumentTransforms)
endif()

# The read-only tool needs no target codegen or pass registration. Compile the
# same production analysis sources so semantic tests can run without MMAC LLVM.
add_llvm_executable(triton-layout-schedule
  triton-layout-schedule.cpp
  ../lib/TritonHCUGPUTransforms/LayoutTuningAnalyticTiming.cpp
  PARTIAL_SOURCES_INTENDED)
llvm_update_compile_flags(triton-layout-schedule)
target_link_libraries(triton-layout-schedule PRIVATE LLVMSupport)

add_llvm_executable(triton-layout-analytic
  triton-layout-analytic.cpp
  ../lib/TritonHCUGPUTransforms/LayoutTuningAnalytic.cpp
  ../lib/TritonHCUGPUTransforms/LayoutTuningAnalyticMmac.cpp
  ../lib/TritonHCUGPUTransforms/LayoutTuningAnalyticAccess.cpp
  ../lib/TritonHCUGPUTransforms/LayoutTuningAnalyticResources.cpp
  ../lib/TritonHCUGPUTransforms/LayoutTuningAnalyticProfile.cpp
  ../lib/TritonHCUGPUTransforms/LayoutTuningAnalyticExecution.cpp
  ../lib/TritonHCUGPUTransforms/LayoutTuningAnalyticTiming.cpp
  ../lib/TritonHCUGPUTransforms/LayoutTuningAnalyticScore.cpp
  ../lib/TritonHCUGPUTransforms/layout_opt/MatrixPricing.cpp
  ../lib/TritonHCUGPUTransforms/layout_opt/ServiceProfile.cpp
  ../lib/TritonHCUGPUTransforms/LayoutTuningServiceDemand.cpp
  ../lib/TritonHCUGPUTransforms/LayoutTuningWaveExposure.cpp
  ../lib/TritonHCUGPUTransforms/LayoutTuningCollective.cpp
  ../lib/TritonHCUGPUTransforms/LayoutTuningFacts.cpp
  ../lib/TritonHCUGPUTransforms/LayoutTuningReadyWindow.cpp
  ../lib/TritonHCUGPUTransforms/LayoutTuningTransport.cpp
  ../lib/TritonHCUGPUTransforms/LayoutExecutionContext.cpp
  ../triton/Conversion/TritonGPUToLLVM/AllocateSharedMemoryUtility.cpp
  ../triton/Dialect/TritonGPU/Transforms/Utility.cpp
  ../triton/Dialect/TritonGPU/Transforms/LayoutPropagationUtility.cpp
  ../triton/Dialect/TritonNvidiaGPU/Transforms/TMAUtilities.cpp
  PARTIAL_SOURCES_INTENDED)
llvm_update_compile_flags(triton-layout-analytic)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # The offline scorer only uses the analysis entry points of these sources.
  target_compile_options(triton-layout-analytic PRIVATE -ffunction-sections -fdata-sections)
  target_link_options(triton-layout-analytic PRIVATE -Wl,--gc-sections)
endif()
target_link_libraries(triton-layout-analytic PRIVATE
  TritonIR TritonGPUIR TritonNvidiaGPUIR TritonAnalysis TritonTools
  TritonHCUGPUIR TritonHCUAnalysis TritonHCUUtils
  MLIRParser MLIRTransforms MLIRTransformUtils
  MLIRArithDialect MLIRMathDialect MLIRSCFDialect MLIRControlFlowDialect
  MLIRSCFToControlFlow MLIRGPUDialect MLIRLLVMDialect)
if(TARGET TleIR)
  target_link_libraries(triton-layout-analytic PRIVATE TleIR)
endif()

add_llvm_executable(triton-opt triton-opt.cpp PARTIAL_SOURCES_INTENDED)

# TODO: what's this?
llvm_update_compile_flags(triton-opt)
target_link_libraries(triton-opt PRIVATE
  ${TRITON_LIBRARIES}
  # tests
  TritonTestAnalysis
  TritonTestDialect
  TritonHCUGPUTestAnalysis
  TritonTestProton

  # MLIR core
  MLIROptLib
  MLIRPass
  MLIRRegisterAllDialects
  MLIRRegisterAllPasses
  MLIRTransforms
)

mlir_check_all_link_libraries(triton-opt)

add_llvm_executable(triton-reduce triton-reduce.cpp PARTIAL_SOURCES_INTENDED)
mlir_check_all_link_libraries(triton-reduce)

llvm_update_compile_flags(triton-reduce)
target_link_libraries(triton-reduce PRIVATE
  ${TRITON_LIBRARIES}
  # tests
  TritonTestAnalysis
  TritonTestDialect
  TritonHCUGPUTestAnalysis
  TritonTestProton
  # MLIR core
  MLIRReduceLib
  MLIRPass
  MLIRRegisterAllDialects
  MLIRRegisterAllPasses
  MLIRTransforms
)

mlir_check_all_link_libraries(triton-reduce)

add_llvm_executable(triton-lsp triton-lsp.cpp PARTIAL_SOURCES_INTENDED)

llvm_update_compile_flags(triton-lsp)
target_link_libraries(triton-lsp PRIVATE
  ${TRITON_LIBRARIES}
  # tests
  TritonTestAnalysis
  TritonTestDialect
  TritonHCUGPUTestAnalysis
  TritonTestProton
  # MLIR core
  MLIRLspServerLib
  MLIRPass
  MLIRRegisterAllDialects
  MLIRRegisterAllPasses
  MLIRTransforms
)

mlir_check_all_link_libraries(triton-lsp)


add_llvm_executable(triton-llvm-opt
  triton-llvm-opt.cpp

  PARTIAL_SOURCES_INTENDED
  DEPENDS
  intrinsics_gen
  SUPPORT_PLUGINS
  )
target_link_libraries(triton-llvm-opt PRIVATE
  TritonLLVMIR

  LLVMAnalysis
  LLVMCore
  LLVMSupport
  LLVMOption
  LLVMCodeGen
  )
export_executable_symbols_for_plugins(triton-llvm-opt)


add_llvm_executable(triton-tensor-layout triton-tensor-layout.cpp PARTIAL_SOURCES_INTENDED)
target_link_libraries(triton-tensor-layout PRIVATE
  ${TRITON_LIBRARIES}
  TritonTestAnalysis
  TritonTestDialect
  TritonTestProton
  TritonHCUGPUTestAnalysis
  MLIRRegisterAllDialects
  MLIRRegisterAllPasses
  MLIRTransforms
  )

# Candidate generation only needs the layout analysis and verifier.
add_llvm_executable(triton-layout-wave-probe
  wave_probe/port_probe.cpp
  ../lib/TritonHCUGPUTransforms/LayoutTuningCost.cpp
  ../lib/TritonHCUGPUTransforms/LayoutTuningFacts.cpp
  ../lib/TritonHCUGPUTransforms/LayoutExecutionContext.cpp
  ../triton/Conversion/TritonGPUToLLVM/AllocateSharedMemoryUtility.cpp
  ../triton/Dialect/TritonGPU/Transforms/Utility.cpp
  ../triton/Dialect/TritonGPU/Transforms/LayoutPropagationUtility.cpp
  ../triton/Dialect/TritonNvidiaGPU/Transforms/TMAUtilities.cpp
  PARTIAL_SOURCES_INTENDED)
set_target_properties(triton-layout-wave-probe PROPERTIES EXCLUDE_FROM_ALL TRUE)
llvm_update_compile_flags(triton-layout-wave-probe)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_compile_options(triton-layout-wave-probe PRIVATE -ffunction-sections -fdata-sections)
  target_link_options(triton-layout-wave-probe PRIVATE -Wl,--gc-sections)
endif()
target_link_libraries(triton-layout-wave-probe PRIVATE
  TritonIR TritonGPUIR TritonNvidiaGPUIR TritonAnalysis TritonTools
  TritonHCUGPUIR TritonHCUAnalysis TritonHCUUtils TleIR
  MLIRParser MLIRTransforms MLIRTransformUtils
  MLIRArithDialect MLIRMathDialect MLIRSCFDialect MLIRControlFlowDialect
  MLIRSCFToControlFlow MLIRGPUDialect MLIRLLVMDialect MLIRTensorDialect)

# Ship the process-isolated port enumerator beside libtriton for both the
# in-tree JIT and wheel installs. TARGET_FILE follows LLVM's output layout.
if(TRITON_BUILD_PYTHON_MODULE AND CMAKE_LIBRARY_OUTPUT_DIRECTORY)
  add_custom_target(package-hcu-wave-probe ALL
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:triton-layout-wave-probe>"
            "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/triton-layout-wave-probe"
    DEPENDS triton-layout-wave-probe VERBATIM)
endif()
