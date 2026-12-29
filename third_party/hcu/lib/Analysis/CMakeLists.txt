add_triton_library(TritonHCUAnalysis
  RangeAnalysis.cpp
  AxisInfoExt.cpp
  HCUGPUAllocation.cpp
  MatrixLayout.cpp
  MemoryAccess.cpp

  DEPENDS
  TritonTableGen
  TritonHCUGPUTableGen

  LINK_LIBS PUBLIC
  MLIRAnalysis
  MLIRArithTransforms
  MLIRLLVMDialect
  TritonIR
  TritonGPUIR
  TritonHCUGPUIR
  TleIR
)

if(FLAGTREE_TLE)
  add_dependencies(TritonHCUAnalysis TleTableGen)
endif()
