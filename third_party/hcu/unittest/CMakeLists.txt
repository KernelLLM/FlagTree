add_subdirectory(Conversion)

add_triton_ut(
  NAME TestLayoutTuningBufferLinear
  SRCS LayoutTuningBufferLinearTest.cpp
  LIBS TritonHCUGPUTransforms
)

add_triton_ut(
  NAME TestLayoutTuningBudgetDemand
  SRCS LayoutTuningBudgetDemandTest.cpp
  LIBS TritonHCUGPUTransforms
)
