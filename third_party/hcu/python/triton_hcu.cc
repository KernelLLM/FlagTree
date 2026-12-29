#include "Analysis/MatrixLayout.h"
#include "Dialect/TritonHCUGPU/IR/Dialect.h"
#include "TritonHCUGPUToLLVM/Passes.h"
#include "TritonHCUGPUToLLVM/TargetUtils.h"
#include "TritonHCUGPUTransforms/Passes.h"
#include "TritonHCUGPUTransforms/LayoutTuningContext.h"
#include "TritonHCUGPUTransforms/LayoutTuning.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalytic.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalyticProfile.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalyticTiming.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalyticExecution.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalyticScore.h"
#include "TritonHCUGPUTransforms/LayoutTuningCollectiveSupply.h"
#include "TritonHCUGPUTransforms/LayoutTuningMmacReplicaFacts.h"
#include "TritonHCUGPUTransforms/LayoutTuningFacts.h"
#include "TritonHCUGPUTransforms/LayoutTuningProjection.h"
#include "TritonHCUGPUTransforms/LayoutTuningCastPlacement.h"
#include "TritonHCUGPUTransforms/LayoutTuningBeforeBroadcast.h"
#include "TritonHCUGPUTransforms/LayoutTuningReplicatedReads.h"
#include "TritonHCUGPUTransforms/LayoutTuningNormalSync.h"
#include "TritonHCUGPUTransforms/LayoutTuningLearned.h"
#include "TritonHCUGPUTransforms/LayoutTuningUnified.h"
#include "TritonHCUGPUTransforms/LayoutTuningSSA.h"
#include "hcu/include/hipblas_instance.h"
#include "hcu/include/hipblas_types.h"
#include "lib/TritonHCUGPUToLLVM/TargetInfo.h"
#include "lld/Common/Driver.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/ROCDL/ROCDLToLLVMIRTranslation.h"
#include "passes.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/MCAsmBackend.h"
#include "llvm/MC/MCAsmInfo.h"
#include "llvm/MC/MCCodeEmitter.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCObjectFileInfo.h"
#include "llvm/MC/MCObjectWriter.h"
#include "llvm/MC/MCParser/MCAsmParser.h"
#include "llvm/MC/MCParser/MCTargetAsmParser.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCSection.h"
#include "llvm/MC/MCStreamer.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/MCTargetOptions.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/TargetParser/TargetParser.h"
#include <array>
#include <optional>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>
#include <sstream>
#include <stdexcept>

#ifdef __TLE__
#include "hcu/tle_raw/include/DeferredRawSourceRegistry.h"
#include "hcu/tle_raw/include/Passes.h"
#endif

namespace py = pybind11;

namespace {
const char *const hcuTargetTriple = "amdgcn-amd-amdhsa";

void init_triton_hcu_passes_ttgpuir(py::module &&m) {
  using namespace mlir::triton;

  m.def("matrix_warp_split_candidates", [](mlir::ModuleOp module) {
    auto factors = mlir::LLVM::HCU::matrixWarpSplitCandidates(module);
    return std::vector<std::pair<int32_t, int32_t>>(factors.begin(), factors.end());
  });
  m.def("matrix_conversion_warp_splits", [](mlir::ModuleOp module) {
    auto factors = mlir::LLVM::HCU::matrixConversionWarpSplits(module);
    return std::vector<std::pair<int32_t, int32_t>>(factors.begin(), factors.end());
  });
  m.def("set_matrix_warp_split", &mlir::LLVM::HCU::setMatrixWarpSplit);
  m.def("add_to_llvmir",
        [](mlir::PassManager &pm, const std::string &arch, bool ftz) {
          pm.addPass(createConvertTritonHCUGPUToLLVMPass(arch, ftz));
        });
  m.def("add_builtin_func_to_llvmir", [](mlir::PassManager &pm, bool ftz) {
    pm.addPass(createConvertBuiltinFuncToLLVMPass(ftz));
  });
  m.def("insert_instruction_sched_hints", [](mlir::PassManager &pm,
                                             const std::string &variant) {
    pm.addPass(createTritonHCUGPUInsertInstructionSchedHintsPass(variant));
  });
  m.def("lower_instruction_sched_hints",
        [](mlir::PassManager &pm, const std::string &arch, int32_t numStages) {
          pm.addPass(createTritonHCUGPULowerInstructionSchedHintsPass(
              arch, numStages));
        });
  ADD_PASS_WRAPPER_2("add_optimize_lds_usage",
                     mlir::triton::HCU::createOptimizeLDSUsagePass,
                     const std::string &, int32_t);
  ADD_PASS_WRAPPER_0("add_allocate_shared_memory",
                     mlir::triton::createAllocateHCUGPUSharedMemory);
  ADD_PASS_OPTION_WRAPPER_4("add_accelerate_matmul",
                            mlir::createTritonHCUGPUAccelerateMatmul,
                            const std::string, int, int, int);
  //: nice 树 DP（论文 §3.2.1）的实验入口。**默认不接管线**，见
  //: `third_party/hcu/backend/compiler.py` 里 `FLAGTREE_NICETREE_DP` 那个开关。
  //: 三个参数（价表路径 / dump 路径 / top-k）走环境变量，在 pass 里读 —— 这样
  //: pybind 只依赖 tablegen 生成的无参构造函数，少一处编译期耦合。
  ADD_PASS_WRAPPER_0("add_nice_tree_layout_dp",
                     mlir::createTritonHCUGPUNiceTreeLayoutDP);
  ADD_PASS_WRAPPER_0("add_layout_program_cost_tuning",
                     mlir::createTritonHCUGPULayoutProgramCostTuning);
  m.def("add_layout_model_tuning", [](mlir::PassManager &pm, unsigned stages,
        const std::string &arch, int matrixSize, int kPack, int layoutForce, const std::string &executionContext) {
    mlir::TritonHCUGPULayoutModelTuningOptions options;
    options.numStages = stages;
    options.projectionArch = arch;
    options.executionContext = executionContext;
    options.projectionMatrixInstructionSize = matrixSize;
    options.projectionKPack = kPack;
    options.projectionMmacLayoutForce = layoutForce;
    pm.addPass(mlir::createTritonHCUGPULayoutModelTuning(options));
  }, py::arg("pm"), py::arg("stages"), py::arg("arch"),
     py::arg("matrix_instruction_size") = 0, py::arg("kpack") = 1,
     py::arg("mmac_layout_force") = -1, py::arg("execution_context") = "");
  m.def("add_layout_thread_locality_and_tle", [](mlir::PassManager &pm) {
    layoutdp::addLayoutThreadLocalityAndTLE(pm);
  });
  m.def("add_layout_address_passes", [](mlir::PassManager &pm,
        const std::string &arch, bool bufferOps, bool bufferAtomics,
        bool smallTensorRange) {
    layoutdp::addLayoutAddressPasses(
        pm, {arch, bufferOps, bufferAtomics, smallTensorRange});
  }, py::arg("pm"), py::arg("arch"), py::arg("buffer_ops"),
     py::arg("buffer_atomics"), py::arg("small_tensor_range"));
  m.def("add_layout_matmul_prefix", [](mlir::PassManager &pm,
        const std::string &arch, int matrixSize, int kPack, int layoutForce) {
    layoutdp::addLayoutMatmulPrefix(pm, {arch, matrixSize, kPack, layoutForce, 0});
  });
  ADD_PASS_WRAPPER_0("add_layout_tuning",
                     mlir::createTritonHCUGPULayoutTuning);
  m.def("add_layout_tuning_with_context", [](mlir::PassManager &pm, const std::string &context) {
    mlir::TritonHCUGPULayoutTuningOptions options;
    options.workloadContext = context;
    pm.addPass(mlir::createTritonHCUGPULayoutTuning(options));
  });
  m.def("add_layout_tuning_with_launch", [](mlir::PassManager &pm, const std::string &context, unsigned stages) {
    mlir::TritonHCUGPULayoutTuningOptions options;
    options.workloadContext = context; options.numStages = stages;
    pm.addPass(mlir::createTritonHCUGPULayoutTuning(options));
  });
  ADD_PASS_WRAPPER_0("add_optimize_epilogue",
                     mlir::createTritonHCUGPUOptimizeEpilogue);
  ADD_PASS_OPTION_WRAPPER_1(
      "add_optimize_dot_operands",
      mlir::triton::hcugpu::createTritonHCUGPUOptimizeDotOperands,
      const std::string &);
  m.def("add_hoist_layout_conversions", [](mlir::PassManager &pm) {
    pm.addNestedPass<mlir::triton::FuncOp>(
        mlir::createTritonHCUGPUHoistLayoutConversions());
  });
  m.def("add_canonicalize_pointers", [](mlir::PassManager &pm) {
    pm.addNestedPass<mlir::triton::FuncOp>(
        mlir::createTritonHCUGPUCanonicalizePointers());
  });
  ADD_PASS_OPTION_WRAPPER_3("add_convert_to_buffer_ops",
                            mlir::createTritonHCUGPUConvertToBufferOps,
                            const std::string &, bool, bool);
  ADD_PASS_WRAPPER_0("add_reorder_instructions",
                     mlir::createTritonHCUGPUReorderInstructions);
  ADD_PASS_WRAPPER_0("add_fold_true_cmpi", mlir::createTritonHCUFoldTrueCmpI);
  ADD_PASS_OPTION_WRAPPER_1("add_block_pingpong",
                            mlir::createTritonHCUGPUBlockPingpong, int32_t);
  ADD_PASS_OPTION_WRAPPER_1("add_schedule_loops",
                            mlir::createTritonHCUGPUScheduleLoops, int);
  ADD_PASS_OPTION_WRAPPER_2("add_pipeline", mlir::createTritonHCUGPUPipeline,
                            bool, bool);
  ADD_PASS_OPTION_WRAPPER_1("add_coalesce_async_copy",
                            mlir::createTritonHCUGPUCoalesceAsyncCopy,
                            std::string);
  ADD_PASS_OPTION_WRAPPER_1("add_update_async_wait_count",
                            mlir::createTritonHCUGPUUpdateAsyncWaitCount,
                            std::string);
  m.def("add_in_thread_transpose", [](mlir::PassManager &pm) {
    pm.addNestedPass<mlir::triton::FuncOp>(
        mlir::createTritonHCUGPUInThreadTranspose());
  });
  ADD_PASS_OPTION_WRAPPER_3("add_mls_stream_pipeline",
                            mlir::createTritonHCUGPUMlsStreamPipeline, int, int,
                            int);
  ADD_PASS_WRAPPER_0("add_mls_encoding_insertion",
                     mlir::createTritonHCUGPUMlsEncodingInsertion);
  ADD_PASS_WRAPPER_0("add_mls_lowering_pass",
                     mlir::createTritonHCUGPUMlsLowering);
  m.def("add_warp_specialize_to_llvm",
        [](mlir::PassManager &pm, const std::string &arch, int waspNumLoadWarps,
           int waspNumMmaWarps, bool wdraEnabled, int wdraNumLoadRegs,
           int wdraNumMmaRegsMain, int wdraNumMmaRegsTail) {
          pm.addPass(createHCUGPUConvertWarpSpecializeToLLVM(
              arch, waspNumLoadWarps, waspNumMmaWarps, wdraEnabled,
              wdraNumLoadRegs, wdraNumMmaRegsMain, wdraNumMmaRegsTail));
        });
  ADD_PASS_WRAPPER_1(
      "set_func_inline_attrs",
      mlir::triton::HCU::createTritonHCUGPUSetFuncInlineAttrsPass,
      const std::string &);
}

#ifdef __TLE__
static void setDeferredRawPendingSources(py::dict sources) {
  mlir::triton::HCU::tle_raw::clearDeferredRawSourceRegistry();
  for (auto item : sources) {
    std::string key = py::cast<std::string>(item.first);
    py::dict entry = py::cast<py::dict>(item.second);

    mlir::triton::HCU::tle_raw::DeferredRawSourceEntry rawEntry;
    rawEntry.sourceId = key;
    rawEntry.regionDialect = entry["region_dialect"].cast<std::string>();
    if (entry.contains("extern_func_name") &&
        !entry["extern_func_name"].is_none()) {
      rawEntry.externFuncName = entry["extern_func_name"].cast<std::string>();
    }
    rawEntry.source = entry["source"].cast<std::string>();
    if (entry.contains("llvm_ir"))
      rawEntry.llvmIr = entry["llvm_ir"].cast<std::string>();
    if (entry.contains("hint"))
      rawEntry.hint = entry["hint"].cast<std::string>();
    mlir::triton::HCU::tle_raw::getDeferredRawSourceRegistry()[key] =
        std::move(rawEntry);
  }
}

void init_hcu_tle_raw_passes(py::module &&m) {
  m.def("deferred_raw_materialize",
        [](py::dict sources, mlir::PassManager &pm) {
          setDeferredRawPendingSources(sources);
          pm.addPass(mlir::createHCUMaterializeDeferredRaw());
        });
}
#endif

void addControlConstant(llvm::Module *module, const char *name,
                        uint32_t bitwidth, uint32_t value) {
  using llvm::GlobalVariable;

  llvm::IntegerType *type =
      llvm::IntegerType::getIntNTy(module->getContext(), bitwidth);
  auto *initializer = llvm::ConstantInt::get(type, value, /*isSigned=*/false);
  auto *constant = new llvm::GlobalVariable(
      *module, type, /*isConstant=*/true,
      GlobalVariable::LinkageTypes::LinkOnceODRLinkage, initializer, name,
      /*before=*/nullptr, GlobalVariable::ThreadLocalMode::NotThreadLocal,
      /*addressSpace=*/4);
  constant->setAlignment(llvm::MaybeAlign(bitwidth / 8));
  constant->setUnnamedAddr(GlobalVariable::UnnamedAddr::Local);
  constant->setVisibility(GlobalVariable::VisibilityTypes::ProtectedVisibility);
}

} // namespace

LLD_HAS_DRIVER(elf)

static void checkMatmulConstraints(const std::string &A_dtype,
                                   const std::string &B_dtype,
                                   const std::string &C_dtype,
                                   const std::vector<int> &A_shape,
                                   const std::vector<int> &B_shape,
                                   const std::vector<int> &C_shape) {
  // Support FP32/FP16/BF16 and 8-bit FP8 (e4m3fn/e4m3fnuz) and BF8
  // (e5m2fn/e5m2fnuz).
  auto is_fp8 = [](const std::string &dtype) {
    return dtype == "torch.float8_e4m3fn" || dtype == "torch.float8_e5m2fn" ||
           dtype == "torch.float8_e4m3fnuz" || dtype == "torch.float8_e5m2fnuz";
  };
  auto is_fp16_family = [](const std::string &dtype) {
    return dtype == "torch.float16" || dtype == "torch.bfloat16";
  };
  const bool A_is_fp8 = is_fp8(A_dtype);
  const bool B_is_fp8 = is_fp8(B_dtype);
  const bool A_supported =
      (A_is_fp8 || is_fp16_family(A_dtype) || A_dtype == "torch.float32");
  const bool B_supported =
      (B_is_fp8 || is_fp16_family(B_dtype) || B_dtype == "torch.float32");
  const bool C_supported = (is_fp16_family(C_dtype) ||
                            C_dtype == "torch.float32" || is_fp8(C_dtype));

  if (!A_supported || !B_supported || !C_supported) {
    std::ostringstream oss;
    oss << "Unsupported data type. Got A=" << A_dtype << ", B=" << B_dtype
        << ", C=" << C_dtype
        << ". Supported: float32, float16, bfloat16, float8_e4m3fn, "
           "float8_e5m2fn, float8_e4m3fnuz, float8_e5m2fnuz.";
    throw std::runtime_error(oss.str());
  }

  if (A_is_fp8 && B_is_fp8) {
    if (C_dtype != "torch.float16" && C_dtype != "torch.float32" &&
        C_dtype != "torch.bfloat16") {
      std::ostringstream oss;
      oss << "When A/B are 8-bit (float8_e4m3fn/e4m3fnuz or "
             "float8_e5m2fn/e5m2fnuz), C must"
          << " be torch.float16, torch.float32, or torch.bfloat16.";
      throw std::runtime_error(oss.str());
    }
  } else {
    if (!(A_dtype == B_dtype && A_dtype == C_dtype)) {
      std::ostringstream oss;
      oss << "Data types do not match: A=" << A_dtype << ", B=" << B_dtype
          << ", C=" << C_dtype << ". Expected all equal when not using 8-bit"
          << " inputs.";
      throw std::runtime_error(oss.str());
    }
  }

  if (A_shape.size() != 2 || B_shape.size() != 2 || C_shape.size() != 2) {
    throw std::runtime_error("Only 2D matrices are supported.");
  }

  int k = A_shape[1];
  if (k != B_shape[1]) {
    std::ostringstream oss;
    oss << "Matrix dimensions do not match. A is [" << A_shape[0] << ", "
        << A_shape[1] << "], B is [" << B_shape[0] << ", " << B_shape[1]
        << "]. Expected A.shape[1] == B.shape[1]. Note that B needs to be "
           "transposed.";
    throw std::runtime_error(oss.str());
  }

  int m = A_shape[0];
  if (m != C_shape[0]) {
    std::ostringstream oss;
    oss << "Matrix dimensions do not match. A is [" << A_shape[0] << ", "
        << A_shape[1] << "], C is [" << C_shape[0] << ", " << C_shape[1]
        << "]. Expected A.shape[0] == C.shape[0].";
    throw std::runtime_error(oss.str());
  }

  int n = B_shape[0];
  if (n != C_shape[1]) {
    std::ostringstream oss;
    oss << "Matrix dimensions do not match. B is [" << B_shape[0] << ", "
        << B_shape[1] << "], C is [" << C_shape[0] << ", " << C_shape[1]
        << "]. Expected B.shape[0] == C.shape[1]. Note that B needs to be "
           "transposed.";
    throw std::runtime_error(oss.str());
  }
}

struct HipBlasInit {
  int m;
  int n;
  int k;
  hipDataType dtype;
  hipDataType out_dtype;
};

static HipBlasInit initialize_hipblas_op(py::object &A, py::object &B,
                                         py::object &out,
                                         std::optional<py::object> accumOpt) {
  auto A_shape = A.attr("shape").cast<std::vector<int>>();
  auto B_shape = B.attr("shape").cast<std::vector<int>>();
  auto OUT_shape = out.attr("shape").cast<std::vector<int>>();

  auto A_dtype = A.attr("dtype").attr("__str__")().cast<std::string>();
  auto B_dtype = B.attr("dtype").attr("__str__")().cast<std::string>();
  auto OUT_dtype = out.attr("dtype").attr("__str__")().cast<std::string>();

  if (accumOpt.has_value()) {
    auto C = accumOpt.value();
    auto C_shape = C.attr("shape").cast<std::vector<int>>();
    auto C_dtype = C.attr("dtype").attr("__str__")().cast<std::string>();

    checkMatmulConstraints(A_dtype, B_dtype, OUT_dtype, A_shape, B_shape,
                           OUT_shape);
    if (C_dtype != OUT_dtype) {
      throw std::runtime_error("C dtype must match output dtype, got C=" +
                               C_dtype + ", D=" + OUT_dtype);
    }
    if (C_shape != OUT_shape) {
      throw std::runtime_error("C and D shapes must match");
    }
  } else {
    checkMatmulConstraints(A_dtype, B_dtype, OUT_dtype, A_shape, B_shape,
                           OUT_shape);
  }

  hipDataType dtype;
  if (A_dtype == "torch.float8_e4m3fn") {
    // Supported for GFX950.
    dtype = HIP_R_8F_E4M3;
  } else if (A_dtype == "torch.float8_e5m2fn") {
    // supported for GFX950.
    dtype = HIP_R_8F_E5M2;
  } else if (A_dtype == "torch.float8_e4m3fnuz") {
    // Supported for GFX942.
    dtype = HIP_R_8F_E4M3_FNUZ;
  } else if (A_dtype == "torch.float8_e5m2fnuz") {
    // Supported for GFX942.
    dtype = HIP_R_8F_E5M2_FNUZ;
  } else if (A_dtype == "torch.float16") {
    dtype = HIP_R_16F;
  } else if (A_dtype == "torch.float32") {
    dtype = HIP_R_32F;
  } else if (A_dtype == "torch.bfloat16") {
    dtype = HIP_R_16BF;
  } else {
    throw std::runtime_error("Unsupported dtype for hipblasLt: " + A_dtype);
  }

  hipDataType out_dtype;
  if (OUT_dtype == "torch.float16") {
    out_dtype = HIP_R_16F;
  } else if (OUT_dtype == "torch.float32") {
    out_dtype = HIP_R_32F;
  } else if (OUT_dtype == "torch.bfloat16") {
    out_dtype = HIP_R_16BF;
  } else {
    throw std::runtime_error("Unsupported output dtype for hipblasLt: " +
                             OUT_dtype);
  }

  int m = A_shape[0];
  int n = B_shape[0];
  int k = A_shape[1];

  return HipBlasInit{m, n, k, dtype, out_dtype};
}

static std::optional<std::string> lldInvoke(const char *inPath,
                                            const char *outPath) {
  // Workaround: Disable parallelism to avoid hangs caused by LLVM's thread pool
  // when the following code is executed in a forked child process.
  // Context: lld::elf::LinkerDriver::link uses parallelFor which uses the
  // LLVM's thread pool. During cleanup at ~TaskGroup() the child process hangs
  // waiting.
  std::array args{"ld.lld", "--threads=1", "-shared", inPath, "-o", outPath};
  std::string errString;
  llvm::raw_string_ostream errStream(errString);
  auto lldRes = lld::lldMain(args, llvm::outs(), llvm::errs(),
                             {{lld::Gnu, &lld::elf::link}});
  bool noErrors = (!lldRes.retCode && lldRes.canRunAgain);
  if (!noErrors) {
    errStream.flush();
    return errString;
  }
  return {};
}

void init_triton_hcu(py::module &&m) {
  m.def("move_cast_before_replica", &layoutdp::moveCastBeforeReplica,
        py::arg("module"));
  m.def("broadcast_software_cast_groups", &layoutdp::broadcastSoftwareCastGroups,
        py::arg("module"));
  m.def("distribute_before_broadcast", &layoutdp::distributeBeforeBroadcast,
        py::arg("module"));
  m.def("localize_replicated_reads", &layoutdp::localizeReplicatedReads,
        py::arg("module"));
  m.doc() = "Python bindings to the HCU Triton backend";

  m.def("select_early_mmac_operand_placement",
        [](mlir::ModuleOp &module, int kpack, int nonKDim, int layoutForce) {
    auto selection = layoutdp::selectEarlyMmacOperandPlacement(
        module, layoutdp::layoutTuningStage, {kpack, nonKDim, layoutForce});
    std::string result;
    llvm::raw_string_ostream out(result);
    out << llvm::json::Value(std::move(selection));
    return result;
  });

  m.def("apply_early_mmac_operand_placement",
        [](mlir::ModuleOp &module, const std::string &selectionJSON) {
    auto parsed = llvm::json::parse(selectionJSON);
    if (!parsed) {
      llvm::consumeError(parsed.takeError());
      throw py::value_error("invalid early MMAC placement JSON");
    }
    if (!parsed->getAsObject())
      throw py::value_error("early MMAC placement must be an object");
    auto report =
        layoutdp::applyEarlyMmacOperandPlacement(module, *parsed->getAsObject());
    std::string result;
    llvm::raw_string_ostream out(result);
    out << llvm::json::Value(std::move(report));
    return result;
  });

  m.def("estimate_early_capacity", [](const std::string &reportJSON,
        const std::string &profileJSON, const py::sequence &gridValues, bool allowAssumptions) {
    std::vector<int64_t> grid;
    for (auto value : gridValues) {
      if (!py::isinstance<py::int_>(value) || py::isinstance<py::bool_>(value))
        throw std::invalid_argument("grid entries must be integers, not booleans or floats");
      grid.push_back(py::cast<int64_t>(value));
    }
    auto parsed = llvm::json::parse(reportJSON);
    if (!parsed) {
      llvm::consumeError(parsed.takeError());
      throw std::invalid_argument("invalid early report JSON");
    }
    if (!parsed->getAsObject()) throw std::invalid_argument("early report object required");
    auto report = layoutdp::estimateEarlyCapacity(*parsed->getAsObject(), profileJSON, grid, allowAssumptions);
    std::string result;
    llvm::raw_string_ostream os(result); os << llvm::json::Value(std::move(report)); os.flush();
    return result;
  }, py::arg("report"), py::arg("hardware_profile"), py::arg("grid"),
     py::arg("allow_profile_assumptions").noconvert() = false,
     "Conditional early resource capacities; no kernel timing or final hardware occupancy.");

  m.def("expand_early_execution", [](mlir::ModuleOp &candidate,
        const std::string &executionContext, const std::string &declaredStage,
        const py::sequence &programValues, unsigned instanceBudget,
        uint64_t ownershipPointBudget, unsigned segmentBytes, unsigned maxLaneAccessBytes) {
    std::vector<int64_t> program;
    for (auto value : programValues) {
      if (!py::isinstance<py::int_>(value) || py::isinstance<py::bool_>(value))
        throw py::value_error("program id entries must be integers");
      program.push_back(py::cast<int64_t>(value));
    }
    auto report = layoutdp::expandEarlyLayoutExecution(candidate,executionContext,declaredStage,
        program,instanceBudget,ownershipPointBudget,segmentBytes,maxLaneAccessBytes);
    std::string result; llvm::raw_string_ostream out(result);
    out << llvm::json::Value(std::move(report)); out.flush(); return result;
  }, py::arg("candidate"), py::arg("execution_context"), py::arg("declared_stage"),
     py::arg("program_id") = py::tuple(), py::arg("instance_budget") = 100000,
     py::arg("ownership_point_budget") = 1048576, py::arg("segment_bytes") = 0,
     py::arg("max_lane_access_bytes") = 0,
     "Bounded native early TTGIR SSA/control expansion; no lowering or hardware score.");

  m.def("run_early_layout_search", [](mlir::ModuleOp &candidate,
        const std::string &executionContext, const std::string &serviceProfile,
        const py::sequence &gridValues, const std::string &fixedProgramSHA256,
        unsigned trials, unsigned candidates, unsigned beamWidth,
        bool allowAssumptions, const std::string &tracePath,
        bool projectLayouts, const std::string &arch, bool bufferOps,
        bool bufferAtomics, bool smallTensorRange, bool hoistLoopOffsets,
        bool projectThreadLocality, bool structuralBeamOnly,
        const std::optional<std::array<int, 4>> &structuralMmacCompileOptions,
        bool unifiedAnalyticSearch, bool unifiedProjectionOnly) {
    if (unifiedProjectionOnly && (!unifiedAnalyticSearch || !projectLayouts || tracePath.empty()))
      throw py::value_error("deferred event scoring requires a saved unified projection");
    if (projectThreadLocality && !projectLayouts)
      throw py::value_error("thread locality requires projected analytic layouts");
    layoutdp::LayoutTuningOptions options;
    options.scorer="early-analytic";options.mode="search";options.algorithm="beam";
    options.workloadContext=executionContext;options.analyticProfile=serviceProfile;
    options.fixedProgramSHA256=fixedProgramSHA256;options.analyticAllowAssumptions=allowAssumptions;
    options.analyticProjectLayouts = projectLayouts;
    options.structuralBeamOnly = structuralBeamOnly;
    if (unifiedAnalyticSearch)
      options.algorithm = unifiedProjectionOnly ? "unified-project" : "unified-beam";
    if (structuralMmacCompileOptions) {
      const auto &[kpack, nonKDim, layoutForce, stages] = *structuralMmacCompileOptions;
      options.structuralMmacOptions = layoutdp::EarlyMmacOptions{kpack, nonKDim, layoutForce, stages};
    }
    options.analyticAddressOptions = {arch, bufferOps, bufferAtomics, smallTensorRange,
                                      hoistLoopOffsets, projectThreadLocality};
    options.maxTrials=trials;options.maxCandidates=candidates;options.beamWidth=beamWidth;options.tracePath=tracePath;
    for (auto value : gridValues) {
      if (!py::isinstance<py::int_>(value) || py::isinstance<py::bool_>(value))
        throw py::value_error("analytic search grid entries must be integers");
      options.analyticGrid.push_back(py::cast<int64_t>(value));
    }
    std::string report;
    auto status = [&] {
      py::gil_scoped_release release;
      return layoutdp::tuneLayouts(candidate, options, &report);
    }();
    if (report.empty()) throw py::value_error(mlir::failed(status) ? "analytic search failed without a report" : "analytic search did not return a report");
    return report;
  }, py::arg("candidate"), py::arg("execution_context"), py::arg("service_profile"),
     py::arg("grid"), py::arg("fixed_program_sha256"), py::arg("trials")=64,
     py::arg("candidates")=12, py::arg("beam_width")=3,
     py::arg("allow_profile_assumptions").noconvert()=false, py::arg("trace_path")="",
     py::arg("project_layouts").noconvert()=false, py::arg("arch")="",
     py::arg("buffer_ops").noconvert()=false, py::arg("buffer_atomics").noconvert()=false,
     py::arg("small_tensor_range").noconvert()=false,
     py::arg("hoist_loop_offsets").noconvert()=true,
     py::arg("project_thread_locality").noconvert()=false,
     py::arg("structural_beam_only").noconvert()=false,
     py::arg("structural_mmac_compile_options")=py::none(),
     py::arg("unified_analytic_search").noconvert()=false,
     py::arg("unified_projection_only").noconvert()=false,
     "Native structural beam search with optional pre-score TTGIR layout cleanup.");

  m.def("same_scored_layout", &layoutdp::sameScoredLayout,
        "Compare scored and final TTGIR, allowing leading constant permutations.");

  m.def("score_early_layout", [](mlir::ModuleOp &candidate,
        const std::string &executionContext, const std::string &declaredStage,
        const std::string &serviceProfile, const py::sequence &gridValues,
        bool allowAssumptions, bool includeTrace, unsigned taskBudget, uint64_t pointBudget,
        bool collectPriceKeys, double calendarLimit, unsigned bindingBudget) {
    std::vector<int64_t> grid;
    for (auto value : gridValues) {
      if (!py::isinstance<py::int_>(value) || py::isinstance<py::bool_>(value))
        throw py::value_error("score grid entries must be integers");
      grid.push_back(py::cast<int64_t>(value));
    }
    auto report = [&] {
      py::gil_scoped_release release;
      if (bindingBudget)
        return layoutdp::EarlyLayoutScorer(serviceProfile, allowAssumptions)
            .score(candidate, executionContext, declaredStage, grid, includeTrace, taskBudget,
                   pointBudget, nullptr, collectPriceKeys, calendarLimit, bindingBudget);
      return layoutdp::scoreEarlyLayout(candidate, executionContext, declaredStage,
          serviceProfile, grid, allowAssumptions, includeTrace, taskBudget, pointBudget,
          nullptr, collectPriceKeys, calendarLimit);
    }();
    std::string result; llvm::raw_string_ostream out(result);
    out << llvm::json::Value(std::move(report)); out.flush(); return result;
  }, py::arg("candidate"), py::arg("execution_context"), py::arg("declared_stage"),
     py::arg("service_profile"), py::arg("grid"),
     py::arg("allow_profile_assumptions").noconvert() = false,
     py::arg("include_trace").noconvert() = false,
     py::arg("task_budget") = 1000000, py::arg("ownership_point_budget") = 1048576,
     py::arg("collect_price_keys").noconvert() = false, py::arg("calendar_limit_ns") = 0.,
     py::arg("price_binding_budget") = 0,
     "Optional price_binding_budget traces execution instances in price inventory mode.");

  m.def("schedule_early_services", [](const std::string &graphJSON) {
    auto graph = llvm::json::parse(graphJSON);
    if (!graph) { llvm::consumeError(graph.takeError()); throw py::value_error("invalid service graph JSON"); }
    if (!graph->getAsObject()) throw py::value_error("service graph must be an object");
    auto report = layoutdp::scheduleEarlyServices(*graph->getAsObject());
    std::string result; llvm::raw_string_ostream out(result);
    out << llvm::json::Value(std::move(report)); out.flush(); return result;
  }, py::arg("graph_json"),
     "Schedule semantic resource/latency demands in ns; does not claim kernel coverage or calibrated costs.");

  m.def("early_sector_graph", [](mlir::ModuleOp &module, const std::string &bound,
                                 const std::string &scenario) {
    auto graph = [&] {
      py::gil_scoped_release release;
      return layoutdp::analyzeEarlyLayout(module, bound, layoutdp::layoutTuningStage,
                                          1048576, 16, 16, scenario, false, nullptr,
                                          false, true);
    }();
    std::string result;
    llvm::raw_string_ostream out(result);
    out << llvm::json::Value(std::move(graph));
    out.flush();
    return result;
  }, py::arg("candidate"), py::arg("execution_context"), py::arg("scenario"),
     "Read-only 16-byte segment and lane-stride geometry at one bound CTA/loop scene.");

  m.def("analyze_early_memory_obligation", [](mlir::ModuleOp &module,
        const std::string &bound, const std::string &declaredStage, const std::string &scenario,
        unsigned operation, unsigned segmentBytes, unsigned maxLaneAccessBytes,
        const std::string &relativeAlignmentMode, bool enforceAxisVectorCaps,
        bool exportThreadWork, uint64_t pointBudget) {
    auto report = [&] {
      py::gil_scoped_release release;
      return layoutdp::analyzeEarlyMemoryObligation(module, bound, declaredStage, scenario,
          operation, segmentBytes, maxLaneAccessBytes, relativeAlignmentMode,
          enforceAxisVectorCaps, exportThreadWork, pointBudget);
    }();
    std::string result;
    llvm::raw_string_ostream out(result);
    out << llvm::json::Value(std::move(report));
    out.flush();
    return result;
  }, py::arg("candidate"), py::arg("execution_context"), py::arg("declared_stage"),
     py::arg("scenario"), py::arg("operation_id"), py::arg("segment_bytes") = 16,
     py::arg("max_lane_access_bytes") = 16, py::arg("relative_alignment_mode") = "proved",
     py::arg("enforce_axis_vector_caps") = true, py::arg("export_thread_work") = false,
     py::arg("ownership_point_budget") = 65536,
     "Read-only one-operation memory geometry; no prices or implicit runtime visits.");

  m.def("projected_structural_service", [](mlir::ModuleOp &module, const std::string &bound,
                                           const std::string &profile, std::vector<int64_t> grid) {
    auto result = [&] {
      py::gil_scoped_release release;
      return layoutdp::EarlyLayoutScorer(profile, true).serviceDemand(
          module, bound, layoutdp::layoutTuningStage, grid, nullptr, true);
    }();
    std::string text;
    llvm::raw_string_ostream out(text);
    out << llvm::json::Value(std::move(result));
    out.flush();
    return text;
  }, py::arg("candidate"), py::arg("execution_context"), py::arg("service_profile"),
     py::arg("grid"), "Structural service demand of an early layout-propagated TTGIR copy.");

  m.def("early_cfg_path_service_demand", [](mlir::ModuleOp &module,
          const std::string &bound, const std::string &profile, std::vector<int64_t> grid) {
    auto report = [&] {
      py::gil_scoped_release release;
      return layoutdp::EarlyLayoutScorer(profile, true).earlyReturnResourcePaths(
          module, bound, layoutdp::layoutTuningStage, grid);
    }();
    std::string result;
    llvm::raw_string_ostream out(result);
    out << llvm::json::Value(std::move(report));
    out.flush();
    return result;
  }, py::arg("candidate"), py::arg("execution_context"), py::arg("service_profile"),
     py::arg("grid"), "Read-only structural resource prices of proved early-return CFG paths.");

  m.def("early_wave_supply_resources", [](mlir::ModuleOp &module) {
    auto result = [&] {
      py::gil_scoped_release release;
      auto plan = layoutdp::analyzeEarlyLayout(module, "", layoutdp::layoutTuningStage,
                                              1, 0, 0, "", false);
      llvm::json::Object summary;
      if (auto hash = plan.getString("input_sha256"))
        summary["input_sha256"] = hash->str();
      if (auto *resources = plan.getObject("resources")) {
        summary["pressure_available"] = resources->getBoolean("available").value_or(false);
        summary["packed_words_per_thread"] = resources->getInteger("packed_peak_words_per_thread").value_or(0);
        summary["unpacked_words_per_thread"] = resources->getInteger("unpacked_peak_words_per_thread").value_or(0);
        llvm::json::Object scenarios;
        if (auto *shared = resources->getObject("shared_plan"))
          if (auto *items = shared->getArray("scenarios"))
            for (auto &item : *items)
              if (auto *scenario = item.getAsObject())
                scenarios[scenario->getString("name")->str()] = *scenario->getInteger("allocated_bytes");
        summary["shared_candidates"] = std::move(scenarios);
      }
      return summary;
    }();
    std::string text;
    llvm::raw_string_ostream os(text);
    os << llvm::json::Value(std::move(result));
    os.flush();
    return text;
  }, py::arg("candidate"), "Read-only ordinary-prefix SSA pressure and LDS allocation scenarios.");

  m.def("blocked_store_lanes", &layoutdp::blockedStoreLanes, py::arg("module"));
  m.def("wave_gather_work", &layoutdp::waveGatherWork, py::arg("module"));
  m.def("early_collective_supply_facts", [](mlir::ModuleOp &module) {
    auto result = [&] {
      py::gil_scoped_release release;
      return layoutdp::collective_supply::inspect(module);
    }();
    std::string text;
    llvm::raw_string_ostream out(text);
    out << llvm::json::Value(std::move(result));
    out.flush();
    return text;
  }, py::arg("candidate"), "Read-only projected collective ownership and conversion consumers.");

  m.def("projected_mmac_replica_facts", [](mlir::ModuleOp &module, bool pressure, bool liveSites,
                                               const std::string &executionContext) {
    auto result = [&] {
      py::gil_scoped_release release;
      return layoutdp::mmac_replica::inspect(module, pressure, liveSites, executionContext);
    }();
    std::string text;
    llvm::raw_string_ostream out(text);
    out << llvm::json::Value(std::move(result));
    out.flush();
    return text;
  }, py::arg("candidate"), py::arg("register_pressure") = false, py::arg("live_sites") = false,
     py::arg("execution_context") = "",
     "Read-only projected MMAC ownership, consumer routes, optional SSA pressure and typed visit diagnostics.");

  m.def("analyze_early_layout", [](mlir::ModuleOp &candidate,
        const std::string &executionContext, const std::string &declaredStage,
        uint64_t ownershipPointBudget, unsigned segmentBytes, unsigned maxLaneAccessBytes,
        const std::string &scenarioJSON) {
    auto report = layoutdp::analyzeEarlyLayout(
        candidate, executionContext, declaredStage, ownershipPointBudget, segmentBytes, maxLaneAccessBytes, scenarioJSON);
    std::string result;
    llvm::raw_string_ostream os(result);
    os << llvm::json::Value(std::move(report));
    os.flush();
    return result;
  }, py::arg("candidate"), py::arg("execution_context"),
     py::arg("declared_stage"), py::arg("ownership_point_budget") = 1048576,
     py::arg("segment_bytes") = 0,
     py::arg("max_lane_access_bytes") = 0,
     py::arg("scenario") = "",
     "Read-only early TTGIR graph/ownership export; no passes or cost score.");

  m.def("run_layout_model_search", [](mlir::ModuleOp &candidate,
        const std::string &modelPath, const std::string &modelSHA256,
        const std::string &executionContext, unsigned stages,
        const std::string &arch, const std::string &algorithm,
        unsigned trials, unsigned candidates, unsigned beamWidth,
        unsigned dpVariables, unsigned dpStates,
        const std::string &candidatePolicy, unsigned candidatePool,
        int matrixSize, int kPack, int layoutForce,
        const std::string &dumpPath, const std::string &tracePath) {
    layoutdp::LayoutTuningOptions options;
    options.scorer = "model";
    options.mode = "search";
    options.jointModelPath = modelPath;
    options.jointModelSHA256 = modelSHA256;
    options.jointPolicy = "generic-current-layout-v114";
    options.numStages = stages;
    options.projection = {arch, matrixSize, kPack, layoutForce, stages, executionContext};
    options.algorithm = algorithm;
    options.maxTrials = trials;
    options.maxCandidates = candidates;
    options.beamWidth = beamWidth;
    options.dpVariables = dpVariables;
    options.dpStates = dpStates;
    options.candidatePolicy = candidatePolicy;
    options.candidatePool = candidatePool;
    options.dumpPath = dumpPath;
    options.tracePath = tracePath;
    std::string report;
    if (mlir::failed(layoutdp::tuneLayouts(candidate, options, &report)))
      throw py::value_error("layout model search failed; no ProgramCost fallback");
    return report;
  }, py::arg("candidate"), py::arg("model_path"), py::arg("model_sha256"),
     py::arg("execution_context"), py::arg("stages"), py::arg("arch"),
     py::arg("algorithm") = "beam", py::arg("trials") = 64,
     py::arg("candidates") = 12, py::arg("beam_width") = 3,
     py::arg("dp_variables") = 3, py::arg("dp_states") = 4096,
     py::arg("candidate_policy") = "legacy", py::arg("candidate_pool") = 128,
     py::arg("matrix_instruction_size") = 0, py::arg("kpack") = 1,
     py::arg("mmac_layout_force") = -1, py::arg("dump_path") = "",
     py::arg("trace_path") = "",
     "Run the model-only native layout search and return its absolute score report; explicit inputs, no environment mutation.");

  m.def("score_layout_feature_contract", [](const std::string &modelText,
        const std::string &factsText) {
    auto modelDoc = llvm::json::parse(modelText);
    if (!modelDoc) { llvm::consumeError(modelDoc.takeError()); throw py::value_error("invalid model JSON"); }
    auto factsDoc = llvm::json::parse(factsText);
    if (!factsDoc) { llvm::consumeError(factsDoc.takeError()); throw py::value_error("invalid facts JSON"); }
    if (!modelDoc->getAsObject() || !factsDoc->getAsObject())
      throw py::value_error("invalid feature-contract JSON");
    auto *m = modelDoc->getAsObject(); auto *f = factsDoc->getAsObject();
    auto contract = m->getString("input_contract_sha256");
    if (!contract || contract->empty() || f->getString("input_contract_sha256") != contract ||
        !m->getBoolean("diagnostic_only").value_or(false) ||
        m->getBoolean("deployment_allowed").value_or(true))
      throw py::value_error("unbound or deployable diagnostic feature contract");
    layoutdp::LayoutLearnedModel model; std::string reason;
    if (!layoutdp::readLayoutLearnedModel(*modelDoc, model, reason))
      throw py::value_error(reason);
    auto result = layoutdp::scoreLayoutFacts(model, *f, "contract-diagnostic-only");
    result["input_contract_verified"] = true;
    result["diagnostic_only"] = true;
    std::string text; llvm::raw_string_ostream out(text);
    out << llvm::json::Value(std::move(result)); out.flush(); return text;
  }, py::arg("model_json"), py::arg("facts_json"),
     "Diagnostic-only native score for explicitly bound absolute feature inputs; no search or deployment.");

  m.def("project_layout_resource_contract", [](mlir::ModuleOp &candidate,
        const std::string &arch, unsigned stages, int matrixSize, int kPack,
        int layoutForce, const std::string &executionContext) {
    auto facts = layoutdp::projectLayoutResourceFacts(candidate,
        {arch, matrixSize, kPack, layoutForce, stages, executionContext});
    std::string result; llvm::raw_string_ostream out(result);
    out << llvm::json::Value(std::move(facts)); out.flush(); return result;
  }, py::arg("candidate"), py::arg("arch"), py::arg("stages"),
     py::arg("matrix_instruction_size") = 0, py::arg("kpack") = 1,
     py::arg("mmac_layout_force") = -1, py::arg("execution_context") = "",
     "Read-only fixed resource alternatives at all native live points; no scorer or hardware register counts.");

  m.def("project_layout_transport_closure", [](mlir::ModuleOp &candidate,
        const std::string &arch, unsigned stages, int matrixSize, int kPack,
        int layoutForce, const std::string &executionContext, bool includeLatePointwise,
        bool includeTransportModule) {
    layoutdp::LayoutProjectionConfig config{arch, matrixSize, kPack, layoutForce, stages, executionContext};
    auto facts = includeTransportModule
        ? layoutdp::projectLayoutTransportClosureWithModuleFacts(candidate, config, includeLatePointwise)
        : includeLatePointwise
            ? layoutdp::projectLayoutTransportClosureWithLatePointwiseFacts(candidate, config)
            : layoutdp::projectLayoutTransportClosureFacts(candidate, config);
    std::string result; llvm::raw_string_ostream out(result);
    out << llvm::json::Value(std::move(facts)); out.flush(); return result;
  }, py::arg("candidate"), py::arg("arch"), py::arg("stages"),
     py::arg("matrix_instruction_size") = 0, py::arg("kpack") = 1,
     py::arg("mmac_layout_force") = -1, py::arg("execution_context") = "",
     py::arg("include_late_pointwise") = false, py::arg("include_transport_module") = false,
     "Read-only explicit and implicit LDS transport, optionally with its exact TTGIR analysis clone.");

  m.def("analyze_current_layout_transport_closure", [](mlir::ModuleOp &candidate,
        const std::string &executionContext) {
    auto facts = layoutdp::analyzeCurrentLayoutTransportClosureFacts(candidate, executionContext);
    std::string result; llvm::raw_string_ostream out(result);
    out << llvm::json::Value(std::move(facts)); out.flush(); return result;
  }, py::arg("candidate"), py::arg("execution_context") = "",
     "Read-only transport closure on an already transformed module; no projection, scorer or codegen.");

  m.def("mark_normal_sync_sites", &layoutdp::markNormalSyncSites,
        "Attach provenance locations to an analysis-only normal TTGIR clone.");
  m.def("observe_normal_sync_sites", [](mlir::ModuleOp &clone) {
    auto facts = layoutdp::observeNormalSyncSites(clone);
    std::string result; llvm::raw_string_ostream out(result);
    out << llvm::json::Value(std::move(facts)); out.flush(); return result;
  }, "Run backend synchronous membar on an allocated analysis-only CFG clone.");
  m.def("normal_control_integer_constants", [](mlir::ModuleOp &normal) {
    auto facts = layoutdp::normalIntegerConstants(normal);
    std::string result; llvm::raw_string_ostream out(result);
    out << llvm::json::Value(std::move(facts)); out.flush(); return result;
  }, "Read exact dense integer constants by native ordinary operation ordinal.");

  m.def("analyze_current_layout_collective_facts",
      [](mlir::ModuleOp &candidate, const std::string &executionContext) {
    auto facts = layoutdp::analyzeCurrentLayoutCollectiveFacts(candidate, executionContext);
    std::string result; llvm::raw_string_ostream out(result);
    out << llvm::json::Value(std::move(facts)); out.flush(); return result;
  }, py::arg("candidate"), py::arg("execution_context") = "",
     "Read-only predicate-aware reduce/scan shared plan on current module; no projection or scorer.");

  m.def("project_layout_collective_facts", [](mlir::ModuleOp &candidate,
        const std::string &arch, unsigned stages, int matrixSize, int kPack,
        int layoutForce, const std::string &executionContext) {
    auto facts = layoutdp::projectLayoutCollectiveFacts(candidate,
        {arch, matrixSize, kPack, layoutForce, stages, executionContext});
    std::string result; llvm::raw_string_ostream out(result);
    out << llvm::json::Value(std::move(facts)); out.flush(); return result;
  }, py::arg("candidate"), py::arg("arch"), py::arg("stages"),
     py::arg("matrix_instruction_size") = 0, py::arg("kpack") = 1,
     py::arg("mmac_layout_force") = -1, py::arg("execution_context") = "",
     "Read-only current candidate facts plus predicate-aware per-CTA collective shared plan; diagnostic only.");

  m.def("analyze_current_layout_shared_transport_facts",
      [](mlir::ModuleOp &candidate, const std::string &executionContext) {
    auto facts = layoutdp::analyzeCurrentLayoutSharedTransportFacts(candidate, executionContext);
    std::string result; llvm::raw_string_ostream out(result);
    out << llvm::json::Value(std::move(facts)); out.flush(); return result;
  }, py::arg("candidate"), py::arg("execution_context") = "",
     "Read-only shared transfer facts on current module; no early projection, no scorer.");

  m.def("project_layout_transport_facts", [](mlir::ModuleOp &candidate,
        const std::string &arch, unsigned stages, int matrixSize, int kPack,
        int layoutForce, const std::string &executionContext) {
    auto facts = layoutdp::projectLayoutTransportFacts(candidate,
        {arch, matrixSize, kPack, layoutForce, stages, executionContext});
    std::string result; llvm::raw_string_ostream out(result);
    out << llvm::json::Value(std::move(facts)); out.flush(); return result;
  }, py::arg("candidate"), py::arg("arch"), py::arg("stages"),
     py::arg("matrix_instruction_size") = 0, py::arg("kpack") = 1,
     py::arg("mmac_layout_force") = -1, py::arg("execution_context") = "",
     "Read-only SSA facts plus bounded actual shared transport plan; diagnostic only.");

  m.def("project_layout_ssa_facts", [](mlir::ModuleOp &candidate,
        const std::string &arch, unsigned stages, int matrixSize, int kPack,
        int layoutForce, const std::string &executionContext) {
    auto facts = layoutdp::projectLayoutSSAFacts(candidate,
        {arch, matrixSize, kPack, layoutForce, stages, executionContext});
    std::string result; llvm::raw_string_ostream out(result);
    out << llvm::json::Value(std::move(facts)); out.flush(); return result;
  }, py::arg("candidate"), py::arg("arch"), py::arg("stages"),
     py::arg("matrix_instruction_size") = 0, py::arg("kpack") = 1,
     py::arg("mmac_layout_force") = -1, py::arg("execution_context") = "",
     "Read-only facts and SSA from the same normalized clone; diagnostic only.");

  m.def("enrich_layout_unified_facts", [](const std::string &input) {
    auto doc=llvm::json::parse(input);
    if (!doc) { llvm::consumeError(doc.takeError());throw py::value_error("invalid unified facts JSON"); }
    if (!doc->getAsObject()) throw py::value_error("unified facts must be an object");
    auto facts=layoutdp::enrichLayoutUnifiedFacts(llvm::json::Object(*doc->getAsObject()),true);
    std::string result;llvm::raw_string_ostream out(result);out<<llvm::json::Value(std::move(facts));out.flush();return result;
  },py::arg("facts_json"),"Diagnostic replay of the same C++ derivations used by the native search producer.");

  m.def("project_layout_unified_facts", [](mlir::ModuleOp &candidate,
        const std::string &arch,unsigned stages,int matrixSize,int kPack,
        int layoutForce,const std::string &executionContext,bool diagnostics) {
    auto facts=layoutdp::projectLayoutUnifiedFacts(candidate,{arch,matrixSize,kPack,layoutForce,stages,executionContext},diagnostics);
    std::string result;llvm::raw_string_ostream out(result);out<<llvm::json::Value(std::move(facts));out.flush();return result;
  },py::arg("candidate"),py::arg("arch"),py::arg("stages"),py::arg("matrix_instruction_size")=0,
    py::arg("kpack")=1,py::arg("mmac_layout_force")=-1,py::arg("execution_context")="",py::arg("diagnostics")=false,
    "Native complete183 current-candidate producer also called inside local/beam/DP; read-only module projection.");

  m.def("project_layout_facts", [](mlir::ModuleOp &candidate,
        const std::string &arch, unsigned stages, int matrixSize, int kPack,
        int layoutForce, bool diagnostics, const std::string &executionContext) {
    auto facts = layoutdp::projectLayoutFacts(candidate,
        {arch, matrixSize, kPack, layoutForce, stages, executionContext}, diagnostics);
    std::string result;
    llvm::raw_string_ostream out(result);
    out << llvm::json::Value(std::move(facts));
    out.flush();
    return result;
  }, py::arg("candidate"), py::arg("arch"), py::arg("stages"),
     py::arg("matrix_instruction_size") = 0, py::arg("kpack") = 1,
     py::arg("mmac_layout_force") = -1, py::arg("diagnostics") = false,
     py::arg("execution_context") = "",
     "Read-only current-candidate projection; compact JSON, no domain or scorer.");

  m.def("diagnostic_candidate_context_score",
        [](const std::string &parameters, const layoutdp::CandidateFeatures &candidate,
           const layoutdp::ScopedMemory &memory, const std::string &family,
           const std::array<double, 3> &context) {
    layoutdp::ContextScoreModel model;
    std::istringstream input(parameters);
    if (!layoutdp::readOfflineContextModel(input, model))
      throw py::value_error("invalid diagnostic context model; not a deployment artifact");
    layoutdp::CandidateWorkload workload{family, context};
    layoutdp::ContextFeatures features{};
    std::string reason;
    py::dict result;
    double prediction = std::numeric_limits<double>::infinity();
    layoutdp::CandidateSupport decision;
    if (!layoutdp::buildContextFeatures(candidate, memory, workload, features, reason)) {
      decision.reason = reason;
    } else {
      result["features"] = features;
      decision = layoutdp::assessContext(model, features, workload, prediction);
    }
    result["accepted"] = decision.accepted;
    result["reason"] = decision.reason;
    auto value = [](double x) -> py::object { return std::isfinite(x) ? py::cast(x) : py::none(); };
    result["score"] = value(prediction);
    result["distance_squared"] = value(decision.distanceSquared);
    result["residual_squared"] = value(decision.residualSquared);
    return result;
  });

  auto passes = m.def_submodule("passes");
  init_triton_hcu_passes_ttgpuir(passes.def_submodule("ttgpuir"));

#ifdef __TLE__
  init_hcu_tle_raw_passes(passes.def_submodule("tle_raw"));
#endif

  m.attr("TARGET_TRIPLE") = hcuTargetTriple;
  m.attr("CALLING_CONV_AMDGPU_KERNEL") =
      (unsigned)llvm::CallingConv::AMDGPU_KERNEL;

  m.def("load_dialects", [](mlir::MLIRContext &context) {
    mlir::DialectRegistry registry;
    registry.insert<mlir::triton::hcugpu::TritonHCUGPUDialect>();
    // registry.insert<mlir::ROCDL::ROCDLDialect>();
    mlir::registerROCDLDialectTranslation(registry);
    context.appendDialectRegistry(registry);
    context.loadAllAvailableDialects();
  });

  m.def("attach_target_triple", [](llvm::Module *module) {
    module->setTargetTriple(llvm::Triple(hcuTargetTriple));
  });

  // Set target architecture ISA version
  m.def("set_isa_version", [](llvm::Module *module, const std::string &arch) {
    llvm::AMDGPU::IsaVersion version = llvm::AMDGPU::getIsaVersion(arch);
    addControlConstant(module, "__oclc_ISA_version", /*bitwidth=*/32,
                       version.Major * 1000 + version.Minor * 100 +
                           version.Stepping);
  });

  // Set boolean control constant
  m.def("set_bool_control_constant",
        [](llvm::Module *module, const std::string &name, bool enable) {
          addControlConstant(module, name.c_str(), /*bitwidth=*/8, enable);
        });

  // Set code object ABI version
  m.def("set_abi_version", [](llvm::Module *module, int version) {
    // Inject the control constant into the LLVM module so that device libraries
    // linked against module can resolve their references to it.
    llvm::Type *i32Ty = llvm::Type::getInt32Ty(module->getContext());
    llvm::GlobalVariable *abi = new llvm::GlobalVariable(
        *module, i32Ty, /*isConstant=*/true,
        llvm::GlobalValue::LinkageTypes::LinkOnceODRLinkage,
        llvm::ConstantInt::get(i32Ty, version), "__oclc_ABI_version", nullptr,
        llvm::GlobalValue::ThreadLocalMode::NotThreadLocal, 4);
    abi->setVisibility(llvm::GlobalValue::VisibilityTypes::ProtectedVisibility);
    abi->setAlignment(llvm::MaybeAlign(4));
    abi->setUnnamedAddr(llvm::GlobalValue::UnnamedAddr::Local);

    // Also attach the control attribute on the LLVM module. This is also needed
    // in addition to the above for various transformations to know what code
    // object version we are targeting at.
    module->addModuleFlag(llvm::Module::Error, "amdhsa_code_object_version",
                          version);
  });

  m.def("cleanup_bitcode_metadata", [](llvm::Module *module) {
    // We can have Clang version metadata from device libraries linked in. We
    // don't care about them so drop them.
    if (auto *ident = module->getNamedMetadata("llvm.ident"))
      module->eraseNamedMetadata(ident);
    // Also various OpenCL version details.
    if (auto *openclVersion = module->getNamedMetadata("opencl.ocl.version"))
      module->eraseNamedMetadata(openclVersion);

    // LLVM 22 drops the size operand from lifetime intrinsics, while DTK's
    // older Clang still expects it. Drop these optimization markers at the
    // final IR handoff, after LLVM optimization, preserving executable memory
    // and synchronization operations.
    for (llvm::Function &function : llvm::make_early_inc_range(*module)) {
      auto id = function.getIntrinsicID();
      if (id != llvm::Intrinsic::lifetime_start &&
          id != llvm::Intrinsic::lifetime_end)
        continue;
      for (llvm::User *user : llvm::make_early_inc_range(function.users()))
        llvm::cast<llvm::CallInst>(user)->eraseFromParent();
      function.eraseFromParent();
    }
  });

  m.def("disable_print_inline", [](llvm::Module *module) {
    // List of functions name prefixes we want to forbid inline.
    std::array<const char *, 2> prefixes = {"__ockl_fprintf", "__ockl_printf"};

    for (llvm::Function &f : module->functions()) {
      if (!f.hasName())
        continue;
      llvm::StringRef name = f.getName();

      auto isNamePrefixed = [&name](const char *prefix) {
        return name.starts_with(prefix);
      };

      if (llvm::any_of(prefixes, isNamePrefixed))
        f.addFnAttr(llvm::Attribute::NoInline);
    }
  });

  m.def(
      "assemble_amdgcn",
      [](const std::string &assembly, const std::string &arch,
         const std::string &features) {
        std::string error;

        llvm::Triple triple(hcuTargetTriple);
        const llvm::Target *target =
            llvm::TargetRegistry::lookupTarget(triple, error);
        if (!target)
          throw std::runtime_error("target lookup error: " + error);

        llvm::SourceMgr srcMgr;
        srcMgr.AddNewSourceBuffer(llvm::MemoryBuffer::getMemBuffer(assembly),
                                  llvm::SMLoc());

        const llvm::MCTargetOptions mcOptions;
        std::unique_ptr<llvm::MCRegisterInfo> mri(
            target->createMCRegInfo(triple));
        std::unique_ptr<llvm::MCAsmInfo> mai(
            target->createMCAsmInfo(*mri, triple, mcOptions));
        std::unique_ptr<llvm::MCSubtargetInfo> sti(
            target->createMCSubtargetInfo(triple, arch, features));

        llvm::MCContext ctx(triple, mai.get(), mri.get(), sti.get(), &srcMgr,
                            &mcOptions);
        std::unique_ptr<llvm::MCObjectFileInfo> mofi(
            target->createMCObjectFileInfo(ctx, /*PIC=*/false,
                                           /*LargeCodeModel=*/false));
        ctx.setObjectFileInfo(mofi.get());

        llvm::SmallString<128> cwd;
        if (!llvm::sys::fs::current_path(cwd))
          ctx.setCompilationDir(cwd);

        llvm::SmallVector<char, 0> result;
        llvm::raw_svector_ostream svos(result);

        std::unique_ptr<llvm::MCStreamer> mcStreamer;
        std::unique_ptr<llvm::MCInstrInfo> mcii(target->createMCInstrInfo());

        std::unique_ptr<llvm::MCCodeEmitter> ce(
            target->createMCCodeEmitter(*mcii, ctx));
        std::unique_ptr<llvm::MCAsmBackend> mab(
            target->createMCAsmBackend(*sti, *mri, mcOptions));
        std::unique_ptr<llvm::MCObjectWriter> ow(mab->createObjectWriter(svos));
        mcStreamer.reset(target->createMCObjectStreamer(
            triple, ctx, std::move(mab), std::move(ow), std::move(ce), *sti));

        std::unique_ptr<llvm::MCAsmParser> parser(
            createMCAsmParser(srcMgr, ctx, *mcStreamer, *mai));
        std::unique_ptr<llvm::MCTargetAsmParser> tap(
            target->createMCAsmParser(*sti, *parser, *mcii, mcOptions));
        if (!tap)
          throw std::runtime_error("assembler initializtion error");

        parser->setTargetParser(*tap);
        parser->Run(/*NoInitialTextSection=*/false);

        return py::bytes(std::string(result.begin(), result.end()));
      },
      py::return_value_policy::take_ownership);

  m.def("has_architected_sgprs", [](const std::string &arch) {
    std::string error;
    llvm::Triple triple(hcuTargetTriple);
    const llvm::Target *target =
        llvm::TargetRegistry::lookupTarget(triple, error);
    if (!target)
      throw std::runtime_error("target lookup error: " + error);
    std::unique_ptr<llvm::MCSubtargetInfo> sti(
        target->createMCSubtargetInfo(triple, arch, ""));
    return sti->checkFeatures("+architected-sgprs");
  });

  m.def("supports_multi_cta_launch", [](const std::string &arch) {
    return mlir::triton::HCU::TargetInfo(arch).supportsMultiCTALaunch();
  });

  m.def("need_extern_lib", [](llvm::Module *module, const std::string &lib) {
    for (llvm::Function &f : module->functions()) {
      if (f.hasExternalLinkage() && f.hasName() && !f.hasExactDefinition()) {
        llvm::StringRef funcName = f.getName();
        // The rule for linking the extern lib:
        //    if the function name includes ocml or ockl, link
        //    ocml or ockl accordingly.
        if (funcName.contains(lib))
          return true;
        if (funcName.contains("__nv_")) {
          std::stringstream message;
          message << "Implicit conversion of CUDA " << funcName.str()
                  << " device function has been dropped; "
                  << "please, update your source program to use "
                     "triton.language.extra.<op> "
                  << "to replace triton.language.extra.cuda.<op>";
          throw std::runtime_error(message.str());
        }
      }
    }
    return false;
  });

  m.def("set_all_fn_arg_inreg", [](llvm::Function *fn) {
    for (llvm::Argument &arg : fn->args()) {
      // Check for incompatible attributes.
      if (arg.hasByRefAttr() || arg.hasNestAttr())
        continue;
      arg.addAttr(llvm::Attribute::InReg);
    }
  });

  m.def("link_hsaco",
        [](const std::string &inPath, const std::string &outPath) {
          if (auto errString = lldInvoke(inPath.c_str(), outPath.c_str()))
            throw std::runtime_error("LLD failed to link hsaco source " +
                                     inPath + " into object file " + outPath +
                                     " because " + errString.value());
        });

  m.def("add_scalarize_packed_fops_llvm_pass", [](llvm::Function *fn) {
    mlir::triton::HCU::runScalarizePackedFOpsPass(*fn);
  });

  auto hipBlas = m.def_submodule("hipblas");
  py::class_<HipblasLtInstance>(hipBlas, "HipblasLt")
      .def(py::init<>([&](py::object &workspace) {
        auto wrk_ptr = workspace.attr("data_ptr")().cast<uint64_t>();
        auto wrk_size = workspace.attr("numel")().cast<size_t>() *
                        workspace.attr("element_size")().cast<size_t>();
        return new HipblasLtInstance(wrk_ptr, wrk_size);
      }))
      .def("matmul",
           [](HipblasLtInstance &self, py::object &A, py::object &B,
              py::object &C) {
             auto A_ptr = A.attr("data_ptr")().cast<uint64_t>();
             auto B_ptr = B.attr("data_ptr")().cast<uint64_t>();
             auto C_ptr = C.attr("data_ptr")().cast<uint64_t>();
             auto init = initialize_hipblas_op(A, B, C, std::nullopt);
             self.matmul(init.m, init.n, init.k, A_ptr, B_ptr, C_ptr,
                         init.dtype, init.out_dtype);
           })
      .def("gemm", [](HipblasLtInstance &self, py::object &A, py::object &B,
                      py::object &C, py::object &D, float alpha, float beta) {
        auto A_ptr = A.attr("data_ptr")().cast<uint64_t>();
        auto B_ptr = B.attr("data_ptr")().cast<uint64_t>();
        auto C_ptr = C.attr("data_ptr")().cast<uint64_t>();
        auto D_ptr = D.attr("data_ptr")().cast<uint64_t>();
        auto init = initialize_hipblas_op(A, B, D, C);
        self.gemm(init.m, init.n, init.k, A_ptr, B_ptr, C_ptr, D_ptr,
                  init.dtype, init.out_dtype, alpha, beta);
      });
}
