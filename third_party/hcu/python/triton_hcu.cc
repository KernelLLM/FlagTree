#include "TritonHCUGPUTransforms/LayoutCapabilities.h"
#include "Dialect/TritonHCUGPU/IR/Dialect.h"
#include "TritonHCUGPUToLLVM/Passes.h"
#include "TritonHCUGPUToLLVM/TargetUtils.h"
#include "TritonHCUGPUTransforms/Passes.h"
#include "hcu/include/hipblas_instance.h"
#include "hcu/include/hipblas_types.h"
#include "lib/TritonHCUGPUToLLVM/TargetInfo.h"
#include "lld/Common/Driver.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/ROCDL/ROCDLToLLVMIRTranslation.h"
#include "passes.h"
#include "triton/Dialect/TritonGPU/Transforms/LayoutPlanning.h"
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

struct PyPlanningSession {
  py::object owner;
  mlir::triton::gpu::HcuLayoutSession native;

  explicit PyPlanningSession(py::object module)
      : owner(std::move(module)), native(mlir::triton::gpu::createHcuLayoutSession(owner.cast<mlir::ModuleOp>())) {}

  template <class T> static T checked(llvm::Expected<T> result) {
    if (!result) throw std::invalid_argument(llvm::toString(result.takeError()));
    return std::move(*result);
  }
  std::string catalog(unsigned cap, bool seeds) { return checked(native.catalog(cap, seeds)); }
  std::string infer(const std::string &op, const std::string &side, unsigned index, const std::string &encoding) {
    return checked(native.infer(op, side, index, encoding));
  }
  std::string guide(const std::string &op, const std::string &side, unsigned index, const std::string &encoding) {
    return checked(native.guide(op, side, index, encoding));
  }
  std::vector<unsigned> intern(const std::vector<std::string> &spellings) {
    std::vector<unsigned> result;
    result.reserve(spellings.size());
    for (const auto &spelling : spellings) result.push_back(native.intern(spelling));
    return result;
  }
  using PortRequest = std::tuple<std::string, std::string, unsigned, unsigned>;
  py::list inferMany(const std::vector<PortRequest> &requests) {
    py::list rows;
    for (const auto &request : requests) {
      auto result = std::apply(native.inferById, request);
      if (result) rows.append(py::make_tuple(*result, py::none()));
      else rows.append(py::make_tuple(py::none(), llvm::toString(result.takeError())));
    }
    return rows;
  }
  mlir::ModuleOp materialize(const std::string &plan) { return checked(native.materialize(plan)); }
};

void init_triton_hcu_passes_ttgpuir(py::module &&m) {
  using namespace mlir::triton;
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
  ADD_PASS_OPTION_WRAPPER_5("add_accelerate_matmul_candidates",
                            mlir::createTritonHCUGPUAccelerateMatmul,
                            const std::string, int, int, int, bool);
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
  m.doc() = "Python bindings to the HCU Triton backend";

  auto layout = m.def_submodule("layout");
  layout.def("arguments", [](mlir::ModuleOp module) {
    auto result = mlir::triton::gpu::exportHcuKernelArguments(module);
    if (!result)
      throw std::invalid_argument(llvm::toString(result.takeError()));
    return std::move(*result);
  }, py::arg("module"));
  layout.def("clone", [](mlir::ModuleOp module) {
    return mlir::cast<mlir::ModuleOp>(module->clone());
  }, py::arg("module"), py::return_value_policy::take_ownership);
  layout.def("supports_pointwise_topology", &mlir::triton::gpu::supportsHcuPointwiseTopology,
             py::arg("module"));
  layout.def("retarget_pointwise_topology", [](mlir::ModuleOp module, unsigned numWarps) {
    auto result = mlir::triton::gpu::retargetHcuPointwiseTopology(module, numWarps);
    if (!result) throw std::invalid_argument(llvm::toString(result.takeError()));
    return *result;
  }, py::arg("module"), py::arg("num_warps"), py::return_value_policy::take_ownership);
  layout.def("analyze", [](mlir::ModuleOp module, unsigned maxCandidates, bool emitCandidates) {
    auto result = mlir::triton::gpu::analyzeHcuLayoutModule(module, maxCandidates, emitCandidates);
    if (!result)
      throw std::invalid_argument(llvm::toString(result.takeError()));
    return std::move(*result);
  }, py::arg("module"), py::arg("max_candidates") = 64, py::arg("emit_candidates") = true);
  layout.def("facts", [](mlir::ModuleOp module, const std::vector<std::string> &roles) {
    auto result = mlir::triton::gpu::exportHcuLayoutFacts(module, roles);
    if (!result) throw std::invalid_argument(llvm::toString(result.takeError()));
    return std::move(*result);
  }, py::arg("module"), py::arg("roles") = std::vector<std::string>{});
  layout.def("anchor_facts", [](mlir::ModuleOp module, const std::vector<std::string> &roles,
                                const std::vector<std::string> &origins) {
    auto result = mlir::triton::gpu::exportHcuLayoutAnchorFacts(module, roles, origins);
    if (!result) throw std::invalid_argument(llvm::toString(result.takeError()));
    return std::move(*result);
  }, py::arg("module"), py::arg("roles"), py::arg("origins"));
  layout.def("prepare", [](mlir::ModuleOp module) {
    auto result = mlir::triton::gpu::prepareHcuLayoutModule(module);
    if (!result)
      throw std::invalid_argument(llvm::toString(result.takeError()));
    return *result;
  }, py::arg("module"), py::return_value_policy::take_ownership);
  layout.def("add_cse_with_origins", &mlir::triton::gpu::addHcuLayoutCSE);
  layout.def("project_dot_supplies", [](mlir::ModuleOp module,
                                        std::optional<std::vector<unsigned>> selected) {
    if (!module->hasAttr("hcu.layout.candidate"))
      throw std::invalid_argument("Dot supply planning requires a private candidate");
    if (!selected)
      return mlir::triton::gpu::projectHcuDotSupplies(module);
    unsigned count = mlir::triton::gpu::projectHcuDotSupplies(
        module, llvm::ArrayRef<unsigned>(*selected));
    if (llvm::any_of(*selected, [count](unsigned i) { return i >= count; }))
      throw std::invalid_argument("Selected dot supply is absent");
    return count;
  }, py::arg("module"), py::arg("selected") = py::none());
  layout.def("finish_candidate", [](mlir::ModuleOp module) {
    using namespace mlir;
    using namespace mlir::triton::gpu;
    if (!module->hasAttr("hcu.layout.candidate"))
      throw std::invalid_argument("Missing materialized layout contract");
    if (auto error = checkHcuLayoutCapabilities(module))
      throw std::invalid_argument(llvm::toString(std::move(error)));
    // The wait pass must be idempotent on the actual published IR. Never
    // substitute a re-lowered copy for the one being scored.
    bool waits = false;
    module.walk([&](Operation *op) {
      waits |= op->getName().getStringRef().contains("async_wait");
    });
    if (!mlir::triton::HCU::checkFrozenAsyncCopies(module))
      throw std::invalid_argument("Unsupported frozen direct-to-LDS transfer");
    if (waits) {
      OwningOpRef<ModuleOp> probe(cast<ModuleOp>(module->clone()));
      auto before = hcuLayoutModuleFingerprint(*probe);
      PassManager pm(module.getContext());
      pm.addPass(createTritonHCUGPUUpdateAsyncWaitCount({std::string("gfx936")}));
      if (failed(pm.run(*probe)) || hcuLayoutModuleFingerprint(*probe) != before)
        throw std::invalid_argument("Late layout changed the async wait contract");
    }
    module.walk([](Operation *op) {
      op->removeAttr("hcu.layout.frozen");
      op->removeAttr("hcu.layout.candidate");
      op->removeAttr("hcu.layout.original_mma");
      op->removeAttr("hcu.layout.hoisted");
    });
  });
  layout.def("prepare_in_place", [](mlir::ModuleOp module) {
    if (auto error = mlir::triton::gpu::prepareHcuLayoutModuleInPlace(module))
      throw std::invalid_argument(llvm::toString(std::move(error)));
  }, py::arg("module"));
  layout.def("mark_lineage", [](mlir::ModuleOp module) {
    auto result = mlir::triton::gpu::markHcuLayoutLineage(module);
    if (!result)
      throw std::invalid_argument(llvm::toString(result.takeError()));
    return *result;
  }, py::arg("module"), py::return_value_policy::take_ownership);
  layout.def("cse_preserving_origins", [](mlir::ModuleOp module) {
    auto result = mlir::triton::gpu::cseHcuLayoutModule(module);
    if (!result)
      throw std::invalid_argument(llvm::toString(result.takeError()));
    return *result;
  }, py::arg("module"), py::return_value_policy::take_ownership);
  layout.def("cse_in_place", [](mlir::ModuleOp module) {
    // Only the owned, already verified compiler continuation uses this entry.
    // The cleaned result is verified by cseHcuLayoutModuleInPlace.
    if (auto error = mlir::triton::gpu::cseHcuLayoutModuleInPlace(module))
      throw std::invalid_argument(llvm::toString(std::move(error)));
  }, py::arg("module"));
  layout.def("trace_frozen", [](mlir::PassManager &pm) {
    auto first = mlir::triton::gpu::traceFrozenHcuLayouts(pm);
    return py::cpp_function([first]() { return *first; });
  });
  layout.def("observe_lds", [](mlir::PassManager &pm, std::vector<std::string> origins) {
    auto facts = mlir::triton::gpu::observeHcuSharedLayouts(pm, std::move(origins));
    return py::cpp_function([facts]() { return *facts; });
  });
  py::class_<PyPlanningSession>(layout, "PlanningSession")
      .def(py::init<py::object>())
      .def_property_readonly("token", [](PyPlanningSession &session) { return session.native.token; })
      .def("catalog", &PyPlanningSession::catalog)
      .def("intern", &PyPlanningSession::intern)
      .def("infer", &PyPlanningSession::infer)
      .def("guide", &PyPlanningSession::guide)
      .def("infer_many", &PyPlanningSession::inferMany)
      .def("materialize", &PyPlanningSession::materialize, py::return_value_policy::take_ownership);
  layout.attr("planning_session") = layout.attr("PlanningSession");
  layout.def("inference_session", [](py::object owner) {
    auto infer = mlir::triton::gpu::createHcuLayoutInference(owner.cast<mlir::ModuleOp>());
    // Keep the Python ModuleOp (and its context) alive with the callable.
    return py::cpp_function([owner, infer](const std::string &operation,
                                          const std::string &side, unsigned index,
                                          const std::string &encoding) {
      auto result = infer(operation, side, index, encoding);
      if (!result)
        throw std::invalid_argument(llvm::toString(result.takeError()));
      return *result;
    });
  }, py::arg("module"));
  layout.def("guidance_session", [](py::object owner) {
    auto guide = mlir::triton::gpu::createHcuLayoutGuidance(owner.cast<mlir::ModuleOp>());
    return py::cpp_function([owner, guide](const std::string &operation,
                                          const std::string &side, unsigned index,
                                          const std::string &encoding) {
      auto result = guide(operation, side, index, encoding);
      if (!result) throw std::invalid_argument(llvm::toString(result.takeError()));
      return *result;
    });
  }, py::arg("module"));
  layout.def("infer", [](mlir::ModuleOp module, const std::string &operation,
                         const std::string &side, unsigned index,
                         const std::string &encoding) {
    auto result = mlir::triton::gpu::inferHcuLayoutConfig(module, operation, side, index, encoding);
    if (!result)
      throw std::invalid_argument(llvm::toString(result.takeError()));
    return std::move(*result);
  }, py::arg("module"), py::arg("operation_id"), py::arg("side"),
     py::arg("index"), py::arg("encoding"));
  layout.def("canonicalize_observable_state", [](mlir::ModuleOp module) {
    auto result = mlir::triton::gpu::canonicalizeHcuObservableState(module);
    if (!result) throw std::invalid_argument(llvm::toString(result.takeError()));
    return py::make_tuple(py::cast(mlir::ModuleOp(result->module), py::return_value_policy::take_ownership),
                          result->proof);
  }, py::arg("module"));
  layout.def("canonicalize_physical_encodings", [](mlir::ModuleOp module) {
    auto result = mlir::triton::gpu::canonicalizeHcuPhysicalEncodings(module);
    if (!result) throw std::invalid_argument(llvm::toString(result.takeError()));
    return py::make_tuple(py::cast(mlir::ModuleOp(result->module), py::return_value_policy::take_ownership),
                          result->proof);
  }, py::arg("module"));
  layout.def("check_capabilities", [](mlir::ModuleOp module) {
    if (auto error = mlir::triton::gpu::checkHcuLayoutCapabilities(module))
      throw std::invalid_argument(llvm::toString(std::move(error)));
  }, py::arg("module"));
  layout.def("reconcile_casts", &mlir::triton::gpu::reconcileHcuLayoutCasts, py::arg("module"));
  layout.def("pack_static_fields", [](mlir::ModuleOp module, const std::string &mode) {
    auto result = mlir::triton::gpu::packHcuStaticFields(module, mode);
    if (!result) throw std::invalid_argument(llvm::toString(result.takeError()));
    return py::make_tuple(py::cast(mlir::ModuleOp(result->module), py::return_value_policy::take_ownership),
                          result->proof);
  }, py::arg("module"), py::arg("mode"));
  layout.def("materialization_session", [](py::object owner) {
    auto materialize = mlir::triton::gpu::createHcuLayoutMaterialization(owner.cast<mlir::ModuleOp>());
    return py::cpp_function([owner, materialize](const std::string &plan) {
      auto result = materialize(plan);
      if (!result) throw std::invalid_argument(llvm::toString(result.takeError()));
      return py::cast(mlir::ModuleOp(*result), py::return_value_policy::take_ownership);
    });
  }, py::arg("module"));
  layout.def("materialize", [](mlir::ModuleOp module, const std::string &plan) {
    auto result = mlir::triton::gpu::materializeHcuLayoutModule(module, plan);
    if (!result)
      throw std::invalid_argument(llvm::toString(result.takeError()));
    return *result;
  }, py::arg("module"), py::arg("plan_json"),
     py::return_value_policy::take_ownership);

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
