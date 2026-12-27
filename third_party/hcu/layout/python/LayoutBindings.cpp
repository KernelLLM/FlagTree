#include "HCULayout/LayoutPlanning.h"
#include "HCULayout/Passes.h"
#include "mlir/Pass/PassManager.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
namespace {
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


} // namespace

void init_hcu_local_calendar(py::module &layout);

void init_hcu_layout(py::module &m) {
  auto layout = m.def_submodule("layout");
  init_hcu_local_calendar(layout);
  layout.def("remap_programs", &mlir::triton::gpu::remapHcuPrograms);
  layout.def("active_program_prefix", &mlir::triton::gpu::activeProgramPrefix);
  layout.def("early_read_packets", &mlir::triton::gpu::earlyReadPackets);
  layout.def("schedule_index_packets", &mlir::triton::gpu::scheduleIndexPackets);
  layout.def("group_read_iterations", &mlir::triton::gpu::groupReadIterations);
  layout.def("plan_matrix_feed", &mlir::triton::gpu::planMatrixFeed);
  layout.def("forward_private_stores", &mlir::triton::gpu::forwardPrivateStores);
  layout.def("group_programs", [](mlir::ModuleOp module, unsigned axis, unsigned extent,
                                  unsigned count, const std::vector<unsigned> &disjoint,
                                  const std::string &mapping, bool apply) {
    return PyPlanningSession::checked(mlir::triton::gpu::groupHcuPrograms(
        module, axis, extent, count, disjoint, mapping, apply));
  });
  layout.def("partition_work", [](mlir::ModuleOp module, unsigned axis, unsigned factor,
                                  const std::vector<unsigned> &disjoint, unsigned waves, bool apply) {
    return PyPlanningSession::checked(mlir::triton::gpu::partitionHcuWork(
        module, axis, factor, disjoint, waves, apply));
  });
  layout.def("partition_cta", [](mlir::ModuleOp module, unsigned axis, unsigned tiles,
                                  unsigned minimum, const std::vector<unsigned> &disjoint,
                                  unsigned waves, bool apply) {
    return PyPlanningSession::checked(mlir::triton::gpu::partitionHcuCta(
        module, axis, tiles, minimum, disjoint, waves, apply));
  });
  layout.def("written_arguments", [](mlir::ModuleOp module) {
    return PyPlanningSession::checked(mlir::triton::gpu::writtenHcuArguments(module));
  });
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

  layout.def("finish_candidate", [](mlir::ModuleOp module) {
    if (auto error = mlir::triton::gpu::finishHcuLayoutCandidate(module))
      throw std::invalid_argument(llvm::toString(std::move(error)));
  });
  layout.def("add_accelerate_matmul_candidates",
             [](mlir::PassManager &pm, const std::string &arch, int instr,
                int kpack, int force) {
    pm.addPass(mlir::createHCULayoutAccelerateMatmulPass(arch, instr, kpack, force));
  });
  layout.def("add_fp8_conversions", [](mlir::PassManager &pm) {
    pm.addPass(mlir::createHCULayoutFp8ConversionsPass());
  });
  layout.def("add_specialize_launch",
             [](mlir::PassManager &pm, std::array<unsigned, 3> grid,
                const std::vector<std::pair<unsigned, int64_t>> &integers) {
    pm.addPass(mlir::createHCULayoutSpecializeLaunchPass(grid, integers));
  });
  layout.def("add_repeated_reads", [](mlir::PassManager &pm, unsigned waves) {
    pm.addPass(mlir::createHCULayoutRepeatedReadsPass(waves));
  });
  layout.def("add_reduction_payload", [](mlir::PassManager &pm) {
    pm.addPass(mlir::createHCULayoutReductionPayloadPass());
  });
  layout.def("add_active_tile", [](mlir::PassManager &pm, int instructionSize) {
    pm.addPass(mlir::createHCULayoutActiveTilePass(instructionSize));
  });
}
