// Bounded proof receipts for unsupported service instances. None of these
// observations is an assumed execution count or a zero-cost replacement.
#ifndef TRITON_HCU_LAYOUT_TUNING_SERVICE_EVIDENCE_H
#define TRITON_HCU_LAYOUT_TUNING_SERVICE_EVIDENCE_H

#include "Analysis/MemoryAccess.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/Error.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include <limits>

namespace layoutdp::service_evidence {

using Object = llvm::json::Object;
using Array = llvm::json::Array;

// A use-def walk only establishes an observed dependency. Region arguments,
// loops or truncated walks do not establish independence.
inline const char *dependency(mlir::Value root) {
  if (!root)
    return "none";
  llvm::SmallVector<mlir::Value, 16> pending{root};
  llvm::DenseSet<mlir::Value> seen;
  bool unresolved = false;
  while (!pending.empty()) {
    auto v = pending.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    if (seen.size() > 128)
      return "unknown";
    auto *op = v.getDefiningOp();
    if (!op) {
      auto arg = mlir::dyn_cast<mlir::BlockArgument>(v);
      auto fn = arg ? mlir::dyn_cast<mlir::triton::FuncOp>(arg.getOwner()->getParentOp())
                    : mlir::triton::FuncOp{};
      unresolved |= !fn || fn.getBody().empty() || &fn.getBody().front() != arg.getOwner();
      continue;
    }
    llvm::StringRef name = op->getName().getStringRef();
    if (name == "tt.load" || name.starts_with("hcug.buffer_load") ||
        name.starts_with("tt.atomic") || name.starts_with("hcug.buffer_atomic"))
      return "read-dependent";
    if (op->getNumRegions() || !(name.starts_with("arith.") || name.starts_with("math.") ||
        name == "tt.get_program_id" || name == "tt.get_num_programs" ||
        name == "tt.make_range" || name == "tt.addptr" || name == "tt.splat" ||
        name == "tt.broadcast" || name == "tt.expand_dims" || name == "ttg.convert_layout" ||
        name == "tt.reshape" || name == "tt.trans"))
      unresolved = true;
    if (op->getNumOperands() > 128 || pending.size() + op->getNumOperands() > 256)
      return "unknown";
    pending.append(op->operand_begin(), op->operand_end());
  }
  return unresolved ? "unknown" : "static-or-abi";
}

inline Object access(mlir::Operation *op, int64_t id, const Object *row) {
  auto name = op->getName().getStringRef();
  const bool atomic = name.starts_with("tt.atomic") || name.starts_with("hcug.buffer_atomic");
  Object detail{{"operation", id}, {"semantic", name.str()}, {"atomic", atomic},
                {"geometry_available", row && row->getBoolean("available").value_or(false)},
                {"hardware_transactions_claimed", false}};
  if (row) {
    if (auto cause = row->getString("reason")) detail["reason"] = cause->str();
    if (row->getBoolean("executed_in_scenario") == false) {
      detail["inactive"] = true;
      return detail;
    }
    // Counts refer to different units. Never charge both register slots and
    // segmented batches for the same access or infer cross-CTA reuse.
    for (const auto *key : {"active_element_slots", "element_bytes", "access_batches", "base_alignment_bytes",
                            "batch_bytes", "batch_segment_count", "segment_bytes", "pointer_argument"})
      if (auto count = row->getInteger(key)) detail[key] = *count;
    if (auto known = row->getBoolean("mask_known")) detail["mask_known"] = *known;
    if (const auto *proof = row->getObject("scalar_literal_true_mask_reuse"))
      detail["scalar_literal_true_mask_reuse"] = Object(*proof);
    if (auto *geometry = row->getObject("buffer_batch_geometry")) {
      if (auto packet = geometry->getInteger("packets_per_wave")) detail["packets_per_wave"] = *packet;
      if (auto phase = geometry->getInteger("first_relative_byte")) detail["first_relative_byte"] = *phase;
      if (auto pattern = geometry->getString("lane_pattern")) detail["lane_pattern"] = pattern->str();
    }
    auto slots = row->getInteger("active_element_slots"), bytes = row->getInteger("element_bytes");
    auto distinct = row->getInteger("batch_bytes");
    if (slots && bytes && distinct && *slots >= 0 && *bytes > 0 && *distinct >= 0 &&
        row->getBoolean("mask_known") == true && !row->get("symbolic_anchors") &&
        !row->get("buffer_uniform_translation"))
      detail["repeated_within_batch"] = __int128(*slots) * *bytes > *distinct;
  }
  if (atomic) {
    detail["conflict_order"] = "unknown";
    return detail;
  }
  auto memory = mlir::triton::HCU::describeMemoryAccess(op);
  if (!memory)
    return detail;
  detail["direction"] = memory->store ? "store" : "load";
  detail["path"] = memory->offsets ? "buffer" : "global";
  detail["pointer_dependency"] = dependency(memory->pointer);
  detail["offset_dependency"] = dependency(memory->offsets);
  detail["predicate_dependency"] = dependency(memory->mask);
  if (!memory->payload)
    return detail;
  auto type = memory->payload.getType();
  int64_t count = 1;
  if (auto tensor = mlir::dyn_cast<mlir::RankedTensorType>(type)) {
    if (!tensor.hasStaticShape()) return detail;
    count = tensor.getNumElements();
    type = tensor.getElementType();
  }
  if (!type.isIntOrFloat() || count <= 0)
    return detail;
  if (type.getIntOrFloatBitWidth() % 8 != 0) return detail;
  int64_t bytes = type.getIntOrFloatBitWidth() / 8;
  if (bytes <= 0 || count > std::numeric_limits<int64_t>::max() / bytes)
    return detail;
  // Conditional on reaching this IR operation exactly once. A mask can only
  // decrease logical payload. Physical copies, line fill and retries are not
  // bounded by this number.
  detail["logical_payload_bytes_per_visit"] =
      Object{{"lower", memory->mask && !detail.get("scalar_literal_true_mask_reuse")
                           ? int64_t(0) : count * bytes}, {"upper", count * bytes}};
  return detail;
}

template <typename Scene>
inline Object sceneGap(const Scene &scene, llvm::ArrayRef<mlir::Operation *> operations,
                       int64_t cta, int64_t sceneId, int64_t focus, int64_t builtTasks) {
  Array work;
  // Preserve the first gap even when the diagnostic roster is truncated.
  auto emit = [&](int64_t id) {
    if (id < 0 || size_t(id) >= operations.size())
      return;
    auto it = scene.find(id);
    work.push_back(access(operations[id], id, it == scene.end() ? nullptr : it->second));
  };
  emit(focus);
  for (const auto &entry : scene) {
    if (work.size() == 64) break;
    if (entry.first != focus) emit(entry.first);
  }
  bool truncated = work.size() < scene.size() + (scene.find(focus) == scene.end());
  return Object{{"domain", "memory"}, {"operation", focus}, {"cta", cta}, {"scene", sceneId},
                {"partial_graph_tasks", builtTasks}, {"scope", "one-inspected-cta-scene"},
                {"truncated", truncated}, {"accesses", std::move(work)}, {"duration_available", false}};
}

inline Object contextGap(mlir::ModuleOp module, llvm::StringRef payload, llvm::StringRef reason) {
  Object result{{"domain", "execution-context"}, {"failure", reason.str()}, {"duration_available", false}};
  auto parsed = llvm::json::parse(payload);
  if (!parsed) {
    llvm::consumeError(parsed.takeError());
    return result;
  }
  auto *root = parsed->getAsObject();
  auto *args = root ? root->getArray("arguments") : nullptr;
  if (!args || reason != "execution context tensor metadata/type mismatch")
    return result;
  for (auto fn : module.getOps<mlir::triton::FuncOp>()) {
    if (fn.getBody().empty()) continue;
    auto &block = fn.getBody().front();
    if (block.getNumArguments() != args->size()) continue;
    for (unsigned i = 0; i < args->size(); ++i) {
      auto *row = (*args)[i].getAsObject();
      auto *tensor = row ? row->getObject("tensor") : nullptr;
      auto ptr = mlir::dyn_cast<mlir::triton::PointerType>(block.getArgument(i).getType());
      if (!ptr || !tensor || !ptr.getPointeeType().isIntOrFloat()) continue;
      auto observed = tensor->getInteger("element_bytes");
      int64_t expected = (ptr.getPointeeType().getIntOrFloatBitWidth() + 7) / 8;
      if (observed && *observed != expected) {
        result["argument"] = int64_t(i);
        result["tensor_element_bytes"] = *observed;
        result["abi_element_bytes"] = expected;
        return result;
      }
    }
  }
  return result;
}

} // namespace layoutdp::service_evidence
#endif
