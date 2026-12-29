// Preserve task precedence, issue order, resource channels and holds.
#pragma once

#include "ScoreRecords.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalyticExecution.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalyticTiming.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/bit.h"

namespace layoutdp::scoring {

struct CTATaskTemplate {
  unsigned begin;
  unsigned end;
  std::vector<unsigned> resources;
};

// Canonicalize just resource labels and the absolute task numbering. The
// ordered key preserves durations, channels, both kinds of dependency, and all
// repeated uses of the same resource. Each invocation retains its real IDs.
inline std::optional<std::vector<uint64_t>> ctaTaskKey(
    const EarlyServiceGraph &graph, unsigned begin, std::vector<unsigned> &resources) {
  std::vector<uint64_t> key;
  llvm::DenseMap<unsigned, unsigned> localResources;
  auto appendResource = [&](unsigned id) {
    auto [entry, added] = localResources.try_emplace(id, resources.size());
    if (added)
      resources.push_back(id);
    key.push_back(entry->second);
    key.push_back(graph.resources[id].channels);
  };
  auto appendEdges = [&](llvm::ArrayRef<unsigned> edges, unsigned index) {
    key.push_back(edges.size());
    for (auto edge : edges) {
      if (edge < begin || edge >= index)
        return false;
      key.push_back(edge - begin);
    }
    return true;
  };
  for (unsigned index = begin; index < graph.tasks.size(); ++index) {
    const auto &task = graph.tasks[index];
    key.push_back(llvm::bit_cast<uint64_t>(task.latency));
    key.push_back(llvm::bit_cast<uint64_t>(task.issueReleaseDelay));
    if (!appendEdges(task.dependencies, index) || !appendEdges(task.issueDependencies, index))
      return std::nullopt;
    key.push_back(task.requests.size());
    for (const auto &request : task.requests) {
      appendResource(request.resource);
      key.push_back(llvm::bit_cast<uint64_t>(request.duration));
    }
    key.push_back(task.holds.size());
    for (auto hold : task.holds)
      appendResource(hold);
  }
  return key;
}

// The optional matrix diagnostic still consumes the public expansion report.
inline std::vector<EarlyExecutionInstance> readScoreInstances(const Array &tasks) {
  std::vector<EarlyExecutionInstance> instances;
  instances.reserve(tasks.size());
  for (const auto &value : tasks) {
    const auto &row = *value.getAsObject();
    EarlyExecutionInstance instance{
        *row.getInteger("operation"), *row.getString("semantic"),
        *row.getInteger("scene_index"), row.getString("memory_effect") == "none",
        !row.getArray("iteration_path")->empty(), {}};
    for (const auto &dependency : *row.getArray("dependencies"))
      instance.dependencies.push_back(*dependency.getAsInteger());
    instances.push_back(std::move(instance));
  }
  return instances;
}

using Services = llvm::SmallVector<EarlyServiceRequest, 2>;
using Holds = llvm::SmallVector<unsigned, 1>;

// The scheduler sees only the resulting task graph, not the original MLIR or
// the price catalog. Non-trace builds do not retain labels.
class ServiceGraphBuilder {
  EarlyServiceGraph &graph;
  bool includeTrace;
  llvm::StringMap<unsigned> resourceIDs;

public:
  ServiceGraphBuilder(EarlyServiceGraph &graph, bool issueEdges, bool trace)
      : graph(graph), includeTrace(trace) {
    graph.issueEdges = issueEdges;
  }

  unsigned resource(llvm::StringRef name, unsigned channels = 1) {
    auto [it, inserted] = resourceIDs.try_emplace(name, graph.resources.size());
    if (inserted)
      graph.resources.push_back({name.str(), channels});
    return it->second;
  }

  template <typename Dependencies>
  int64_t task(llvm::StringRef label, const Dependencies &deps, double latency,
               Services services, const IDs &issueDeps = {}, Holds holds = {}) {
    int64_t id = graph.tasks.size();
    EarlyServiceTask row;
    if (includeTrace)
      row.label = label.str();
    row.latency = latency;
    row.dependencies.assign(deps.begin(), deps.end());
    if (graph.issueEdges)
      row.issueDependencies.assign(issueDeps.begin(), issueDeps.end());
    row.requests = std::move(services);
    row.holds = std::move(holds);
    graph.tasks.push_back(std::move(row));
    return id;
  }

  EarlyServiceRequest service(llvm::StringRef name, double duration) {
    return EarlyServiceRequest{resource(name), duration};
  }
};

} // namespace layoutdp::scoring
