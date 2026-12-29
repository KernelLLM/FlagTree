// Preserve service identities, per-instance bindings and unresolved evidence.
#pragma once

#include "ServiceProfile.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalyticExecution.h"

namespace layoutdp::scoring {

struct PriceKeyInventory {
  using Entry = std::pair<Object, int64_t>;
  std::map<std::string, Entry> lookups;
  std::map<std::pair<std::string, int64_t>, Entry> proofs;
  std::map<std::pair<BufferConcurrencyKey, bool>, Entry> ordinaryBuffers;
  std::map<BufferConcurrencyKey, Entry> indirectBuffers;
  std::map<CompactBufferKey, Entry> compactBuffers;
  std::map<StaticBufferKey, Entry> staticBuffers;


  // Entry addresses are stable in the ordered maps above. Assign the final
  // indices only when serializing, after all alternative keys are grouped.
  struct Binding {
    Object node;
    std::vector<const Entry *> services, blocks;
  };
  std::vector<Binding> bindings;
  std::map<int64_t, std::vector<const Entry *>> reductionServices;
  unsigned bindingBudget = 0;
  bool bindingsTruncated = false;

  bool tracing() const { return bindingBudget && !bindingsTruncated; }

  void bind(const Entry &entry, bool proof = false) {
    if (!tracing())
      return;
    if (bindings.empty()) {
      // Reduction keys are looked up once before the first CTA.
      if (!proof)
        if (auto *witness = entry.first.getObject("witness"))
          if (auto operation = witness->getInteger("operation"))
            reductionServices[*operation].push_back(&entry);
      return;
    }
    auto &binding = bindings.back();
    (proof ? binding.blocks : binding.services).push_back(&entry);
  }

  void begin(int64_t cta, int64_t index, const EarlyExecutionInstance &instance,
             int64_t waves, int64_t residents) {
    Array deps;
    for (auto dependency : instance.dependencies)
      deps.push_back(dependency);
    Object node{{"cta", cta}, {"index", index}, {"operation", instance.operation},
                {"semantic", instance.name.str()}, {"scene", instance.scene},
                {"dependencies", std::move(deps)}, {"waves", waves}, {"residents", residents}};
    bindings.push_back({std::move(node), {}, {}});
    auto it = reductionServices.find(instance.operation);
    if (it != reductionServices.end())
      bindings.back().services = it->second;
  }

  static Object lookup(llvm::StringRef table, Array keys, bool missing) {
    return Object{{"table", table.str()}, {"keys", std::move(keys)}, {"missing", missing}};
  }
  template <typename Map, typename Key, typename MakeKeys, typename MakeWitness>
  void buffer(Map &rows, const Key &key, llvm::StringRef table, bool missing,
              MakeKeys makeKeys, MakeWitness makeWitness) {
    auto [entry, inserted] = rows.try_emplace(key);
    auto &[receipt, count] = entry->second;
    if (inserted) {
      receipt = lookup(table, makeKeys(), missing);
      receipt["witness"] = makeWitness();
    }
    ++count;
    bind(entry->second);
  }
  void add(llvm::StringRef table, Array keys, bool missing, Object witness) {
    auto entry = lookup(table, std::move(keys), missing);
    auto identity = encode(Object(entry));
    // Identical typed signatures may have different scalar register classes.
    // Keep the local provider and its actual quote in the inventory identity.
    if (table == "semantic_local_pricing")
      if (auto *quote = witness.getObject("local_price"))
        identity += encode(Object(*quote));
    auto [found, inserted] = lookups.try_emplace(std::move(identity));
    if (inserted) {
      entry["witness"] = std::move(witness);
      found->second.first = std::move(entry);
    }
    ++found->second.second;
    bind(found->second);
  }
  template <typename MakeWitness>
  void block(llvm::StringRef reason, int64_t operation, MakeWitness makeWitness) {
    auto [entry, inserted] = proofs.try_emplace({reason.str(), operation});
    auto &[receipt, count] = entry->second;
    if (inserted)
      receipt = Object{{"reason", reason.str()}, {"operation", operation}, {"witness", makeWitness()}};
    ++count;
    if (operation >= 0)
      bind(entry->second, true);
  }
  Object finish(bool complete) {
    std::map<const Entry *, int64_t> ids;
    auto take = [&](auto &rows, Array &output) {
      for (auto &[_, entry] : rows) {
        if (bindingBudget)
          ids.emplace(&entry, output.size());
        entry.first["observations"] = entry.second;
        output.push_back(std::move(entry.first));
      }
    };
    Array entries, failures;
    take(lookups, entries);
    take(ordinaryBuffers, entries);
    take(indirectBuffers, entries);
    take(compactBuffers, entries);
    take(staticBuffers, entries);
    take(proofs, failures);
    Object result{{"schema", "early-layout-price-key-inventory-v1"},
                  {"complete", complete}, {"lookups", std::move(entries)},
                  {"proof_failures", std::move(failures)}};
    if (bindingBudget) {
      Array trace;
      for (auto &binding : bindings) {
        Array services, blocks;
        for (auto *entry : binding.services)
          services.push_back(ids.at(entry));
        for (auto *entry : binding.blocks)
          blocks.push_back(ids.at(entry));
        binding.node["lookups"] = std::move(services);
        binding.node["proofs"] = std::move(blocks);
        trace.push_back(std::move(binding.node));
      }
      result["instances"] = std::move(trace);
      result["instances_truncated"] = bindingsTruncated;
    }
    return result;
  }
};

} // namespace layoutdp::scoring
