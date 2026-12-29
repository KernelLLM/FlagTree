// Model materialized matrix operands and cross-dot supply separately.

#include "MatrixPricing.h"
#include "MemoryPackets.h"
#include "TritonHCUGPUTransforms/LayoutTuningServiceDemand.h"
#include "TritonHCUGPUTransforms/LayoutTuningWaveExposure.h"
#include "TritonHCUGPUTransforms/LayoutTuningReadyWindow.h"
#include "TritonHCUGPUTransforms/LayoutTuningFacts.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalyticTiming.h"
#include "Analysis/HCUGPUAllocation.h"
#include <functional>
#include <numeric>

namespace layoutdp::scoring {

std::optional<llvm::SmallVector<MmacStagingPhase, 4>>
planMmacStagingPhases(const Profile &profile, const Object &dot,
                      const Object &placement, std::string &error) {
  auto fail = [&](llvm::StringRef why)
      -> std::optional<llvm::SmallVector<MmacStagingPhase, 4>> {
    error = why.str();
    return std::nullopt;
  };
  auto waves = *dot.getInteger("warps_per_cta");
  const auto &transport = *dot.getObject("conditional_operand_transport");
  llvm::SmallVector<MmacStagingPhase, 4> phases;
  for (const auto &entry : *placement.getArray("barriers")) {
    const auto &barrier = *entry.getAsObject();
    auto operation = *barrier.getInteger("conversion_operation");
    auto direction = *barrier.getString("before");
    const auto *operand = transport.getObject("lhs");
    if (operand->getInteger("conversion_operation") != operation)
      operand = transport.getObject("rhs");
    if (operand->getInteger("conversion_operation") != operation)
      return fail("barrier has no projected operand");
    const auto *packet = operand->getObject(direction);
    if (!packet || !packet->getBoolean("available").value_or(false))
      return fail("missing LDS geometry at an operand barrier");
    auto phase = priceSharedSide(
        profile, direction == "read", *packet->getInteger("lane_bytes"),
        *packet->getInteger("packets_per_wave"),
        *packet->getInteger("logical_bank_rounds"), error);
    if (!phase)
      return std::nullopt;
    double batchNs = 0.;
    if (!profile.synchronousBatchAnchors.empty()) {
      auto duration = priceSynchronousSharedBatch(profile, *phase, direction == "read", waves);
      if (!duration)
        return fail("synchronous CTA LDS batch outside calibrated geometry");
      batchNs = *duration;
    }
    phases.push_back({operation, direction.str(), *phase, batchNs});
  }
  return phases;
}

// These scenarios schedule one complete, synchronized iteration with its
// operands already in registers on the producer side of the conversions.
// Logical packet order is an explicit scenario for the ready times.
Object scheduleMmacConsumers(const Profile &profile, const Object &dot,
                             llvm::ArrayRef<MmacStagingPhase> phases,
                             size_t iterations, MmacReadScenario scenario,
                             const MmacWaveOperands *waveOperands) {
  auto fail = [](llvm::StringRef reason) {
    return Object{{"available", false}, {"failure", reason.str()}};
  };
  auto warps = *dot.getInteger("warps_per_cta");
  auto price = profile.i8MmacConsumers.find(warps);
  const auto *groups = dot.getObject("operand_register_groups");
  const auto *transport = dot.getObject("conditional_operand_transport");
  if (dot.getString("service") != "i8_i32_16x16x32" ||
      price == profile.i8MmacConsumers.end() || !groups || iterations == 0)
    return fail("requires calibrated I8 groups and wave count");
  auto b = *groups->getInteger("batch_repetitions");
  auto m = *groups->getInteger("m_repetitions"), n = *groups->getInteger("n_repetitions");
  auto k = *groups->getInteger("k_groups");
  if (dot.getInteger("services_per_cta").value_or(0) > 16384 ||
      groups->getInteger("elements_per_group") != 8)
    return fail("I8 packet consumer graph exceeds its geometry budget");

  EarlyServiceGraph graph;
  graph.tasks.emplace_back();
  graph.tasks.front().label = "operands_available";
  bool layoutOrder = scenario == MmacReadScenario::BoundedLayoutOrder;
  const auto *limits =
      (scenario == MmacReadScenario::BoundedIssue || layoutOrder) &&
              profile.narrowLdsCredits
          ? &*profile.narrowLdsCredits
          : nullptr;
  bool sharedIssue = scenario == MmacReadScenario::SharedNarrowIssue || limits;
  bool fineGrained = scenario != MmacReadScenario::WholeBatch;
  for (int64_t wave = 0; wave < warps; ++wave)
    graph.resources.push_back(
        {"wave" + std::to_string(wave) + (sharedIssue ? ":issue" : ":pack_matrix"), 1});
  unsigned bank = graph.resources.size();
  if (sharedIssue)
    graph.resources.push_back({"cta:lds_bank", 1});
  auto add = [&](llvm::StringRef name, llvm::ArrayRef<unsigned> deps,
                 double latency, std::optional<unsigned> resource = std::nullopt) {
    EarlyServiceTask task;
    task.label = name.str();
    task.dependencies.assign(deps.begin(), deps.end());
    llvm::sort(task.dependencies);
    task.dependencies.erase(std::unique(task.dependencies.begin(), task.dependencies.end()),
                            task.dependencies.end());
    task.latency = latency;
    if (resource)
      task.requests.push_back({*resource, latency});
    unsigned id = graph.tasks.size();
    graph.tasks.push_back(std::move(task));
    return id;
  };
  auto barrierNs = profile.hardware.parameters.at("barrier_latency");
  struct LiveValue {
    unsigned producer, wave;
    int64_t words;
  };
  struct IssuedRead {
    unsigned issue, result, wave;
  };
  llvm::SmallVector<LiveValue> produced;
  llvm::SmallVector<IssuedRead> issuedReads;
  std::map<int64_t, llvm::SmallVector<llvm::SmallVector<unsigned>, 8>> readiness;
  unsigned previous = 0, packTasks = 0, matrixTasks = 0;
  int64_t waveExchangeBatches = 0, waveExchangeGroups = 0, wavePackedWords = 0;
  for (const auto &phase : phases) {
    auto gate = add("cta_barrier", {previous}, barrierNs);
    if (sharedIssue && phase.direction == "read" && phase.service.laneBytes == 1) {
      if (!limits && phase.service.bankRounds > 4)
        return fail("narrow LDS launch geometry outside shared-issue probes");
      double issue = profile.narrowLdsSharedIssueNs;
      double bankCost = profile.synchronousBatchSlopes[true].bankWorkNs *
                        phase.service.bankRounds * 2.;
      auto first = phase.service;
      first.groupsPerWave = 1;
      auto firstNs = priceSynchronousSharedBatch(profile, first, true, warps);
      if (!firstNs)
        return fail("narrow LDS service lacks first-position completion");
      // The one-position anchor observes all waves. Remove the modeled
      // issue and their complete bank work before assigning a return tail.
      double tail = std::max(0., *firstNs - issue - warps * bankCost);
      if (limits) {
        issue = limits->readIssueNs;
        tail = limits->returnTailNs.at(phase.service.bankRounds);
      }
      int64_t packets = phase.service.groupsPerWave;
      llvm::SmallVector<int64_t> order;
      if (layoutOrder) {
        const auto *side = transport->getObject("lhs");
        if (side->getInteger("conversion_operation") != phase.operation)
          side = transport->getObject("rhs");
        const auto *geometry = side->getObject("read");
        const auto *layout = geometry ? geometry->getArray("packet_order_from_layout") : nullptr;
        if (!layout || layout->size() != size_t(packets))
          return fail("missing full LDS layout packet order");
        llvm::SmallVector<bool> seen(packets, false);
        for (const auto &entry : *layout) {
          auto packet = entry.getAsInteger();
          if (!packet || *packet < 0 || *packet >= packets || seen[*packet])
            return fail("invalid LDS layout packet permutation");
          seen[*packet] = true;
          order.push_back(*packet);
        }
      } else {
        for (int64_t i = 0; i < packets; ++i)
          order.push_back(i);
      }
      auto &waves = readiness[phase.operation];
      waves.resize(warps);
      for (auto &wave : waves)
        wave.resize(packets);
      llvm::SmallVector<unsigned> lastIssue(warps, gate), drain;
      for (int64_t pos = 0; pos < packets; ++pos) {
        for (unsigned wave = 0; wave < unsigned(warps); ++wave) {
          llvm::SmallVector<unsigned, 2> deps{lastIssue[wave]};
          if (limits && pos >= limits->credits)
            deps.push_back(waves[wave][order[pos - limits->credits]]);
          lastIssue[wave] = add("lds_read_issue", deps, issue, wave);
          unsigned node = add("lds_read_bank", {lastIssue[wave]}, bankCost, bank);
          auto ready = add("lds_read_result", {node}, tail);
          waves[wave][order[pos]] = ready;
          produced.push_back({ready, wave, 1});
          issuedReads.push_back({lastIssue[wave], ready, wave});
          drain.push_back(ready);
        }
      }
      previous = add("lds_phase_drain", drain, 0.);
      continue;
    }
    auto end = add("lds_phase_complete", {gate}, phase.batchNs);
    previous = end;
    if (phase.direction != "read")
      continue;
    auto &waves = readiness[phase.operation];
    waves.resize(warps);
    auto prefix = phase.service;
    int64_t words = llvm::divideCeil(phase.service.laneBytes, 4);
    for (int64_t pos = 0; pos < phase.service.groupsPerWave; ++pos) {
      double delay = phase.batchNs;
      if (fineGrained) {
        prefix.groupsPerWave = pos + 1;
        auto time = priceSynchronousSharedBatch(profile, prefix, true, warps);
        if (!time)
          return fail("LDS packet prefix outside calibrated geometry");
        delay = *time;
      }
      for (unsigned wave = 0; wave < unsigned(warps); ++wave) {
        unsigned node = add("lds_read_packet_ready", {gate}, delay);
        waves[wave].push_back(node);
        produced.push_back({node, wave, words});
      }
    }
  }
  for (unsigned wave = 0; wave < unsigned(warps); ++wave) {
    std::array<llvm::SmallVector<std::array<unsigned, 2>>, 2> operands;
    for (unsigned side = 0; side < 2; ++side) {
      const auto &operand = *transport->getObject(side == 0 ? "lhs" : "rhs");
      const auto *read = operand.getObject("read");
      int64_t count = b * (side == 0 ? m : n) * k;
      if (!read) {
        if (!waveOperands || !(*waveOperands)[side])
          return fail("missing projected wave transport in the consumer timing scenario");
        // Charge the wave conversion after draining the LDS phases. Their
        // shared LGKM admission and instruction interleaving are not priced.
        unsigned ready = previous;
        for (const auto &stage : (*waveOperands)[side]->waveStages) {
          auto interval = stage.price.issue;
          ready = add(stage.mechanism, {ready}, stage.price.completion + (stage.groups - 1) * interval,
                      wave);
          graph.tasks[ready].requests.front().duration = interval * stage.groups;
          ++waveExchangeBatches;
          waveExchangeGroups += stage.groups;
        }
        for (int64_t group = 0; group < count; ++group) {
          std::array<unsigned, 2> words;
          for (auto &word : words) {
            word = add("pack_i8_word", {ready}, price->second.packWordNs, wave);
            produced.push_back({word, wave, 1});
            ++packTasks;
            ++wavePackedWords;
          }
          operands[side].push_back(words);
        }
        continue;
      }
      const auto *map = read->getArray("operand_slot_to_logical_packet");
      const auto *positions = read->getArray("operand_slot_within_logical_packet");
      auto ready = readiness.find(*operand.getInteger("conversion_operation"));
      if (!map || !positions || ready == readiness.end() ||
          map->size() != size_t(count * 8) || positions->size() != map->size())
        return fail("operand packet and register group shapes disagree");
      const auto &packetsInWave = ready->second[wave];
      auto width = *read->getInteger("lane_bytes");
      for (int64_t group = 0; group < count; ++group) {
        std::array<unsigned, 2> words;
        for (unsigned word = 0; word < words.size(); ++word) {
          unsigned start = group * 8 + word * 4;
          llvm::SmallVector<unsigned, 4> packets;
          bool direct = width >= 4 && *(*positions)[start].getAsInteger() % 4 == 0;
          for (unsigned byte = 0; byte < 4; ++byte) {
            auto packet = *(*map)[start + byte].getAsInteger();
            if (packet < 0 || size_t(packet) >= packetsInWave.size())
              return fail("operand slot does not name an available packet");
            direct &= (*map)[start] == (*map)[start + byte] &&
                      *(*positions)[start].getAsInteger() + byte ==
                          *(*positions)[start + byte].getAsInteger();
            packets.push_back(packetsInWave[packet]);
          }
          if (direct) {
            words[word] = packets.front();
          } else if (width == 1) {
            words[word] = add("pack_i8_word", packets, price->second.packWordNs, wave);
            produced.push_back({words[word], wave, 1});
            ++packTasks;
          } else {
            return fail("missing price for non-contiguous wider operand packing");
          }
        }
        operands[side].push_back(words);
      }
    }
    for (int64_t batch = 0; batch < b; ++batch)
      for (int64_t row = 0; row < m; ++row)
        for (int64_t col = 0; col < n; ++col) {
          auto chain = 0u;
          for (int64_t step = 0; step < k; ++step) {
            auto a = operands[0][(batch * m + row) * k + step];
            auto bOperand = operands[1][(batch * n + col) * k + step];
            chain = add("mmac", {chain, a[0], a[1], bOperand[0], bOperand[1]},
                        price->second.matrixNs, wave);
            ++matrixTasks;
          }
        }
  }
  auto timeline = scheduleEarlyServices(serializeEarlyServiceGraph(graph), true, true);
  if (!timeline.getBoolean("available").value_or(false))
    return fail(timeline.getString("failure").value_or("consumer schedule failed"));
  std::vector<double> start(graph.tasks.size()), finish(graph.tasks.size());
  for (const auto &entry : *timeline.getArray("tasks")) {
    const auto &row = *entry.getAsObject();
    unsigned id = *row.getInteger("id");
    start[id] = *row.getNumber("start_ns");
    finish[id] = *row.getNumber("finish_ns");
  }
  auto lastUse = finish;
  for (unsigned id = 0; id < graph.tasks.size(); ++id) {
    const auto &task = graph.tasks[id];
    if (task.label != "pack_i8_word" && task.label != "mmac")
      continue;
    for (auto dependency : task.dependencies)
      lastUse[dependency] = std::max(lastUse[dependency], start[id]);
  }
  // Count only values produced in this scenario. A completed packet is
  // counted through the issue of its last consumer. At equal timestamps
  // retain newly ready values before releasing the consumers' inputs.
  int64_t accumulatorWords = *dot.getInteger("accumulator_elements_per_lane");
  auto peakWords = [&](llvm::ArrayRef<double> acquire) {
    std::vector<std::map<double, std::pair<int64_t, int64_t>>> events(warps);
    for (auto value : produced) {
      events[value.wave][acquire[value.producer]].first += value.words;
      events[value.wave][lastUse[value.producer]].second += value.words;
    }
    int64_t peak = accumulatorWords;
    for (const auto &wave : events) {
      int64_t live = accumulatorWords;
      for (const auto &[time, counts] : wave) {
        peak = std::max(peak, live + counts.first);
        live += counts.first - counts.second;
      }
    }
    return peak;
  };
  double iterationNs = *timeline.getNumber("makespan_ns");
  llvm::StringRef description = fineGrained ? "logical_packet_prefix_ready" : "whole_read_batch_ready";
  if (sharedIssue)
    description = "separate_narrow_lds_issue_and_bank_service";
  if (limits)
    description = layoutOrder ? "bounded_layout_packet_order" : "bounded_logical_packet_order";
  Object report{{"available", true},
                {"scenario", description},
                {"iteration_ns", iterationNs},
                {"fragment_ns", iterationNs * iterations},
                {"pack_words_per_cta_iteration", packTasks},
                {"mmac_services_per_cta_iteration", matrixTasks},
                {"peak_ready_operand_and_accumulator_words_per_lane", peakWords(finish)},
                {"graph_tasks_per_iteration", int64_t(graph.tasks.size() - 1)}};
  if (sharedIssue) {
    std::vector<std::map<double, int64_t>> changes(warps);
    for (const auto &read : issuedReads) {
      ++changes[read.wave][start[read.issue]];
      --changes[read.wave][finish[read.result]];
    }
    int64_t queuedPeak = 0;
    for (const auto &wave : changes) {
      int64_t pending = 0;
      for (const auto &[time, delta] : wave) {
        pending += delta;
        queuedPeak = std::max(queuedPeak, pending);
      }
    }
    report["peak_modeled_unreturned_narrow_reads_per_wave"] = queuedPeak;
  }
  if (limits) {
    report["modeled_credits_per_wave"] = limits->credits;
    auto acquire = finish;
    for (const auto &read : issuedReads)
      acquire[read.result] = start[read.issue];
    report["peak_assigned_operand_and_accumulator_words_per_lane"] = peakWords(acquire);
  }
  if (wavePackedWords)
    report["non_lds_operand"] = Object{
        {"wave_exchange_service_batches", waveExchangeBatches},
        {"wave_exchange_groups", waveExchangeGroups}, {"packed_words", wavePackedWords},
        {"policy", "wave conversion after LDS drain, followed by explicit MMAC word packing"}};
  return report;
}

} // namespace layoutdp::scoring

namespace layoutdp {
using namespace scoring;

Object describeOptimizedLayoutExchange(mlir::RankedTensorType source,
                                       mlir::RankedTensorType destination) {
  namespace ttg = mlir::triton::gpu;
  auto fail = [](llvm::StringRef reason) {
    return Object{{"available", false}, {"failure", reason.str()}};
  };
  if (!source || !destination || !source.hasStaticShape() ||
      source.getShape() != destination.getShape() ||
      source.getElementType() != destination.getElementType() ||
      !source.getElementType().isIntOrFloat())
    return fail("requires two static layouts of the same scalar tensor");
  unsigned bits = source.getElementType().getIntOrFloatBitWidth();
  if (!llvm::is_contained({8u, 16u, 32u, 64u}, bits) ||
      !mlir::isa_and_nonnull<ttg::DistributedEncodingTrait>(source.getEncoding()) ||
      !mlir::isa_and_nonnull<ttg::DistributedEncodingTrait>(destination.getEncoding()))
    return fail("requires byte-sized distributed tensor layouts");
  auto block = mlir::StringAttr::get(source.getContext(), "block");
  if (ttg::toLinearLayout(source).getInDimSize(block) != 1 ||
      ttg::toLinearLayout(destination).getInDimSize(block) != 1)
    return fail("only single-CTA scratch conversions are projected");
  if (mlir::cvtReordersRegisters(source, destination))
    return Object{{"available", true}, {"route", "register"}};
  if (mlir::cvtNeedsWarpShuffle(source, destination))
    return fail("early retained warp-only shuffle is not priced here");
  auto geometry = optimizedLdsExchange(source, destination, bits);
  if (!geometry)
    return fail("layout exchange repetition is not register-owned");
  auto side = [](const LdsTransferGeometry &transfer) {
    return Object{{"lane_bytes", transfer.laneBytes},
                  {"packets_per_wave", transfer.packetsPerWave},
                  {"logical_bank_rounds", transfer.bankRounds}};
  };
  return Object{{"available", true},
                {"route", "generic_swizzled_lds"},
                {"cross_wave_visibility_required", !geometry->waveSync},
                {"scratch_bytes", geometry->scratchBytes},
                {"repetitions", geometry->repetitions},
                {"write", side(geometry->write)}, {"read", side(geometry->read)}};
}

Object scoreMmacOperandStaging(const Object &matrix, const Object &execution,
                               llvm::StringRef serviceProfile,
                               bool allowAssumptions) {
  auto fail = [](llvm::StringRef message) {
    return Object{{"available", false}, {"failure", message.str()}};
  };
  const auto *placement = execution.getObject("unpipelined_operand_membar");
  if (!placement || !placement->getBoolean("available").value_or(false))
    return fail(
        "requires an available unpipelined operand synchronization plan");
  Profile profile;
  std::string error;
  if (!readProfile(serviceProfile, allowAssumptions, profile, error))
    return fail(error);
  if (profile.hardware.target != "gfx936" || profile.hardware.waveSize != 64 ||
      profile.exchangeSource.empty())
    return fail("requires a calibrated gfx936 Wave64 LDS exchange profile");
  const auto &dot = *matrix.getArray("dots")->front().getAsObject();
  auto warps = *dot.getInteger("warps_per_cta");
  auto iterations = execution.getArray("dot_instances")->size();
  bool priceBatch = !profile.synchronousBatchAnchors.empty();
  auto staged = planMmacStagingPhases(profile, dot, *placement, error);
  if (!staged)
    return fail(error);
  const auto &phases = *staged;
  Array batchPhases;
  if (priceBatch)
    for (const auto &phase : phases)
      batchPhases.push_back(Object{
          {"operation", phase.operation}, {"direction", phase.direction},
          {"waves", warps}, {"lane_bytes", phase.service.laneBytes},
          {"bank_rounds", phase.service.bankRounds},
          {"packets_per_wave", phase.service.groupsPerWave},
          {"net_service_ns", phase.batchNs}});

  EarlyServiceGraph graph;
  if (!priceBatch) {
    graph.resources.push_back({"cu0:shared", 1});
    for (int64_t wave = 0; wave < warps; ++wave)
      graph.resources.push_back(
          {"cu0:wave" + std::to_string(wave) + ":lgkm_issue", 1});
  }
  if (iterations * phases.size() * (warps + 1) >= 1000000)
    return fail("matrix operand fragment exceeds the task budget");
  graph.tasks.emplace_back();
  llvm::SmallVector<unsigned, 16> previous{0};
  auto &h = profile.hardware;
  for (size_t iteration = 0; iteration < iterations; ++iteration) {
    for (const auto &phase : phases) {
      auto prefix = "iteration" + std::to_string(iteration) + ":convert" +
                    std::to_string(phase.operation) + ":" + phase.direction;
      unsigned release = graph.tasks.size();
      EarlyServiceTask barrier;
      barrier.label = prefix + ":barrier";
      barrier.dependencies.assign(previous.begin(), previous.end());
      barrier.latency = h.parameters.at("barrier_latency");
      graph.tasks.push_back(std::move(barrier));
      previous.clear();
      if (priceBatch) {
        EarlyServiceTask batch;
        batch.label = prefix + ":cta_batch";
        batch.dependencies.push_back(release);
        batch.latency = phase.batchNs;
        previous.push_back(graph.tasks.size());
        graph.tasks.push_back(std::move(batch));
        continue;
      }
      const auto &cost = phase.service;
      double issue = cost.groupsPerWave * cost.price.issue;
      double bytes = double(cost.laneBytes) * h.waveSize * cost.groupsPerWave *
                     cost.bankRounds;
      for (unsigned wave = 0; wave < unsigned(warps); ++wave) {
        EarlyServiceTask task;
        task.label = prefix + ":wave" + std::to_string(wave);
        task.dependencies.push_back(release);
        task.latency =
            cost.price.completion + (cost.groupsPerWave - 1) * cost.price.issue;
        task.requests = {{wave + 1, issue},
                         {0, bytes / h.parameters.at("shared_bandwidth")}};
        previous.push_back(graph.tasks.size());
        graph.tasks.push_back(std::move(task));
      }
    }
  }
  auto schedule = scheduleEarlyServices(graph, profile.readyResourceOrder);
  if (!schedule.getBoolean("available").value_or(false))
    return fail(
        schedule.getString("failure").value_or("operand schedule failed"));
  auto barriers = *placement->getInteger("operand_barriers_per_cta");
  Object report{
      {"available", true},
      {"scope", "single-CTA LDS operand staging with input values ready"},
      {"staging_service_time_ns", *schedule.getNumber("makespan_ns")},
      {"cta_barriers", barriers},
      {"bare_barrier_ns", barriers * h.parameters.at("barrier_latency")},
      {"critical_path_ns", *schedule.getNumber("critical_path_lower_bound_ns")},
      {"resource_demands", std::move(*schedule.get("resource_demands"))},
      {"service_tasks", int64_t(graph.tasks.size() - 1)},
      {"profile_sha256", profile.sha}};
  if (priceBatch) {
    report["price_model"] = "synchronous_cta_batch";
    report["synchronous_batch_phases"] = std::move(batchPhases);
  }
  if (!profile.i8MmacConsumers.empty()) {
    Object scenarios{
        {"scope", "one CTA including LDS, packing and MMAC with conversion producer inputs ready"},
        {"whole_batch", scheduleMmacConsumers(profile, dot, phases, iterations,
                                             MmacReadScenario::WholeBatch)},
        {"packet_ready", scheduleMmacConsumers(profile, dot, phases, iterations,
                                              MmacReadScenario::PacketPrefix)}};
    if (profile.narrowLdsSharedIssueNs > 0.)
      scenarios["shared_issue"] = scheduleMmacConsumers(
          profile, dot, phases, iterations, MmacReadScenario::SharedNarrowIssue);
    if (profile.narrowLdsCredits) {
      scenarios["bounded_issue"] = scheduleMmacConsumers(
          profile, dot, phases, iterations, MmacReadScenario::BoundedIssue);
      scenarios["bounded_layout_order"] = scheduleMmacConsumers(
          profile, dot, phases, iterations, MmacReadScenario::BoundedLayoutOrder);
    }
    report["consumer_timing_scenarios"] = std::move(scenarios);
  }
  return report;
}

Object scoreCrossDotOperandSupply(const Object &matrix,
                                  llvm::StringRef serviceProfile,
                                  bool allowAssumptions) {
  auto fail = [](llvm::StringRef reason) {
    return Object{{"available", false}, {"failure", reason.str()}};
  };
  const auto *pressure = matrix.getObject("projected_register_pressure");
  if (!matrix.getBoolean("complete").value_or(false) || !pressure ||
      !pressure->getBoolean("complete").value_or(false))
    return fail("requires a complete same-block matrix pressure projection");
  Profile profile;
  std::string error;
  if (!readProfile(serviceProfile, allowAssumptions, profile, error))
    return fail(error);
  if (profile.hardware.target != "gfx936" || profile.hardware.waveSize != 64 ||
      profile.synchronousBatchAnchors.empty())
    return fail("requires calibrated gfx936 Wave64 synchronous LDS batches");

  const auto &dots = *matrix.getArray("dots");
  llvm::DenseMap<int64_t, int64_t> wavesByDot;
  for (const auto &entry : dots) {
    const auto &dot = *entry.getAsObject();
    wavesByDot[*dot.getInteger("operation")] = *dot.getInteger("warps_per_cta");
  }
  constexpr std::array encodings{"swizzled", "unswizzled", "generic_at_consumer"};
  const double barrier = profile.hardware.parameters.at("barrier_latency");
  auto priceCopy = [&](const Object &geometry, int64_t waves) -> Object {
    if (geometry.getBoolean("available").value_or(false) &&
        geometry.getString("route") == "register")
      return Object{{"available", true}, {"ready_after_ns", 0.}};
    auto visibility = geometry.getBoolean("cross_wave_visibility_required");
    if (!geometry.getBoolean("available").value_or(false) || !visibility)
      return fail("missing LDS geometry or cross-wave visibility proof");
    Object price{{"available", true}};
    int64_t reps = geometry.getInteger("repetitions").value_or(1);
    double barrierTotal = *visibility ? (2 * reps - 1) * barrier : 0.;
    double total = barrierTotal;
    price["cta_barrier_ns"] = barrierTotal;
    price["repetitions"] = reps;
    for (auto direction : {"write", "read"}) {
      const auto &packet = *geometry.getObject(direction);
      auto width = *packet.getInteger("lane_bytes");
      auto count = *packet.getInteger("packets_per_wave");
      auto rounds = *packet.getInteger("logical_bank_rounds");
      SharedSide side{width, count, rounds, {}};
      auto ns = priceSynchronousSharedBatch(profile, side,
                                            llvm::StringRef(direction) == "read", waves);
      if (!ns)
        return fail(std::string("missing synchronous LDS ") + direction +
                    " batch, width=" + std::to_string(width) +
                    ", rounds=" + std::to_string(rounds) +
                    ", waves=" + std::to_string(waves) +
                    ", packets=" + std::to_string(count));
      price[direction] = reps * *ns;
      total += reps * *ns;
    }
    price["ready_after_ns"] = total;
    return price;
  };

  const auto &fragments = *pressure->getArray("retained_operand_fragments");
  const auto &phases = *pressure->getArray("phases");
  using AlternativeCosts = std::array<std::optional<double>, encodings.size()>;
  std::vector<AlternativeCosts> fragmentCosts;
  Array pricedFragments;
  for (const auto &entry : fragments) {
    const auto &fragment = *entry.getAsObject();
    AlternativeCosts costs;
    costs.fill(0.);
    auto originUse = *fragment.getInteger("first_matrix_use_of_origin");
    auto retained = priceCopy(*fragment.getObject("retained_conversion"),
                              wavesByDot.lookup(originUse));
    Array consumers;
    for (const auto &consumer : *fragment.getArray("just_in_time_lds_supply")) {
      const auto &use = *consumer.getAsObject();
      auto dot = *use.getInteger("operation");
      Object priced{{"operation", dot}, {"operand", *use.getString("operand")}};
      for (unsigned option = 0; option < std::size(encodings); ++option) {
        auto label = encodings[option];
        auto route = llvm::StringRef(label) == "generic_at_consumer"
                         ? retained
                         : priceCopy(*use.getObject(label), wavesByDot.lookup(dot));
        if (auto ns = route.getNumber("ready_after_ns"); ns && costs[option])
          *costs[option] += *ns;
        else
          costs[option].reset();
        priced[label] = std::move(route);
      }
      consumers.push_back(std::move(priced));
    }
    fragmentCosts.push_back(costs);
    pricedFragments.push_back(Object{
        {"origin_value", *fragment.getInteger("origin_value")},
        {"retained", std::move(retained)}, {"consumers", std::move(consumers)}});
  }

  auto scenario = [&](llvm::ArrayRef<unsigned> delayed, unsigned option) {
    llvm::DenseMap<int64_t, int64_t> releasedWords;
    std::optional<double> total = 0.;
    for (auto index : delayed) {
      const auto &fragment = *fragments[index].getAsObject();
      auto words = *fragment.getInteger("packed_fragment_words");
      for (const auto &point : *fragment.getArray("retained_from_origin_available"))
        releasedWords[*point.getAsInteger()] += words;
      if (auto ns = fragmentCosts[index][option]; ns && total)
        *total += *ns;
      else
        total.reset();
    }
    Array projected;
    int64_t peak = 0;
    for (const auto &entry : phases) {
      const auto &phase = *entry.getAsObject();
      auto dot = *phase.getInteger("operation");
      auto words = *phase.getInteger("total_packed_retaining_operands_from_origin_available")
                   - releasedWords.lookup(dot);
      peak = std::max(peak, words);
      projected.push_back(Object{{"operation", dot}, {"packed_words", words}});
    }
    Object record{{"delayed_fragments", Array(delayed)},
                  {"storage", delayed.empty() ? "retained" : encodings[option]},
                  {"projected_peak_packed_words", peak},
                  {"phase_pressure", std::move(projected)},
                  {"late_lds_timing_available", total.has_value()}};
    if (total)
      record["serial_late_lds_service_ns"] = *total;

    struct Placement {
      int64_t operation;
      // Late copies feed this dot; early copies follow their source op.
      unsigned order;
      std::string label;
      const Object *copy;
    };
    llvm::SmallVector<Placement, 16> timeline;
    for (const auto &entry : phases) {
      auto dot = *entry.getAsObject()->getInteger("operation");
      timeline.push_back({dot, 1, "dot:" + std::to_string(dot), nullptr});
    }
    for (unsigned index = 0; index < fragments.size(); ++index) {
      auto prefix = "fragment:" + std::to_string(index);
      const auto &priced = *pricedFragments[index].getAsObject();
      if (llvm::is_contained(delayed, index)) {
        for (const auto &row : *priced.getArray("consumers")) {
          const auto &use = *row.getAsObject();
          auto operation = *use.getInteger("operation");
          timeline.push_back({operation, 0, prefix + ":late",
                              use.getObject(encodings[option])});
        }
      } else {
        const auto &fragment = *fragments[index].getAsObject();
        timeline.push_back({fragment.getInteger("origin_definition").value_or(-1),
                            2, prefix + ":retained", priced.getObject("retained")});
      }
    }
    llvm::stable_sort(timeline, [](const Placement &a, const Placement &b) {
      return std::tie(a.operation, a.order) < std::tie(b.operation, b.order);
    });
    EarlyServiceGraph graph;
    auto add = [&](std::string name, double ns) {
      EarlyServiceTask task;
      task.label = std::move(name);
      task.latency = ns;
      if (!graph.tasks.empty())
        task.dependencies.push_back(graph.tasks.size() - 1);
      graph.tasks.push_back(std::move(task));
    };
    for (const auto &event : timeline) {
      if (!event.copy) {
        // Reserved consumer boundary; other kernel work is outside this timing.
        add(event.label, 0.);
        continue;
      }
      auto time = event.copy->getNumber("ready_after_ns");
      if (!time) {
        record["serial_supply_graph"] =
            fail(event.label + ": " +
                 event.copy->getString("failure").value_or("unpriced path").str());
        return record;
      }
      int64_t reps = event.copy->getInteger("repetitions").value_or(0);
      if (!reps)
        continue;
      double write = *event.copy->getNumber("write") / reps;
      double read = *event.copy->getNumber("read") / reps;
      double sync = *event.copy->getNumber("cta_barrier_ns") / (2 * reps - 1);
      for (int64_t rep = 0; rep < reps; ++rep) {
        if (rep && sync > 0.)
          add(event.label + ":reuse_barrier", sync);
        add(event.label + ":write", write);
        if (sync > 0.)
          add(event.label + ":visibility_barrier", sync);
        add(event.label + ":read", read);
      }
    }
    auto scheduled = scheduleEarlyServices(graph);
    if (auto ns = scheduled.getNumber("makespan_ns"))
      record["serial_supply_graph"] = Object{
          {"available", true}, {"service_time_ns", *ns},
          {"graph", serializeEarlyServiceGraph(graph)}};
    else
      record["serial_supply_graph"] =
          fail(scheduled.getString("failure").value_or("supply graph unavailable"));
    return record;
  };
  Array scenarios;
  scenarios.push_back(scenario({}, 0));
  for (unsigned option = 0; option < std::size(encodings); ++option) {
    llvm::SmallVector<unsigned, 8> all;
    for (unsigned index = 0; index < fragments.size(); ++index) {
      scenarios.push_back(scenario({index}, option));
      all.push_back(index);
    }
    if (all.size() > 1)
      scenarios.push_back(scenario(all, option));
  }
  return Object{{"available", true},
                {"scope", "same-block operand scenarios; one CTA, serial copies, zero-time non-copy work"},
                {"price_model", "synchronous_cta_batch"},
                {"profile_sha256", profile.sha},
                {"target_candidate_timings_used", false},
                {"spill_penalty_modeled", false},
                {"produces_kernel_ranking", false},
                {"fragment_copy_prices", std::move(pricedFragments)},
                {"scenarios", std::move(scenarios)}};
}

} // namespace layoutdp
