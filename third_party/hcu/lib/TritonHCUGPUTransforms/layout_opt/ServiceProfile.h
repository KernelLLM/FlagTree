// Validated prices and hardware scope. Configuration parsing is out of line.
#pragma once

#include "ScoreRecords.h"
#include "../LayoutTuningLaunchArgument.h"
#include "../LayoutTuningBufferLinear.h"
#include "../LayoutTuningBufferRowCalibration.h"
#include "TritonHCUGPUTransforms/LayoutTuningMmacWindow.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalytic.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalyticExecution.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalyticProfile.h"
#include "TritonHCUGPUTransforms/LayoutTuningAnalyticTiming.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <set>
#include <tuple>
#include <vector>

namespace layoutdp::scoring {

struct Price { double latency, rate; std::string pipeline; };
struct MemoryPrice {
  double issueInterval;
  double completionAnchor;
  std::vector<double> issuePrefix;

  double lastIssue(int64_t count) const {
    auto measuredCount = std::min<int64_t>(count, issuePrefix.size());
    return issuePrefix[measuredCount - 1] +
           (count - measuredCount) * issueInterval;
  }
};
using MemoryPrices = std::map<std::pair<bool, int64_t>, MemoryPrice>;
struct ExchangePrice { double issue, completion; };
using BufferPrices = std::map<std::tuple<bool, int64_t, int64_t>, ExchangePrice>;

inline std::optional<ExchangePrice> composeIsolatedBufferBatches(
    const BufferPrices &prices, bool store, int64_t width, int64_t batches) {
  if (batches <= 0)
    return std::nullopt;
  ExchangePrice result{0., 0.};
  // The existing isolated Wave64 probe measures powers of two through 32.
  // Cover the actual packet count with these measured pieces. Model their
  // issue windows in sequence and allow their return tails to overlap.
  for (int64_t chunk = 32; chunk; chunk /= 2) {
    if (chunk > batches)
      continue;
    auto found = prices.find({store, width, chunk});
    if (found == prices.end())
      continue;
    const auto &price = found->second;
    auto copies = batches / chunk;
    result.completion = std::max(result.completion,
        result.issue + (copies - 1) * price.issue + price.completion);
    result.issue += copies * price.issue;
    batches %= chunk;
  }
  if (batches)
    return std::nullopt;
  return result;
}

// Store, lane bytes, packets per wave, waves per CTA, active CTAs per CU,
// Lane predicate, placement, stripe width, wave role, byte bases and origin
// within a 16-byte segment for a separable address basis, then a proved static
// column prefix (zero for a full tile or an unconditioned operation).
using BufferConcurrencyKey =
    std::tuple<bool, int64_t, int64_t, int64_t, int64_t, std::string, std::string,
               int64_t, std::string, std::vector<int64_t>, int64_t, int64_t>;
// The canonical-store proof excludes replicated lanes/registers and leaves a
// full Wave64 packet on each owner. A zero wave basis in every wave dimension
// proves that exactly one owner survives. Its one-wave reference retains the
// complete physical address, packet order, origin and resident CTA geometry.
inline std::optional<BufferConcurrencyKey> canonicalStoreOwnerReference(
    const BufferConcurrencyKey &owner) {
  const auto &[store, width, packets, waves, ctas, lanes, order, stripe, role,
              basis, origin, prefixColumns] = owner;
  if (!store || lanes != "canonical-store" || role != "owner" ||
      order != "address-basis" || waves <= 1 || prefixColumns)
    return std::nullopt;
  // Address-basis keys were shape-checked while reading the profile.
  constexpr unsigned laneBits = 6;
  const auto waveBits = llvm::Log2_64(waves);
  const auto waveBasis = llvm::ArrayRef<int64_t>(basis).slice(laneBits, waveBits);
  if (!llvm::all_of(waveBasis, [](int64_t delta) { return delta == 0; }))
    return std::nullopt;
  auto reference = owner;
  std::get<3>(reference) = 1;
  std::get<5>(reference) = "full";
  std::get<8>(reference) = "all";
  auto &referenceBasis = std::get<9>(reference);
  referenceBasis.erase(referenceBasis.begin() + laneBits,
                       referenceBasis.begin() + laneBits + waveBits);
  return reference;
}

struct ResidentBufferInterpolation {
  ExchangePrice price, lower, upper;
  int64_t lowerCTAs, upperCTAs, waveBatches = 0;
};

inline std::optional<ResidentBufferInterpolation> interpolateBufferResidency(
    const std::map<BufferConcurrencyKey, ExchangePrice> &prices,
    BufferConcurrencyKey key, int64_t maxResident) {
  const auto target = std::get<4>(key);
  if (target <= 1 || target >= maxResident || std::get<5>(key) != "full" ||
      std::get<6>(key) != "address-basis" || std::get<7>(key) != 1 ||
      std::get<8>(key) != "all" || std::get<9>(key).empty() || std::get<11>(key) != 0)
    return std::nullopt;
  // Vary only the number of resident CTAs. The lane, wave, and packet
  // bases and the origin within a segment stay part of the key.
  auto find = [&](int64_t residents) {
    std::get<4>(key) = residents;
    return prices.find(key);
  };
  auto lower = prices.end(), upper = prices.end();
  for (auto residents = target - 1; residents >= 1 && lower == prices.end(); --residents)
    lower = find(residents);
  for (auto residents = target + 1; residents <= maxResident && upper == prices.end(); ++residents)
    upper = find(residents);
  if (lower == prices.end() || upper == prices.end())
    return std::nullopt;
  auto lowerCTAs = std::get<4>(lower->first), upperCTAs = std::get<4>(upper->first);
  double fraction = double(target - lowerCTAs) / (upperCTAs - lowerCTAs);
  auto low = lower->second, high = upper->second;
  return ResidentBufferInterpolation{
      {low.issue + fraction * (high.issue - low.issue),
       low.completion + fraction * (high.completion - low.completion)},
      low, high, lowerCTAs, upperCTAs};
}
using CompactBufferKey = std::tuple<bool, int64_t, int64_t, std::vector<uint64_t>,
                                    std::vector<int64_t>, int64_t>;

inline unsigned canonicalStoreWaveMask(llvm::ArrayRef<int64_t> basis, int64_t waves) {
  unsigned mask = 0;
  for (unsigned bit = 0, bits = llvm::Log2_64(waves); bit < bits; ++bit)
    if (basis[6 + bit] == 0)
      mask |= 1u << bit;
  return mask;
}

inline llvm::StringRef bufferWaveRole(llvm::StringRef pattern, int64_t wave, int64_t waves,
                              unsigned canonicalWaveMask = 0) {
  if (pattern == "canonical-store" && canonicalWaveMask)
    return wave & canonicalWaveMask ? "masked" : "owner";
  if (pattern == "alternate-waves" || pattern == "alternate-half-waves")
    return wave % 2 ? "odd" : "even";
  if (pattern == "last-packet-tail")
    return wave == waves - 1 ? "tail" : "head";
  return "all";
}
using SharedExchangeKey = std::tuple<bool, int64_t, int64_t>; // read, lane bytes, bank rounds
using SharedBatchKey = std::tuple<bool, int64_t, int64_t, int64_t>;
struct SharedBatchAnchor {
  double onePacketNs, fourPacketsNs;
  int64_t maxPackets;
};
struct SharedBatchSlope {
  double bankWorkNs, issueFloorNs;
};
struct MmacConsumerPrice {
  double packWordNs, matrixNs;
};
struct LdsCreditProfile {
  int64_t credits;
  double readIssueNs;
  std::map<int64_t, double> returnTailNs;
};
struct BufferReadWindowPrices {
  std::string source;
  bool drain;
  bool requireScalarContract;
  // Grid CTAs, waves, packets per wave, adjacent words per segment, unique waves.
  std::map<std::array<int64_t, 5>, ExchangePrice> endpoints;
};
struct LoopBufferAddressCapacity {
  std::string source;
  int64_t encodedVaddrValues;
};
struct GroupedPredicateReadPrices {
  BufferPredicateActivity activity;
  std::string source;
  // Lane bytes, waves per CTA, active CTAs per CU.
  std::map<std::array<int64_t, 3>, std::vector<ExchangePrice>> endpoints;
};
struct ScalarBF16MaskPrice {
  double dispatch;
  ExchangePrice load;
};
struct ScalarBF16MaskPrices {
  std::string source;
  bool assumeActive;
  // Waves per CTA and the resident CTA window per CU.
  std::map<std::pair<int64_t, int64_t>, ScalarBF16MaskPrice> endpoints;
};
struct PrivateBufferRevisitPrices {
  // Grid CTAs, waves per CTA, bytes per lane, and private bytes per phase.
  using Key = std::tuple<int64_t, int64_t, int64_t, int64_t>;
  std::map<Key, double> savedDeviceFraction;
  std::string source;
};
struct CTATurnoverPrice {
  double nsPerGridCTA;
  int64_t minimumGridCTAs, maximumGridCTAs;
  std::string source;
};
// Direction, lane width, waves, packets, resident CTAs, physical byte offsets.
using StaticBufferKey = std::tuple<bool, int64_t, int64_t, int64_t, int64_t,
                                   std::vector<int64_t>>;
// Grid zero retains the experimental C1 envelope of the initial
// supplement. Positive grids identify directly calibrated W16 launches.
using BufferPhaseSupplementKey = std::pair<BufferConcurrencyKey, int64_t>;

struct Profile {
  EarlyHardwareProfile hardware;
  std::string sha;
  std::map<std::string,Price> prices;
  std::map<std::string, std::pair<std::string, std::string>> semanticPriceProvenance;
  bool unifiedPolicy = false;
  bool unifiedPolicyV2 = false;
  std::optional<launch_argument::Calibration> launchArguments;
  bool semanticLocalPricing = false;
  bool regionPricing = false;
  bool controlFlowScenarios = false;
  bool reductionLocalPricing = false;
  bool containsAssumptions = false;
  int64_t partitionsPerCU = 1;
  std::set<std::string> partitionedPipelines;
  std::optional<CTATurnoverPrice> ctaTurnover;
  MemoryPrices memoryPrices;
  BufferPrices bufferMemoryPrices;
  std::map<BufferConcurrencyKey, ExchangePrice> bufferConcurrencyPrices;
  // Independent phase-specific measured geometry. Never an anchor of the
  // existing linear, workload, canonical-store or residency models.
  std::map<BufferPhaseSupplementKey, ExchangePrice> bufferPhaseSupplementPrices;
  std::map<buffer_row_calibration::Family, buffer_row_calibration::Curve> bufferPhaseRowCurves;
  std::string bufferPhaseSupplementScenario, bufferPhaseSupplementSource;
  std::string bufferPhaseSupplementCalibrationSHA;
  std::map<BufferConcurrencyKey, ExchangePrice> canonicalStoreOwnerPrices;
  std::string bufferWindowPolicy = "round-robin";
  std::map<CompactBufferKey, std::vector<ExchangePrice>> compactBufferPrices;
  std::map<StaticBufferKey, std::vector<ExchangePrice>> staticBufferPrices;
  std::shared_ptr<const buffer_linear::Model> linearBuffer;
  bool workloadLinearBuffer = false;
  // Shared calibration-data-driven stress factors, diagnostic only.
  // These are never applied to measured, strict or independent phase prices.
  std::map<std::string, std::pair<double, double>> bufferWorkloadSensitivity;
  std::string bufferWorkloadSensitivityScenario, bufferWorkloadSensitivitySource;
  std::string bufferWorkloadSensitivitySHA;
  bool hasBufferAddressBasis = false;
  bool hasCanonicalStorePrices = false;
  bool serviceDemand = false;
  bool waveExposure = false;
  bool readyWindow = false;
  std::optional<EarlyMmacWindowProfile> structuralMmacWindows;
  bool fallbackToIsolatedBufferWave = false;
  bool interpolateResidentBufferCTAs = false;
  bool foldRegisterAliases = false;
  std::optional<BufferRowActivity> bufferRowActivity;
  std::optional<GroupedPredicateReadPrices> groupedPredicateReads;
  std::optional<BufferReadWindowPrices> bufferReadWindows;
  std::string bufferConcurrencySource;
  std::map<std::pair<bool, int64_t>, double> sharedGlobalMemory;
  std::string sharedGlobalMemorySource;
  // Lane bytes and packets per stripe. A stripe of one is a dense packet.
  std::map<std::pair<int64_t, int64_t>, double> sharedBufferRead;
  std::string sharedBufferReadSource;
  std::optional<LoopBufferAddressCapacity> loopBufferAddressCapacity;
  bool sharedReadWrite = false;
  std::map<std::string, double> scalarMemory;
  std::string scalarMemorySource;
  std::optional<ScalarBF16MaskPrices> scalarBF16Mask;
  std::string symbolicLoadSource;
  bool symbolicSameTranslation = false;
  UniformLoadGuard uniformLoadGuard = UniformLoadGuard::Unknown;
  std::optional<bool> scalarLoadNonnegative;
  struct ScalarBranchMixture {
    int64_t nonnegativeCTAs;
    bool spread;
  };
  std::optional<ScalarBranchMixture> scalarBranchMixture;
  bool validUniformBufferTranslation = false;
  bool idealIndirectBufferData = false;
  bool omitIndirectBufferDeviceService = false;
  enum class InvariantGridDeviceAccounting { Regular, Omit, Once };
  InvariantGridDeviceAccounting invariantGridDeviceAccounting = InvariantGridDeviceAccounting::Regular;
  std::optional<PrivateBufferRevisitPrices> privateBufferRevisit;
  std::map<BufferConcurrencyKey, ExchangePrice> indirectBufferPrices;
  std::string indirectBufferSource;
  double replicaReadBandwidth = 0.;
  bool retainWaveReadSegments = false;
  unsigned requestsPerWave = 0;
  std::string queueSource;
  std::string registerDependencySource;
  bool bufferBatchProgress = false;
  std::string waveIssueOrderSource;
  bool loopLocalWaveIssueOrder = false;
  std::optional<unsigned> loopBufferIssueLookahead;
  bool registerReductionInputs = false;
  std::map<SharedExchangeKey, ExchangePrice> sharedExchange;
  std::map<std::string, ExchangePrice> waveExchange;
  std::map<std::string, std::string> waveExchangeProvenance;
  std::string exchangeSource;
  enum class ExchangeCapacityAccounting { Legacy, WaveOnly, Width4NoConflictProxy };
  ExchangeCapacityAccounting exchangeCapacityAccounting = ExchangeCapacityAccounting::Legacy;
  bool exchangeCapacityDiagnostic = false;
  std::array<SharedBatchSlope, 2> synchronousBatchSlopes{};
  std::map<SharedBatchKey, SharedBatchAnchor> synchronousBatchAnchors;
  std::map<int64_t, MmacConsumerPrice> i8MmacConsumers;
  double narrowLdsSharedIssueNs = 0.;
  std::optional<LdsCreditProfile> narrowLdsCredits;
  std::string rowReductionSource;
  bool crossWaveRows = false;
  bool scanDecomposition = false;
  bool scratchReuseBarriers = false;
  bool storeConsumerWaves = false;
  bool repeatedGrid = false;
  bool compactForwardingTasks = false;
  bool periodicMemoryGeometry = false;
  bool readyResourceOrder = false;
  bool refineGlobalMemoryOrder = false;
  bool bufferStoreDrain = false;
  bool version3 = false;
};

bool readProfile(llvm::StringRef payload, bool assumptions, Profile &profile,
                 std::string &error);

} // namespace layoutdp::scoring
