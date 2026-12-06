#ifndef TRITON_HCU_LAYOUT_TUNING_ANALYTIC_PROFILE_H
#define TRITON_HCU_LAYOUT_TUNING_ANALYTIC_PROFILE_H
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/JSON.h"
#include <map>
#include <string>
namespace layoutdp {
bool uniqueEarlyJSONKeys(llvm::StringRef payload);
struct EarlyHardwareProfile {
  std::string target, payloadSHA256;
  int64_t waveSize = 0;
  std::map<std::string, int64_t> resources;
  std::map<std::string, double> parameters;
};
// Strict schema/provenance/units. Assumptions are only accepted explicitly.
// No target-kernel measurements or learned weights enter this contract.
bool readEarlyHardwareProfile(llvm::StringRef payload, llvm::StringRef target,
    bool allowAssumptions, EarlyHardwareProfile &profile, std::string &reason);
llvm::json::Object estimateEarlyCapacity(const llvm::json::Object &layoutReport,
    llvm::StringRef profileJSON, llvm::ArrayRef<int64_t> grid,
    bool allowAssumptions = false);
// This overload consumes a profile validated by readEarlyHardwareProfile.
llvm::json::Object estimateEarlyCapacity(const llvm::json::Object &layoutReport,
    const EarlyHardwareProfile &profile, llvm::ArrayRef<int64_t> grid);
} // namespace layoutdp
#endif
