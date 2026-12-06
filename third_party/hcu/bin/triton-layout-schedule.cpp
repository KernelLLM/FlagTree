#include "TritonHCUGPUTransforms/LayoutTuningAnalyticTiming.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

int main(int argc, char **argv) {
  llvm::cl::opt<std::string> input(llvm::cl::Positional, llvm::cl::Required);
  llvm::cl::opt<bool> readyOrder("ready-resource-order", llvm::cl::init(false),
      llvm::cl::desc("Schedule tasks chronologically by feasible issue time"));
  llvm::cl::opt<bool> summary("summary", llvm::cl::init(false),
      llvm::cl::desc("Omit per-task reservations from the result"));
  llvm::cl::ParseCommandLineOptions(argc, argv,
      "Schedule an explicit semantic service graph; no TTGIR or ISA lowering\n");
  auto buffer = llvm::MemoryBuffer::getFile(input);
  if (!buffer) { llvm::errs() << "cannot read service graph\n"; return 2; }
  auto graph = llvm::json::parse((*buffer)->getBuffer());
  if (!graph) {
    llvm::errs() << "invalid service graph JSON: " << llvm::toString(graph.takeError()) << "\n";
    return 2;
  }
  auto *object = graph->getAsObject();
  if (!object) { llvm::errs() << "service graph must be an object\n"; return 2; }
  auto report = layoutdp::scheduleEarlyServices(*object, !summary, readyOrder);
  bool available = report.getBoolean("available").value_or(false);
  llvm::outs() << llvm::json::Value(std::move(report)) << "\n";
  return available ? 0 : 1;
}
