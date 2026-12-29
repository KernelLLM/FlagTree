#include "TritonHCUGPUTransforms/LayoutTuningAnalyticTiming.h"
#include <gtest/gtest.h>
#include <cmath>

namespace {
using namespace layoutdp;
using llvm::json::Object;

EarlyServiceGraph graph() {
  EarlyServiceGraph g;
  g.resources = {{"global", 2}, {"local0", 1}, {"local1", 1}};
  g.tasks.resize(3);
  g.tasks[0].label = "admit";
  auto &body = g.tasks[1];
  body.label = "body";
  body.dependencies.push_back(0);
  body.latency = 5;
  body.requests.push_back({0, 3});
  body.holds.push_back(1);
  g.tasks[2].label = "complete";
  g.tasks[2].dependencies.push_back(1);
  return g;
}

std::vector<EarlyRepeatedSlot> ring() {
  EarlyRepeatedSlot a, b;
  a.begin = b.begin = 0;
  a.end = b.end = 3;
  b.resources[1] = 2;
  return {a, b};
}

void verify(const Object &report, double expected, unsigned resource,
            uint64_t visits) {
  ASSERT_TRUE(report.getBoolean("complete_graph_coverage").value_or(false));
  EXPECT_TRUE(report.getBoolean("conditional_model_only").value_or(false));
  EXPECT_FALSE(report.getBoolean("duration_available").value_or(true));
  EXPECT_FALSE(report.getBoolean("eligible_for_pruning").value_or(true));
  EXPECT_FALSE(report.getBoolean("physical_time_claimed").value_or(true));
  auto bound = report.getNumber("model_resource_lower_bound_ns");
  ASSERT_TRUE(bound);
  EXPECT_LE(*bound, expected);
  EXPECT_NEAR(*bound, expected, expected * 1e-12);
  EXPECT_EQ(report.getInteger("dominant_resource_index").value_or(-1), resource);
  EXPECT_EQ(report.getInteger("virtual_task_visits").value_or(-1), visits);
}

TEST(BudgetDemand, SharedSlotMappingAndRemainder) {
  auto g = graph();
  auto slots = ring();
  auto early = scheduleSharedRepeatedGridServices(g, slots, 7);
  ASSERT_TRUE(early.getBoolean("available").value_or(false));
  auto report = repeatedGridDemandEvidence(g, {}, slots, 7, 0, 100, 21);
  verify(report, 20., 1, 21);
  EXPECT_EQ(report.getInteger("stored_tasks").value_or(-1), 3);
  EXPECT_EQ(report.getInteger("template_tasks").value_or(-1), 6);
  EXPECT_EQ(report.getInteger("dominant_resource_channels").value_or(-1), 1);
  EXPECT_GE(early.getNumber("makespan_ns").value_or(-1.),
            report.getNumber("model_resource_lower_bound_ns").value_or(INFINITY));
  auto after = scheduleSharedRepeatedGridServices(g, slots, 7);
  EXPECT_EQ(early.getNumber("makespan_ns"), after.getNumber("makespan_ns"));
  auto cutoff = scheduleSharedRepeatedGridServices(g, slots, 7, 5.);
  EXPECT_EQ(cutoff.getString("failure").value_or(""),
            "resource demand exceeds event admission limit");
  EXPECT_GT(cutoff.getNumber("calendar_demand_pruned").value_or(-1.), 5.);
  // At the mathematical resource bound, calendar pruning cannot occur.
  auto unpruned = scheduleSharedRepeatedGridServices(g, slots, 7, 20.);
  EXPECT_TRUE(unpruned.getBoolean("available").value_or(false));
  EXPECT_EQ(unpruned.getNumber("makespan_ns"), early.getNumber("makespan_ns"));
}

TEST(BudgetDemand, MultipleChannelsAndCompletionHolds) {
  auto g = graph();
  auto slots = ring();
  g.tasks[1].holds.clear();
  auto shared = repeatedGridDemandEvidence(g, {}, slots, 7, 0, 100, 21);
  verify(shared, 10.5, 0, 21);
  EXPECT_EQ(shared.getInteger("dominant_resource_channels").value_or(-1), 2);
  g = graph();
  g.tasks[1].latency = 1.;
  g.tasks[1].requests[0].duration = 7.;
  // The hold lasts through the longer request, not the nominal latency.
  verify(repeatedGridDemandEvidence(g, {}, slots, 7, 0, 100, 21), 28., 1, 21);
}

TEST(BudgetDemand, ExactAndDistinctTemplateMaps) {
  auto g = graph();
  auto slots = ring();
  slots.push_back(slots.front());
  verify(repeatedGridDemandEvidence(g, {}, slots, 5, 1, 100, 15), 15., 1, 15);
  auto complete = scheduleSharedExactGridServices(g, slots, 1, 100, 5);
  EXPECT_TRUE(complete.getBoolean("available").value_or(false));
  EXPECT_TRUE(repeatedGridDemandEvidence(g, {}, slots, 5, 2, 100, 15).empty());

  auto distinct = g;
  for (auto task : g.tasks) {
    for (auto &dep : task.dependencies)
      dep += 3;
    if (!task.holds.empty())
      task.holds[0] = 2;
    distinct.tasks.push_back(std::move(task));
  }
  std::vector<unsigned> ends{3, 6};
  verify(repeatedGridDemandEvidence(distinct, ends, {}, 7, 0, 100, 21),
         20., 1, 21);
}

TEST(BudgetDemand, VirtualVisitAndProofBudget) {
  auto g = graph();
  auto slots = ring();
  auto huge = repeatedGridDemandEvidence(g, {}, slots, 40000000, 0, 100,
                                          120000000);
  verify(huge, 100000000., 1, 120000000);
  EXPECT_LT(huge.getInteger("proof_work_units").value_or(100), 100);
  // A large number of distinct mappings is itself a proof cost.
  std::vector<EarlyRepeatedSlot> oversized(180000, slots.front());
  EXPECT_TRUE(repeatedGridDemandEvidence(g, {}, oversized, 180000, 0, 100,
                                        540000).empty());
}

TEST(BudgetDemand, RejectUnknownOrIncompleteGraph) {
  auto g = graph();
  auto slots = ring();
  EXPECT_TRUE(repeatedGridDemandEvidence(g, {}, slots, 7, 0, 100, 20).empty());
  EXPECT_TRUE(repeatedGridDemandEvidence(g, {}, slots, 7, 0, 2, 21).empty());
  slots[1].resources[1] = 0;
  EXPECT_TRUE(repeatedGridDemandEvidence(g, {}, slots, 7, 0, 100, 21).empty());
  slots = ring();
  auto invalid = g;
  invalid.tasks[1].requests[0].resource = 50;
  EXPECT_TRUE(repeatedGridDemandEvidence(invalid, {}, slots, 7, 0, 100, 21).empty());
  invalid = g;
  invalid.resources[1].channels = 0;
  EXPECT_TRUE(repeatedGridDemandEvidence(invalid, {}, slots, 7, 0, 100, 21).empty());
  invalid = g;
  invalid.tasks[2].dependencies[0] = 0;
  EXPECT_TRUE(repeatedGridDemandEvidence(invalid, {}, slots, 7, 0, 100, 21).empty());
  invalid = g;
  invalid.tasks.push_back({});
  EXPECT_TRUE(repeatedGridDemandEvidence(invalid, {}, slots, 7, 0, 100, 21).empty());
  invalid = g;
  invalid.issueEdges = true;
  invalid.tasks[2].dependencies.clear();
  invalid.tasks[2].issueDependencies.push_back(1);
  invalid.tasks[1].issueReleaseDelay = 2.;
  EXPECT_TRUE(repeatedGridDemandEvidence(invalid, {}, slots, 7, 0, 100, 21).empty());
  invalid.tasks[1].issueReleaseDelay = 5.;
  verify(repeatedGridDemandEvidence(invalid, {}, slots, 7, 0, 100, 21),
         20., 1, 21);
  invalid = g;
  invalid.tasks[1].requests[0].duration = NAN;
  EXPECT_TRUE(repeatedGridDemandEvidence(invalid, {}, slots, 7, 0, 100, 21).empty());
}
} // namespace
