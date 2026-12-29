// Keep the service makespan, CTA throughput floor and lower bounds distinct.
#pragma once

#include "ServiceSchedule.h"
#include "ServiceProfile.h"
#include <algorithm>

namespace layoutdp::scoring {

inline void reportSchedule(
    Object &result, Object &schedule, const Profile &profile,
    const ServiceSchedule &plan, int64_t total, int64_t warps,
    int64_t virtualTaskCount, int64_t aliasedForwardingTasks,
    int64_t distinctGraphs, bool linearSingleCTACluster) {
  double serviceTime = *schedule.getNumber("makespan_ns");
  double predictedTime = serviceTime;
  if (profile.ctaTurnover && linearSingleCTACluster &&
      llvm::is_contained({1, 2, 4, 8}, warps)) {
    const auto &price = *profile.ctaTurnover;
    if (total >= price.minimumGridCTAs && total <= price.maximumGridCTAs) {
      double turnoverTime = price.nsPerGridCTA * total;
      predictedTime = std::max(serviceTime, turnoverTime);
      result["cta_turnover_floor"] = Object{
          {"ns_per_grid_cta", price.nsPerGridCTA}, {"floor_ns", turnoverTime},
          {"service_graph_ns", serviceTime}, {"dominates", turnoverTime > serviceTime},
          {"source", price.source}};
    }
  }
  result["predicted_kernel_time_ns"] = predictedTime;
  result["grid_ctas"]=int64_t(total);result["num_warps"]=warps;
  result["service_task_count"] = virtualTaskCount;
  if (profile.compactForwardingTasks)
    result["aliased_forwarding_tasks"] = aliasedForwardingTasks;
  if (plan.repeated)
    result["repeated_grid"] = std::move(*schedule.get("repeated_grid"));
  if (plan.reuseExact) {
    result["exact_cta_graph_reuse"] = Object{
        {"distinct_graphs", distinctGraphs},
        {"resident_slots", int64_t(plan.residentSlots)}, {"stored_tasks", int64_t(plan.graph.tasks.size())},
        {"scheduled_tasks", virtualTaskCount}, {"scheduled_ctas", int64_t(total)}};
  }
  result["critical_path_lower_bound_ns"]=*schedule.getNumber("critical_path_lower_bound_ns");
  result["resource_demand_lower_bound_ns"]=*schedule.getNumber("resource_demand_lower_bound_ns");
  result["resource_demands"]=std::move(*schedule.get("resource_demands"));
  result["scheduling_policy"]="x-fast CTA enumeration; round-robin CU assignment; cyclic resident slots; per-wave dependency DAG; profile-declared CU pipelines and issue partitions";
  if (profile.readyResourceOrder)
    result["resource_order"] = schedule.getString("scheduler")->str();
  Array partitioned;for(auto &name:profile.partitionedPipelines)partitioned.push_back(name);
  result["compute_partitioning"]=Object{{"count",profile.partitionsPerCU},{"pipelines",std::move(partitioned)},
      {"wave_assignment","(resident_slot*num_warps+wave)%partition_count"},
      {"rate_policy","profile rate is aggregate per CU; each partition receives rate/count"},
      {"hardware_scheduler_claimed",false}};
}

} // namespace layoutdp::scoring
