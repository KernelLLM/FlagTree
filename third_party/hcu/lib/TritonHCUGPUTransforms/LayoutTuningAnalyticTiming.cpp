#include "TritonHCUGPUTransforms/LayoutTuningAnalyticTiming.h"
#include "llvm/Support/SHA256.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <queue>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace layoutdp {
namespace {
bool fields(const llvm::json::Object *object, std::initializer_list<llvm::StringRef> names) {
  if (!object || object->size() != names.size()) return false;
  for (auto name : names) if (!object->get(name)) return false;
  return true;
}
struct GapIndex {
  double duration;
  std::map<double, double> holes;

  bool fits(double begin, double end) const {
    return begin < end && begin + duration <= end;
  }
  void add(double begin, double end) {
    if (fits(begin, end))
      holes.emplace_hint(holes.end(), begin, end);
  }

  // No finite hole is indexed beyond the last busy interval. Otherwise
  // [left, right) was one gap, and at most two of its pieces can survive.
  // Keep a surviving left node in place. A right-only survivor can reuse
  // the old node with a new key. No cursor outlives this reservation.
  void split(double left, double start, double end, double right, bool tail) {
    if (tail) {
      add(left, start);
      return;
    }
    if (!fits(left, right))
      return;
    auto it = holes.find(left);
    assert(it != holes.end() && it->second == right);
    const bool keepRight = fits(end, right);
    if (fits(left, start)) {
      it->second = start;
      if (keepRight)
        holes.emplace_hint(std::next(it), end, right);
    } else if (keepRight) {
      auto next = std::next(it);
      auto node = holes.extract(it);
      node.key() = end;
      holes.insert(next, std::move(node));
    } else {
      holes.erase(it);
    }
  }
};
struct Calendar {
  std::map<double, double> busy;
  llvm::SmallVector<GapIndex, 4> indexedGaps;
};
struct Resource {
  std::vector<Calendar> calendars;
  std::vector<double> releases;
  double demand = 0.;
};
bool finiteTime(double value) { return std::isfinite(value) && value >= 0.; }
// Half-open intervals. Later independent tasks can fill earlier holes: a
// previously reserved future interval must not serialize independent work now.
double scanGap(const std::map<double, double> &busy, double start, double duration) {
  if (!duration) return start;
  auto it = busy.upper_bound(start);
  if (it != busy.begin()) {
    auto previous = std::prev(it);
    if (previous->second > start) start = previous->second;
  }
  for (; it != busy.end() && it->first < start+duration; ++it)
    if (it->second > start) start = it->second;
  return start;
}
double gap(Calendar &calendar, double start, double duration) {
  const auto &busy = calendar.busy;
  if (busy.empty())
    return start;
  if (start >= busy.rbegin()->first)
    return std::max(start, busy.rbegin()->second);
  if (busy.size() < 32 || start + duration == start)
    return scanGap(busy, start, duration);
  auto index = llvm::find_if(calendar.indexedGaps, [&](const auto &entry) { return entry.duration == duration; });
  if (index == calendar.indexedGaps.end()) {
    if (calendar.indexedGaps.size() == 4)
      return scanGap(calendar.busy, start, duration);
    calendar.indexedGaps.push_back({duration, {}});
    index = std::prev(calendar.indexedGaps.end());
    double previous = 0.;
    for (auto [begin, end] : calendar.busy) {
      index->add(previous, begin);
      previous = end;
    }
  }
  // Earlier holes that are too small for this duration are absent from the
  // index. The only partial hole to check is the one containing start.
  auto next = index->holes.upper_bound(start);
  if (next != index->holes.begin() && start + duration <= std::prev(next)->second)
    return start;
  if (next != index->holes.end())
    return next->first;
  return std::max(start, calendar.busy.rbegin()->second);
}
std::pair<double,unsigned> earliest(Resource &resource, double start, double duration) {
  if (!duration)
    return {start, 0};
  std::pair<double,unsigned> result{std::numeric_limits<double>::infinity(),0};
  if (!resource.releases.empty()) {
    for (auto [i, release] : llvm::enumerate(resource.releases))
      result = std::min(result, {std::max(start, release), unsigned(i)});
  } else {
    for (auto [i, calendar] : llvm::enumerate(resource.calendars))
      result = std::min(result, {gap(calendar, start, duration), unsigned(i)});
  }
  return result;
}
void reserve(Calendar &calendar, double start, double end) {
  // Scheduling only needs the occupied union. Task-level reservations remain
  // separate in the report. Coalescing touching intervals avoids walking a
  // long list of contiguous device/CU services for each new independent CTA.
  auto &busy = calendar.busy;
  auto next = busy.empty() || start > busy.rbegin()->first
                  ? busy.end() : busy.lower_bound(start);
  if (!calendar.indexedGaps.empty()) {
    const double left = next == busy.begin() ? 0. : std::prev(next)->second;
    const double right = next == busy.end() ? std::numeric_limits<double>::infinity() : next->first;
    if (left > start || right < end) {
      calendar.indexedGaps.clear();
    } else {
      for (auto &index : calendar.indexedGaps)
        index.split(left, start, end, right, next == busy.end());
    }
  }
  auto merged = busy.end();
  if (next != busy.begin()) {
    auto previous = std::prev(next);
    if (previous->second >= start) {
      merged = previous;
      end = std::max(end, previous->second);
    }
  }
  while (next != busy.end() && next->first <= end) {
    end = std::max(end, next->second);
    next = busy.erase(next);
  }
  if (merged != busy.end())
    merged->second = end;
  else
    busy.emplace_hint(next, start, end);
}
uint64_t retire(Calendar &calendar, double frontier) {
  auto &busy = calendar.busy;
  auto kept = busy.begin();
  uint64_t retired = 0;
  while (kept != busy.end() && kept->second <= frontier) {
    ++kept;
    ++retired;
  }
  if (!retired)
    return 0;
  // Retiring a prefix only changes the first gap. Keep the duration
  // indexes for reservations still ahead of the admission frontier.
  const double previousEnd = std::prev(kept)->second;
  for (auto &index : calendar.indexedGaps) {
    index.holes.erase(index.holes.begin(), index.holes.upper_bound(previousEnd));
    if (kept != busy.end())
      index.add(0., kept->first);
  }
  busy.erase(busy.begin(), kept);
  return retired;
}
using Object = llvm::json::Object;
using Array = llvm::json::Array;

Object scheduleResult() {
  return Object{{"schema","early-service-schedule-v1"},{"available",false},
      {"unit","ns"},{"scheduler","topological-list-with-resource-gap-filling-v1"},
      {"kernel_score_claimed",false}};
}

Object scheduleFailure(llvm::StringRef reason) {
  auto result = scheduleResult();
  result["failure"] = reason.str();
  return result;
}

Object schedule(const EarlyServiceGraph &graph, bool includeTrace,
                llvm::ArrayRef<unsigned> ctaEnds = {}, unsigned ctaCount = 0,
                bool readyResourceOrder = false,
                llvm::ArrayRef<EarlyRepeatedSlot> sharedSlots = {},
                unsigned taskLimit = 1000000, unsigned exactResidentSlots = 0) {
  auto result = scheduleResult();
  if (readyResourceOrder)
    result["scheduler"] = "chronological-resource-ready-with-stable-task-ties-v1";
  if (graph.resources.size() > 65536 || graph.tasks.size() > taskLimit)
    return scheduleFailure("resource/task list missing or exceeds graph budget");

  std::vector<Resource> resources(graph.resources.size());
  uint64_t totalChannels = 0;
  for (auto [index, spec] : llvm::enumerate(graph.resources)) {
    if (spec.channels < 1 || spec.channels > 1024)
      return scheduleFailure("unique resource id and channel count in [1,1024] required");
    totalChannels += spec.channels;
    if (totalChannels > 1048576)
      return scheduleFailure("total resource channel budget exceeded");
    if (readyResourceOrder)
      resources[index].releases.resize(spec.channels);
    else
      resources[index].calendars.resize(spec.channels);
  }
  const auto &tasks = graph.tasks;
  Array rows;
  std::vector<double> finish(tasks.size()), critical(tasks.size());
  std::vector<double> issueReleased(graph.issueEdges ? tasks.size() : 0);
  std::vector<double> criticalIssue(graph.issueEdges ? tasks.size() : 0);
  double makespan = 0., criticalPath = 0., waiting = 0.;
  uint64_t searchSteps = 0;
  uint64_t retiredIntervals = 0;
  const uint64_t searchBudget = ctaCount && !exactResidentSlots ? repeatedGridSearchBudget : intervalSearchBudget;
  using ReadyTask = std::tuple<double, unsigned, unsigned>;
  struct ReadyUpdate {
    double time;
    std::optional<unsigned> blocker;
    llvm::SmallVector<unsigned, 4> changedResources;
  };
  auto visit = [&](unsigned index, unsigned begin, double admission,
                   double admissionBound, ReadyUpdate *event = nullptr,
                   const EarlyRepeatedSlot *slot = nullptr) -> llvm::StringRef {
    const auto &task = tasks[index];
    double ready = index == begin ? admission : 0.;
    double bound = index == begin ? admissionBound : 0.;
    for (auto dep : task.dependencies) {
      if (dep >= index)
        return "dependencies must be distinct earlier task ids";
      if (dep < begin)
        return "CTA template dependencies must stay within its execution scope";
      ready = std::max(ready, finish[dep]);
      bound = std::max(bound, critical[dep]);
    }
    for (auto dep : task.issueDependencies) {
      if (!graph.issueEdges || dep >= index)
        return "issue dependencies must be distinct earlier task ids";
      if (dep < begin)
        return "CTA template issue dependencies must stay within its execution scope";
      ready = std::max(ready, issueReleased[dep]);
      bound = std::max(bound, criticalIssue[dep]);
    }
    if (!finiteTime(task.latency))
      return "task label, dependencies and finite nonnegative latency required";
    double duration = task.latency;
    auto resourceFor = [&](unsigned id) {
      if (slot) {
        auto found = slot->resources.find(id);
        if (found != slot->resources.end())
          return found->second;
      }
      return id;
    };
    llvm::SmallVector<EarlyServiceRequest, 3> reservations;
    for (auto request : task.requests) {
      request.resource = resourceFor(request.resource);
      if (request.resource >= resources.size() || !finiteTime(request.duration) ||
          llvm::any_of(reservations, [&](const auto &r) { return r.resource == request.resource; }))
        return "known unique service resource and nonnegative duration required";
      duration = std::max(duration, request.duration);
      reservations.push_back(request);
    }
    if (!finiteTime(task.issueReleaseDelay) || task.issueReleaseDelay > duration ||
        (!graph.issueEdges && task.issueReleaseDelay != 0.))
      return "issue release must fall between task start and completion";
    for (auto hold : task.holds) {
      hold = resourceFor(hold);
      if (hold >= resources.size() ||
          llvm::any_of(reservations, [&](const auto &r) { return r.resource == hold; }))
        return "hold resource must be known and distinct from services/other holds";
      reservations.push_back({hold, duration});
    }
    double start = event ? std::max(ready, event->time) : ready;
    llvm::SmallVector<unsigned, 3> channels(reservations.size());
    for (;;) {
      if (++searchSteps > searchBudget)
        return "resource interval search budget exceeded";
      double next = start;
      std::optional<unsigned> blocker;
      for (auto [i, request] : llvm::enumerate(reservations)) {
        auto [at, channel] = earliest(resources[request.resource], start, request.duration);
        channels[i] = channel;
        if (at > next) {
          next = at;
          blocker = request.resource;
        }
      }
      if (!finiteTime(next) || !finiteTime(next+duration))
        return "schedule time overflow";
      if (next == start) break;
      if (event) {
        event->blocker = blocker;
        return {};
      }
      start = next;
      if (reservations.size() == 1) {
        // The selected channel already has an interval at the earliest
        // start. Account for the confirmation without querying it again.
        if (++searchSteps > searchBudget)
          return "resource interval search budget exceeded";
        break;
      }
    }
    Array assigned;
    // The final query was at the committed start. Each request reserves a
    // distinct resource, so earlier commits here cannot change its channel.
    for (auto [i, request] : llvm::enumerate(reservations)) {
      auto &resource = resources[request.resource];
      unsigned channel = channels[i];
      if (request.duration) {
        if (event) {
          // Ready events, dependency releases and CTA admissions advance in
          // time order. Earlier intervals cannot offer a gap to a later event.
          double &release = resource.releases[channel];
          assert(start >= release);
          retiredIntervals += release > 0.;
          release = start + request.duration;
          event->changedResources.push_back(request.resource);
        } else {
          reserve(resource.calendars[channel], start, start + request.duration);
        }
      }
      resource.demand += request.duration;
      if (!finiteTime(resource.demand))
        return "resource demand overflow";
      if (includeTrace)
        assigned.push_back(Object{{"resource",graph.resources[request.resource].name},
            {"channel",int64_t(channel)},{"start_ns",start},{"end_ns",start+request.duration}});
    }
    finish[index] = start+duration;
    critical[index] = bound+duration;
    if (graph.issueEdges) {
      issueReleased[index] = start + task.issueReleaseDelay;
      criticalIssue[index] = bound + task.issueReleaseDelay;
    }
    makespan = std::max(makespan, finish[index]);
    criticalPath = std::max(criticalPath, critical[index]);
    waiting += start-ready;
    if (!finiteTime(waiting) || !finiteTime(critical[index]))
      return "critical path or wait overflow";
    if (includeTrace) {
      Object row{{"id",int64_t(index)},{"label",task.label},{"ready_ns",ready},
          {"start_ns",start},{"finish_ns",finish[index]},{"duration_ns",duration},
          {"resource_wait_ns",start-ready}};
      if (task.issueReleaseDelay)
        row["issue_release_ns"] = issueReleased[index];
      row["reservations"] = std::move(assigned);
      rows.push_back(std::move(row));
    }
    return {};
  };
  if (ctaCount && sharedSlots.empty()) {
    if (ctaEnds.empty() || ctaCount < ctaEnds.size() || ctaEnds.back() != tasks.size())
      return scheduleFailure("invalid repeated CTA template extent");
    for (auto [slot, end] : llvm::enumerate(ctaEnds)) {
      unsigned begin = slot ? ctaEnds[slot - 1] : 0;
      if (end <= begin || end - begin < 2)
        return scheduleFailure("CTA template requires admit and completion tasks");
      const auto &admit = tasks[begin];
      if (admit.latency || admit.issueReleaseDelay || !admit.dependencies.empty() ||
          !admit.issueDependencies.empty() ||
          !admit.holds.empty() || !admit.requests.empty())
        return scheduleFailure("CTA template admission must be a zero-cost root");
      for (unsigned i = begin + 1; i < end; ++i)
        if (tasks[i].dependencies.empty() && tasks[i].issueDependencies.empty())
          return scheduleFailure("CTA template task must depend on its admission");
    }
  }
  if (readyResourceOrder) {
    // The explicit graph already carries the admission edges. A repeated
    // graph reuses just the resident slots and activates a slot again when
    // its previous CTA completes.
    unsigned slots = ctaCount ? ctaEnds.size() : 1;
    std::vector<llvm::SmallVector<unsigned, 4>> successors(tasks.size());
    std::vector<unsigned> initialPending(tasks.size()), slotForTask(tasks.size());
    for (unsigned slot = 0; slot < slots; ++slot) {
      unsigned begin = slot ? ctaEnds[slot - 1] : 0;
      unsigned end = ctaCount ? ctaEnds[slot] : tasks.size();
      for (unsigned i = begin; i < end; ++i) {
        slotForTask[i] = slot;
        if (!graph.issueEdges && !tasks[i].issueDependencies.empty())
          return scheduleFailure("issue dependency without issue edges");
        for (auto edges : {llvm::ArrayRef<unsigned>(tasks[i].dependencies),
                           llvm::ArrayRef<unsigned>(tasks[i].issueDependencies)})
          for (unsigned parent : edges) {
            if (parent < begin || parent >= i)
              return scheduleFailure("invalid dependency in ready-resource schedule");
            successors[parent].push_back(i);
            ++initialPending[i];
          }
      }
    }
    auto pending = initialPending;
    std::priority_queue<ReadyTask, std::vector<ReadyTask>, std::greater<ReadyTask>> ready;
    for (unsigned i = 0; i < tasks.size(); ++i)
      if (!pending[i])
        ready.emplace(0., slotForTask[i], i);
    std::vector<unsigned> currentCTA(slots), remaining(slots);
    std::iota(currentCTA.begin(), currentCTA.end(), 0);
    std::vector<double> admissions(slots), admissionBounds(slots), latestFinishes(slots);
    if (ctaCount)
      for (unsigned slot = 0; slot < slots; ++slot)
        remaining[slot] = ctaEnds[slot] - (slot ? ctaEnds[slot - 1] : 0);
    auto dataReady = [&](unsigned i) {
      double time = 0.;
      for (unsigned parent : tasks[i].dependencies)
        time = std::max(time, finish[parent]);
      for (unsigned parent : tasks[i].issueDependencies)
        time = std::max(time, issueReleased[parent]);
      return time;
    };
    // Waiting tasks queue behind one unavailable resource. Recomputing a
    // shared resource's earliest release updates just its queue head, even
    // if thousands of requests are already data-ready.
    using Waiter = std::pair<unsigned, unsigned>; // CTA order, task index.
    using ResourceEvent = std::pair<ReadyTask, unsigned>;
    std::vector<std::priority_queue<Waiter, std::vector<Waiter>, std::greater<Waiter>>>
        blocked(resources.size());
    std::vector<std::optional<ReadyTask>> advertised(resources.size());
    std::set<ResourceEvent> wakeups;
    auto refresh = [&](unsigned resource, double time) {
      if (advertised[resource])
        wakeups.erase({*advertised[resource], resource});
      if (blocked[resource].empty()) {
        advertised[resource].reset();
        return;
      }
      const auto &releases = resources[resource].releases;
      double release = *std::min_element(releases.begin(), releases.end());
      auto [cta, index] = blocked[resource].top();
      advertised[resource] = ReadyTask{std::max(time, release), cta, index};
      wakeups.emplace(*advertised[resource], resource);
    };
    unsigned completedCTAs = 0;
    while (!ready.empty() || !wakeups.empty()) {
      ReadyTask next;
      if (wakeups.empty() || (!ready.empty() && ready.top() < wakeups.begin()->first)) {
        next = ready.top();
        ready.pop();
      } else {
        auto resource = wakeups.begin()->second;
        next = wakeups.begin()->first;
        blocked[resource].pop();
        refresh(resource, std::get<0>(next));
      }
      auto [time, cta, index] = next;
      unsigned slot = slotForTask[index];
      unsigned begin = slot ? ctaEnds[slot - 1] : 0;
      ReadyUpdate event{time};
      if (auto error = visit(index, begin, admissions[slot], admissionBounds[slot],
                             &event); !error.empty())
        return scheduleFailure(error);
      if (event.blocker) {
        blocked[*event.blocker].emplace(cta, index);
        refresh(*event.blocker, time);
        continue;
      }
      for (unsigned resource : event.changedResources)
        if (!blocked[resource].empty())
          refresh(resource, time);
      for (unsigned child : successors[index])
        if (!--pending[child])
          ready.emplace(dataReady(child), cta, child);
      if (!ctaCount)
        continue;
      --remaining[slot];
      latestFinishes[slot] = std::max(latestFinishes[slot], finish[index]);
      unsigned end = ctaEnds[slot];
      if (index + 1 != end)
        continue;
      if (remaining[slot] || finish[index] < latestFinishes[slot])
        return scheduleFailure("CTA template completion must cover every scheduled result");
      ++completedCTAs;
      currentCTA[slot] += slots;
      if (currentCTA[slot] >= ctaCount)
        continue;
      admissions[slot] = finish[index];
      admissionBounds[slot] = critical[index];
      latestFinishes[slot] = 0.;
      remaining[slot] = end - begin;
      std::copy(initialPending.begin() + begin, initialPending.begin() + end,
                pending.begin() + begin);
      ready.emplace(finish[index], currentCTA[slot], begin);
    }
    if (ctaCount && completedCTAs != ctaCount)
      return scheduleFailure("ready-resource schedule did not complete the grid");
  } else if (!ctaCount) {
    for (unsigned i = 0; i < tasks.size(); ++i)
      if (auto error = visit(i, 0, 0., 0.); !error.empty())
        return scheduleFailure(error);
  } else {
    if (ctaCount < sharedSlots.size())
      return scheduleFailure("invalid shared CTA template ring extent");
    for (const auto &slot : sharedSlots) {
      if (slot.begin >= slot.end || slot.end - slot.begin < 2 || slot.end > tasks.size())
        return scheduleFailure("shared CTA template requires admit and completion tasks");
      const auto &admit = tasks[slot.begin];
      if (admit.latency || admit.issueReleaseDelay || !admit.dependencies.empty() ||
          !admit.issueDependencies.empty() || !admit.holds.empty() || !admit.requests.empty())
        return scheduleFailure("shared CTA template admission must be a zero-cost root");
      for (unsigned index = slot.begin + 1; index < slot.end; ++index)
        if (tasks[index].dependencies.empty() && tasks[index].issueDependencies.empty())
          return scheduleFailure("shared CTA template task must depend on its admission");
    }
    const unsigned slots = exactResidentSlots ? exactResidentSlots :
        sharedSlots.empty() ? ctaEnds.size() : sharedSlots.size();
    // The resource calendars are shared across all slots. Completion times
    // belong to the resident slot even when its immutable tasks are shared.
    std::vector<double> completions(slots), completionBounds(slots);
    for (unsigned cta = 0; cta < ctaCount; ++cta) {
      unsigned index = cta % slots;
      const auto *slot = sharedSlots.empty() ? nullptr :
          &sharedSlots[(exactResidentSlots ? cta : index) % sharedSlots.size()];
      unsigned begin = slot ? slot->begin : index ? ctaEnds[index - 1] : 0;
      unsigned end = slot ? slot->end : ctaEnds[index];
      double lastFinish = 0.;
      for (unsigned task = begin; task < end; ++task) {
        auto error = visit(task, begin, completions[index], completionBounds[index],
                           nullptr, slot);
        if (!error.empty())
          return scheduleFailure(error);
        lastFinish = std::max(lastFinish, finish[task]);
      }
      completions[index] = finish[end - 1];
      completionBounds[index] = critical[end - 1];
      if (completions[index] < lastFinish)
        return scheduleFailure("CTA template completion must cover every scheduled result");
      if (index + 1 == slots) {
        // No future CTA is eligible before the oldest slot completion.
        // Preserve every reservation that crosses or follows that frontier.
        double frontier = *std::min_element(completions.begin(), completions.end());
        for (auto &resource : resources)
          for (auto &calendar : resource.calendars)
            retiredIntervals += retire(calendar, frontier);
      }
    }
  }
  if (ctaCount) {
    auto numSlots = sharedSlots.empty() ? ctaEnds.size() : sharedSlots.size();
    result["repeated_grid"] = Object{{"template_ctas", int64_t(numSlots)},
        {"template_tasks", int64_t(tasks.size())}, {"scheduled_ctas", int64_t(ctaCount)},
        {"retired_resource_intervals", int64_t(retiredIntervals)},
        {"interval_search_steps", int64_t(searchSteps)}, {"extrapolated_ctas", int64_t(0)},
        {"summed_resource_wait_ns", waiting}};
    if (!sharedSlots.empty()) {
      int64_t logicalTasks = 0;
      for (const auto &slot : sharedSlots)
        logicalTasks += slot.end - slot.begin;
      (*result.getObject("repeated_grid"))["logical_ring_tasks"] = logicalTasks;
    }
  }
  std::vector<unsigned> order(resources.size());
  std::iota(order.begin(), order.end(), 0);
  llvm::sort(order, [&](unsigned a, unsigned b) { return graph.resources[a].name < graph.resources[b].name; });
  Array demands;
  demands.reserve(resources.size());
  double resourceBound = 0.;
  for (auto index : order) {
    const auto &resource = resources[index];
    unsigned channels = graph.resources[index].channels;
    double bound = resource.demand/channels;
    resourceBound = std::max(resourceBound, bound);
    demands.push_back(Object{{"resource",graph.resources[index].name},
        {"channels",int64_t(channels)},{"busy_channel_ns",resource.demand},
        {"demand_lower_bound_ns",bound},
        {"utilization",makespan ? resource.demand/(makespan*channels) : 0.}});
  }
  result["available"] = true;
  if (includeTrace) result["tasks"] = std::move(rows);
  result["makespan_ns"] = makespan;
  result["critical_path_lower_bound_ns"] = criticalPath;
  result["resource_demand_lower_bound_ns"] = resourceBound;
  result["summed_resource_wait_ns"] = waiting;
  result["wait_is_not_added_again_to_makespan"] = true;
  result["completion_policy"] = "start+max(latency,each-service-duration); holds-until-completion";
  if (graph.issueEdges)
    result["dependency_policy"] = "result dependencies release at completion, issue dependencies release at issue";
  result["resource_demands"] = std::move(demands);
  return result;
}


// Both the threshold-specific pruning and the diagnostic resource evidence
// traverse this same immutable repeated-grid map and same request/hold order.
// Their numerical rounding and policy/validation remain independent.
struct RepeatedTemplateView {
  const EarlyRepeatedSlot *slot;
  unsigned begin, end;
  uint64_t count;
};

RepeatedTemplateView repeatedTemplate(llvm::ArrayRef<unsigned> ctaEnds,
                                      llvm::ArrayRef<EarlyRepeatedSlot> sharedSlots,
                                      unsigned ctaCount, unsigned templates,
                                      unsigned index) {
  const auto *slot = sharedSlots.empty() ? nullptr : &sharedSlots[index];
  return {slot, slot ? slot->begin : index ? ctaEnds[index - 1] : 0,
          slot ? slot->end : ctaEnds[index],
          ctaCount / templates + (index < ctaCount % templates)};
}

unsigned mappedResource(const EarlyRepeatedSlot *slot, unsigned resource) {
  if (slot)
    if (auto mapped = slot->resources.find(resource); mapped != slot->resources.end())
      return mapped->second;
  return resource;
}

template <typename Add>
bool forEachReservation(const EarlyServiceTask &task, double &duration, Add add) {
  duration = task.latency;
  for (const auto &request : task.requests) {
    duration = std::max(duration, request.duration);
    if (!add(request.resource, request.duration))
      return false;
  }
  for (unsigned hold : task.holds)
    if (!add(hold, duration))
      return false;
  return true;
}

// A calendar ending by limit can reserve no more than channels * limit on
// any resource. Count requests by CTA template multiplicity without placing
// one interval. Round the test conservatively for floating-point endpoints.
double overloadedResource(const EarlyServiceGraph &graph, llvm::ArrayRef<unsigned> ctaEnds,
                          llvm::ArrayRef<EarlyRepeatedSlot> sharedSlots,
                          unsigned ctaCount, double limit) {
  if (!(limit > 0.) || !std::isfinite(std::nextafter(limit, INFINITY)))
    return 0.;
  struct Demand {
    long double duration = 0.;
    uint64_t terms = 0;
    uint64_t visits = 0;
  };
  std::vector<Demand> demands(graph.resources.size());
  const unsigned templates = sharedSlots.empty() ? ctaEnds.size() : sharedSlots.size();
  if (!templates || templates > ctaCount)
    return 0.;
  for (unsigned i = 0; i < templates; ++i) {
    auto [slot, begin, end, count] = repeatedTemplate(ctaEnds, sharedSlots, ctaCount,
                                                       templates, i);
    if (begin >= end || end > graph.tasks.size())
      return 0.;
    auto accumulate = [&](unsigned resource, double duration) {
      resource = mappedResource(slot, resource);
      if (resource >= demands.size() || !finiteTime(duration))
        return false;
      auto &work = demands[resource];
      work.duration += static_cast<long double>(duration) * count;
      ++work.terms;
      work.visits += count;
      return true;
    };
    for (unsigned idx = begin; idx < end; ++idx) {
      double duration;
      if (!forEachReservation(graph.tasks[idx], duration, accumulate))
        return 0.;
    }
  }
  const long double endpointRoundoff = std::nextafter(limit, INFINITY) - limit;
  double strongest = 0.;
  for (auto [i, work] : llvm::enumerate(demands)) {
    unsigned channels = graph.resources[i].channels;
    if (!channels)
      return 0.;
    long double sumError = work.duration * std::numeric_limits<long double>::epsilon() *
                           (2.L * work.terms + 4.L);
    long double bound = (work.duration - sumError - endpointRoundoff * work.visits) / channels;
    if (bound > limit)
      strongest = std::max(strongest, std::nextafter(static_cast<double>(bound), 0.));
  }
  return strongest;
}

Object scheduleRepeated(const EarlyServiceGraph &graph, llvm::ArrayRef<unsigned> ctaEnds,
                        unsigned ctaCount, bool readyOrder,
                        llvm::ArrayRef<EarlyRepeatedSlot> sharedSlots,
                        unsigned taskLimit, unsigned residentSlots, double calendarLimit) {
  double bound = overloadedResource(graph, ctaEnds, sharedSlots, ctaCount, calendarLimit);
  if (bound > calendarLimit) {
    auto result = scheduleFailure("resource demand exceeds event admission limit");
    result["calendar_demand_pruned"] = bound;
    return result;
  }
  return schedule(graph, false, ctaEnds, ctaCount, readyOrder, sharedSlots, taskLimit,
                  residentSlots);
}
} // namespace

Object repeatedGridDemandEvidence(
    const EarlyServiceGraph &graph, llvm::ArrayRef<unsigned> ctaEnds,
    llvm::ArrayRef<EarlyRepeatedSlot> sharedSlots, unsigned ctaCount,
    unsigned exactResidentSlots, unsigned taskLimit, uint64_t expectedTaskVisits) {
  // Account for immutable template tasks and their explicit edges/reservations.
  // The ceiling is independent of the normal interval search/task budgets.
  constexpr uint64_t proofWorkLimit = 2000000;
  const bool shared = !sharedSlots.empty();
  const size_t templates = shared ? sharedSlots.size() : ctaEnds.size();
  if (!ctaCount || ctaCount > maxRepeatedGridCTAs || !templates ||
      ctaCount < templates || !expectedTaskVisits ||
      graph.tasks.empty() || graph.tasks.size() > taskLimit ||
      graph.tasks.size() > proofWorkLimit || templates > proofWorkLimit ||
      expectedTaskVisits > uint64_t(std::numeric_limits<int64_t>::max()) ||
      graph.resources.empty() || graph.resources.size() > 65536 ||
      (shared && !ctaEnds.empty()) ||
      (!shared && (exactResidentSlots || ctaEnds.back() != graph.tasks.size())) ||
      (exactResidentSlots && (templates < exactResidentSlots ||
        (ctaCount != templates && templates % exactResidentSlots))))
    return {};
  uint64_t work = templates + graph.resources.size();
  auto spend = [&](uint64_t units) {
    if (work > proofWorkLimit || units > proofWorkLimit - work)
      return false;
    work += units;
    return true;
  };
  uint64_t totalChannels = 0;
  for (const auto &resource : graph.resources) {
    if (!resource.channels || resource.channels > 1024 || resource.name.empty())
      return {};
    totalChannels += resource.channels;
    if (totalChannels > 1048576)
      return {};
  }
  // Directed downward rounding bounds mathematical channel-time for the
  // declared durations. This is not a numerical certificate about a simulated
  // calendar deadline, and deliberately has no effect on overloadedResource.
  auto down = [](long double value) {
    return value > 0 ? std::nextafter(value, 0.L) : value;
  };
  auto toLowerDouble = [](long double value) {
    double converted = static_cast<double>(value);
    return converted > value ? std::nextafter(converted, 0.) : converted;
  };
  std::vector<long double> demands(graph.resources.size());
  std::vector<bool> referencedTasks(graph.tasks.size());
  uint64_t visits = 0, templateTasks = 0;
  for (unsigned i = 0; i < templates; ++i) {
    auto [slot, begin, end, count] = repeatedTemplate(ctaEnds, sharedSlots, ctaCount,
                                                       unsigned(templates), i);
    if (begin >= end || end > graph.tasks.size() || end - begin < 2)
      return {};
    if (!spend(2ULL * (end - begin) + (slot ? slot->resources.size() : 0)))
      return {};
    if (slot)
      for (const auto &mapping : slot->resources)
        if (mapping.first >= demands.size() || mapping.second >= demands.size())
          return {};
    const uint64_t represented = count * (end - begin);
    if (visits > expectedTaskVisits || represented > expectedTaskVisits - visits)
      return {};
    visits += represented;
    templateTasks += end - begin;
    const auto &admit = graph.tasks[begin];
    if (admit.latency || admit.issueReleaseDelay || !admit.dependencies.empty() ||
        !admit.issueDependencies.empty() || !admit.requests.empty() || !admit.holds.empty())
      return {};
    const auto &complete = graph.tasks[end - 1];
    if (complete.latency || complete.issueReleaseDelay || !complete.requests.empty() ||
        !complete.holds.empty())
      return {};
    auto localDependency = [&](unsigned dep, unsigned index) {
      return dep >= begin && dep < index;
    };
    std::vector<double> durations(end - begin);
    for (unsigned j = begin; j < end; ++j) {
      referencedTasks[j] = true;
      const auto &task = graph.tasks[j];
      if (!spend(2ULL * (task.dependencies.size() + task.issueDependencies.size()) +
                 task.requests.size() + task.holds.size()) ||
          !finiteTime(task.latency) || !finiteTime(task.issueReleaseDelay) ||
          (!graph.issueEdges && (task.issueReleaseDelay || !task.issueDependencies.empty())) ||
          (j != begin && task.dependencies.empty() && task.issueDependencies.empty()))
        return {};
      for (auto deps : {llvm::ArrayRef<unsigned>(task.dependencies),
                        llvm::ArrayRef<unsigned>(task.issueDependencies)})
        for (unsigned dep : deps)
          if (!localDependency(dep, j))
            return {};
      llvm::SmallDenseSet<unsigned, 8> reserved;
      auto add = [&](unsigned resource, double duration) {
        if (resource >= demands.size() || !finiteTime(duration))
          return false;
        resource = mappedResource(slot, resource);
        if (!reserved.insert(resource).second)
          return false;
        const long double term = down(static_cast<long double>(duration) * count);
        if (term > 0)
          demands[resource] = down(demands[resource] + term);
        return std::isfinite(demands[resource]);
      };
      double duration;
      if (!forEachReservation(task, duration, add) || task.issueReleaseDelay > duration)
        return {};
      durations[j - begin] = duration;
    }
    // Completion must cover the entire template via finish dependencies.
    // An issue edge is equivalent only if it releases at task completion.
    std::vector<bool> covered(end - begin);
    covered.back() = true;
    for (unsigned j = end; j-- > begin;) {
      if (!covered[j - begin])
        return {};
      for (unsigned dep : graph.tasks[j].dependencies)
        covered[dep - begin] = true;
      for (unsigned dep : graph.tasks[j].issueDependencies)
        if (graph.tasks[dep].issueReleaseDelay == durations[dep - begin])
          covered[dep - begin] = true;
    }
  }
  if (visits != expectedTaskVisits ||
      !llvm::all_of(referencedTasks, [](bool referenced) { return referenced; }))
    return {};
  long double strongest = 0.;
  unsigned strongestResource = 0, positiveResources = 0;
  for (auto [index, work] : llvm::enumerate(demands)) {
    if (work > 0)
      ++positiveResources;
    const long double bound = down(work / graph.resources[index].channels);
    if (bound > strongest) {
      strongest = bound;
      strongestResource = index;
    }
  }
  if (!(strongest > 0.) ||
      strongest > std::numeric_limits<double>::max() ||
      demands[strongestResource] > std::numeric_limits<double>::max() ||
      !(toLowerDouble(strongest) > 0.))
    return {};
  return Object{
      {"schema", "repeated-graph-resource-demand-v1"},
      {"complete_graph_coverage", true}, {"conditional_model_only", true},
      {"duration_available", false}, {"eligible_for_pruning", false},
      {"physical_time_claimed", false},
      {"basis", "downward-rounded declared request and hold durations per mapped channel"},
      {"model_resource_lower_bound_ns", toLowerDouble(strongest)},
      {"dominant_resource_index", int64_t(strongestResource)},
      {"dominant_resource", graph.resources[strongestResource].name},
      {"dominant_resource_busy_channel_ns_lower_bound",
          toLowerDouble(demands[strongestResource])},
      {"dominant_resource_channels", int64_t(graph.resources[strongestResource].channels)},
      {"positive_resources", int64_t(positiveResources)},
      {"grid_ctas", int64_t(ctaCount)}, {"template_ctas", int64_t(templates)},
      {"stored_tasks", int64_t(graph.tasks.size())}, {"template_tasks", int64_t(templateTasks)},
      {"virtual_task_visits", int64_t(visits)},
      {"proof_work_units", int64_t(work)}, {"proof_work_limit", int64_t(proofWorkLimit)}};
}

Object scheduleEarlyServices(const EarlyServiceGraph &graph, bool readyResourceOrder,
                             unsigned taskLimit) {
  return schedule(graph, false, {}, 0, readyResourceOrder, {}, taskLimit);
}

Object scheduleRepeatedGridServices(const EarlyServiceGraph &graph,
                                   llvm::ArrayRef<unsigned> ctaEnds,
                                   unsigned ctaCount, bool readyResourceOrder, double calendarLimit) {
  if (!ctaCount || ctaCount > maxRepeatedGridCTAs)
    return scheduleFailure("repeated grid exceeds bounded CTA count");
  return scheduleRepeated(graph, ctaEnds, ctaCount, readyResourceOrder, {},
                          1000000, 0, calendarLimit);
}

Object scheduleSharedRepeatedGridServices(const EarlyServiceGraph &graph,
                                          llvm::ArrayRef<EarlyRepeatedSlot> slots,
                                          unsigned ctaCount, double calendarLimit) {
  if (slots.empty() || !ctaCount || ctaCount > maxRepeatedGridCTAs)
    return scheduleFailure("shared repeated grid exceeds bounded CTA count");
  return scheduleRepeated(graph, {}, ctaCount, false, slots, 1000000, 0, calendarLimit);
}

Object scheduleSharedExactGridServices(const EarlyServiceGraph &graph,
                                       llvm::ArrayRef<EarlyRepeatedSlot> ctas,
                                       unsigned residentSlots, unsigned taskLimit,
                                       unsigned ctaCount, double calendarLimit) {
  if (!residentSlots || ctas.size() < residentSlots || ctaCount < ctas.size() ||
      ctaCount > maxRepeatedGridCTAs ||
      (ctaCount != ctas.size() && ctas.size() % residentSlots))
    return scheduleFailure("invalid exact CTA template grid or resident slots");
  return scheduleRepeated(graph, {}, ctaCount, false, ctas, taskLimit, residentSlots, calendarLimit);
}

Object serializeEarlyServiceGraph(const EarlyServiceGraph &graph) {
  Array resources, tasks;
  resources.reserve(graph.resources.size());
  tasks.reserve(graph.tasks.size());
  for (const auto &resource : graph.resources)
    resources.push_back(Object{{"id",resource.name},{"channels",int64_t(resource.channels)}});
  auto ids = [](const auto &values) {
    Array output;
    for (auto value : values) output.push_back(int64_t(value));
    return output;
  };
  for (auto [index, task] : llvm::enumerate(graph.tasks)) {
    Object row{{"id",int64_t(index)},{"label",task.label},{"latency_ns",task.latency}};
    row["dependencies"] = ids(task.dependencies);
    if (graph.issueEdges) row["issue_dependencies"] = ids(task.issueDependencies);
    if (task.issueReleaseDelay) row["issue_release_delay_ns"] = task.issueReleaseDelay;
    Array services, holds;
    for (auto request : task.requests)
      services.push_back(Object{{"resource",graph.resources[request.resource].name},
                                {"duration_ns",request.duration}});
    for (auto hold : task.holds) holds.push_back(graph.resources[hold].name);
    row["services"] = std::move(services);
    row["holds"] = std::move(holds);
    tasks.push_back(std::move(row));
  }
  Object result{{"schema",graph.issueEdges ? "early-service-graph-v2" : "early-service-graph-v1"},
                {"unit","ns"}};
  result["resources"] = std::move(resources);
  result["tasks"] = std::move(tasks);
  return result;
}

Object scheduleEarlyServices(const Object &graph, bool includeTrace, bool readyResourceOrder) {
  auto fail = scheduleFailure;
  bool issueEdges = graph.getString("schema") == "early-service-graph-v2";
  if (!fields(&graph,{"schema","unit","resources","tasks"}) ||
      (!issueEdges && graph.getString("schema") != "early-service-graph-v1") ||
      graph.getString("unit") != "ns") return fail("invalid semantic service graph schema/unit");
  auto *resourceRows = graph.getArray("resources"), *taskRows = graph.getArray("tasks");
  if (!resourceRows || !taskRows || resourceRows->size() > 65536 || taskRows->size() > 1000000)
    return fail("resource/task list missing or exceeds graph budget");
  EarlyServiceGraph typed;
  typed.issueEdges = issueEdges;
  typed.resources.reserve(resourceRows->size());
  typed.tasks.reserve(taskRows->size());
  llvm::StringMap<unsigned> resources;
  uint64_t totalChannels = 0;
  for (auto &value : *resourceRows) {
    auto *row = value.getAsObject();
    if (!fields(row,{"id","channels"})) return fail("invalid resource fields");
    auto id = row->getString("id"); auto channels = row->getInteger("channels");
    if (!id || id->empty() || !channels || *channels < 1 || *channels > 1024 || resources.count(*id))
      return fail("unique resource id and channel count in [1,1024] required");
    totalChannels += *channels;
    if (totalChannels > 1048576) return fail("total resource channel budget exceeded");
    resources.try_emplace(*id, typed.resources.size());
    typed.resources.push_back({id->str(), unsigned(*channels)});
  }
  for (unsigned i = 0; i < taskRows->size(); ++i) {
    auto *row = (*taskRows)[i].getAsObject();
    const bool hasIssueRelease = issueEdges && row && row->get("issue_release_delay_ns");
    bool validFields;
    if (hasIssueRelease)
      validFields = fields(row, {"id", "label", "dependencies", "issue_dependencies",
                                "issue_release_delay_ns", "latency_ns", "services", "holds"});
    else if (issueEdges)
      validFields = fields(row, {"id", "label", "dependencies", "issue_dependencies",
                                "latency_ns", "services", "holds"});
    else
      validFields = fields(row, {"id", "label", "dependencies", "latency_ns", "services", "holds"});
    if (!validFields || row->getInteger("id") != i)
      return fail("dense topological task ids/fields required");
    auto label = row->getString("label"); auto latency = row->getNumber("latency_ns");
    auto *deps = row->getArray("dependencies"), *services = row->getArray("services"), *holds = row->getArray("holds");
    if (!label || label->empty() || !latency || !finiteTime(*latency) || !deps || !services || !holds)
      return fail("task label, dependencies and finite nonnegative latency required");
    EarlyServiceTask task; task.label = label->str(); task.latency = *latency;
    if (hasIssueRelease) {
      auto delay = row->getNumber("issue_release_delay_ns");
      if (!delay || !finiteTime(*delay))
        return fail("finite nonnegative issue release delay required");
      task.issueReleaseDelay = *delay;
    }
    std::set<unsigned> uniqueDeps;
    for (auto &d : *deps) {
      auto id = d.getAsInteger();
      if (!id || *id < 0 || *id >= i || !uniqueDeps.insert(*id).second)
        return fail("dependencies must be distinct earlier task ids");
      task.dependencies.push_back(*id);
    }
    if (issueEdges) {
      const auto *issue = row->getArray("issue_dependencies");
      if (!issue)
        return fail("issue dependencies must be an array");
      for (const auto &edge : *issue) {
        auto id = edge.getAsInteger();
        if (!id || *id < 0 || *id >= i || !uniqueDeps.insert(*id).second)
          return fail("issue dependencies must be distinct earlier task ids");
        task.issueDependencies.push_back(*id);
      }
    }
    std::set<std::string> uniqueResources;
    for (auto &s : *services) {
      auto *service = s.getAsObject();
      if (!fields(service,{"resource","duration_ns"})) return fail("invalid service fields");
      auto id = service->getString("resource"); auto duration = service->getNumber("duration_ns");
      if (!id || !resources.count(*id) || !uniqueResources.insert(id->str()).second ||
          !duration || !finiteTime(*duration)) return fail("known unique service resource and nonnegative duration required");
      task.requests.push_back({resources.lookup(*id),*duration});
    }
    for (auto &h : *holds) {
      auto id = h.getAsString();
      if (!id || !resources.count(*id) || !uniqueResources.insert(id->str()).second)
        return fail("hold resource must be known and distinct from services/other holds");
      task.holds.push_back(resources.lookup(*id));
    }
    typed.tasks.push_back(std::move(task));
  }
  auto result = schedule(typed, includeTrace, {}, 0, readyResourceOrder);
  if (includeTrace && result.getBoolean("available").value_or(false)) {
    std::string serialized;
    llvm::raw_string_ostream graphStream(serialized);
    graphStream << llvm::json::Value(llvm::json::Object(graph));
    graphStream.flush();
    auto digest = llvm::SHA256::hash(llvm::arrayRefFromStringRef(serialized));
    result["serialized_graph_sha256"] = llvm::toHex(digest, true);
  }
  return result;
}
} // namespace layoutdp
