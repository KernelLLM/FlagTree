// CPU-only execution of a lowered max-plus clock program. Memory routing,
// ingress, cache state, retirement and CTA refill remain in the model.
#include "SingleCtaGraph.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <optional>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {
using Edge = std::pair<int, double>;
using Rows = std::vector<std::vector<Edge>>;

struct Program {
  Rows links;
  std::vector<int> slots;
  std::vector<int> joins;
  std::string publish;
  // A factored join can notify several different weighted maxima. Only
  // their parent IDs are common. Keep the original double-precision lag
  // at each position, including the final bit of a rounded shift.
  struct Shift {
    int basis = -1;
    std::vector<double> lags;
  };
  std::vector<std::vector<int>> bases;
  std::vector<Shift> shifts;
  size_t stampCount = 0;
  size_t firstShift = 0;

  explicit Program(hcu_layout::SingleCtaGraph &graph)
      : links(std::move(graph.links)), slots(links.size(), -1),
        publish(links.size(), 0) {
    for (size_t i = 0; i < graph.incoming.size(); ++i) {
      if (graph.incoming[i] > 1) {
        slots[i] = joins.size();
        joins.push_back(graph.incoming[i]);
      }
    }
    for (size_t i = 0; i < graph.services.size(); ++i)
      publish[i] = !graph.services[i].empty() || i + 1 == graph.services.size();
  }

  explicit Program(py::handle spec)
      : links(spec.attr("links").cast<Rows>()),
        slots(spec.attr("join_slots").cast<std::vector<int>>()),
        joins(spec.attr("joins").cast<std::vector<int>>()),
        publish(spec.attr("publish").cast<std::string>()) {
    if (slots.size() != links.size() || publish.size() != links.size())
      throw std::invalid_argument("Inconsistent clock program dimensions");
    for (int slot : slots)
      if (slot < -1 || slot >= static_cast<int>(joins.size()))
        throw std::invalid_argument("Invalid clock join slot");
    for (const auto &row : links)
      for (const auto &edge : row)
        if (edge.first < 0 || edge.first >= static_cast<int>(links.size()))
          throw std::invalid_argument("Invalid successor clock");
    auto shifted = py::getattr(spec, "shifted", py::none());
    if (shifted.is_none())
      return;
    for (const auto &terms : shifted.attr("bases").cast<Rows>()) {
      auto &parents = bases.emplace_back();
      for (auto [parent, lag] : terms) {
        if (parent < 0 || !std::isfinite(lag))
          throw std::invalid_argument("Invalid shifted clock parent");
        parents.push_back(parent);
        stampCount = std::max(stampCount, size_t(parent) + 1);
      }
    }
    firstShift = links.size();
    for (py::handle action : shifted.attr("actions")) {
      auto &shift = shifts.emplace_back();
      if (action.is_none())
        continue;
      firstShift = std::min(firstShift, shifts.size() - 1);
      shift.basis = action.attr("basis").cast<int>();
      shift.lags = action.attr("lags").cast<std::vector<double>>();
      if (shift.basis < 0 || size_t(shift.basis) >= bases.size() ||
          shift.lags.empty() || bases[shift.basis].size() != shift.lags.size() ||
          !std::all_of(shift.lags.begin(), shift.lags.end(),
                       [](double lag) { return std::isfinite(lag); }))
        throw std::invalid_argument("Invalid shifted clock weights");
    }
    if (shifts.size() != links.size())
      throw std::invalid_argument("Invalid shifted clock dimensions");
  }
};

struct Family {
  std::shared_ptr<const Program> program;
  std::vector<std::shared_ptr<const Rows>> rotations;
  std::vector<bool> requests;
};

struct Resident {
  int cu;
  const Family &family;
  const Rows &ports;
  double origin;
  std::vector<int> pending;
  std::vector<double> arrivals;
  std::vector<double> stamps;

  Resident(int cu, const Family &family, int rotation, double origin)
      : cu(cu), family(family), ports(*family.rotations.at(rotation)),
        origin(origin), pending(family.program->joins),
        arrivals(pending.size(), origin),
        stamps(family.program->stampCount, std::numeric_limits<double>::quiet_NaN()) {}
};

struct Event {
  double time;
  int cta;
  int index;
  int localWake = -1;

  // Wakes have CTA -1 and a common increasing sequence across all queues.
  // A simultaneous physical event is ordered by CTA, then original vertex.
  bool operator>(const Event &other) const {
    return std::tie(time, cta, index) >
           std::tie(other.time, other.cta, other.index);
  }
};

struct Port {
  double free = 0.;
  std::deque<std::pair<int, int>> waiting;
};

class LocalCalendar {
  std::vector<Family> families;
  int portCount;
  std::vector<Port> ports;
  std::unordered_map<int, Resident> active;
  std::priority_queue<Event, std::vector<Event>, std::greater<Event>> heap;
  std::unordered_map<int, py::object> deviceWakes;
  int sequence = 0;
  std::vector<Edge> joins;

  void publish(int cta, Resident &state, int index, double tick,
               std::optional<double> floor) {
    const Program &program = *state.family.program;
    // A pure join never contends for a resource. Propagate it at the
    // final incoming edge, preserving the model's stack and addition order.
    while (true) {
      if (!program.shifts.empty()) {
        if (size_t(index) < state.stamps.size()) {
          state.stamps[index] = tick;
        } else if (const auto &shift = program.shifts.at(index); shift.basis >= 0) {
          // The Python interpreter can use a certified winner cache.
          // Here the exact scan is inexpensive and needs no gap estimate.
          const auto &parents = program.bases[shift.basis];
          tick = state.origin;
          for (size_t i = 0; i < parents.size(); ++i) {
            double stamp = state.stamps[parents[i]];
            if (std::isnan(stamp))
              throw std::invalid_argument("Shifted join precedes a source");
            tick = std::max(tick, stamp + shift.lags[i]);
          }
        }
      }
      for (auto [child, lag] : program.links.at(index)) {
        double arrival = tick + lag;
        int slot = program.slots[child];
        double ready = state.origin;
        if (slot < 0) {
          if (arrival > ready)
            ready = arrival;
        } else {
          double &prior = state.arrivals[slot];
          if (arrival > prior)
            prior = arrival;
          if (--state.pending[slot] != 0)
            continue;
          ready = prior;
        }
        if (program.publish[child]) {
          if (floor && *floor > ready)
            ready = *floor;
          enqueue(ready, cta, child);
        } else {
          joins.emplace_back(child, ready);
        }
      }
      if (joins.empty())
        break;
      std::tie(index, tick) = joins.back();
      joins.pop_back();
    }
  }

  bool reserve(int cu, int cta, int index, const std::vector<Edge> &services,
               bool wake, double &ready) {
    int base = cu * portCount;
    if (services.empty())
      return true;
    if (services.size() == 1) {
      auto [offset, amount] = services.front();
      int key = base + offset;
      Port &port = ports[key];
      if (port.free > ready || (!wake && !port.waiting.empty())) {
        // A joint reservation may have extended the port's clock after
        // this wake was queued. The previous head keeps its position.
        if (wake || port.waiting.empty())
          heap.push({port.free, -1, sequence++, key});
        if (wake)
          port.waiting.emplace_front(cta, index);
        else
          port.waiting.emplace_back(cta, index);
        return false;
      }
      port.free = ready + amount;
      if (!port.waiting.empty())
        heap.push({port.free, -1, sequence++, key});
      return true;
    }
    return reserveReady(base, cta, index, services, ready);
  }

  bool reserveReady(int base, int cta, int index,
                    const std::vector<Edge> &services, double &ready) {
    for (const auto &service : services)
      ready = std::max(ready, ports[base + service.first].free);
    // The current event has already been popped. Only an earlier heap
    // time can overtake a blocked joint admission, never an equal time.
    if (!heap.empty() && heap.top().time < ready) {
      enqueue(ready, cta, index);
      return false;
    }
    for (auto [offset, amount] : services)
      ports[base + offset].free = ready + amount;
    return true;
  }

  explicit LocalCalendar(hcu_layout::SingleCtaGraph &graph)
      : portCount(graph.portCount), ports(portCount) {
    auto &family = families.emplace_back();
    family.program = std::make_shared<Program>(graph);
    family.rotations.push_back(std::make_shared<Rows>(std::move(graph.services)));
  }

public:
  // The isolated CU replay retries *all* blocked reservations by ready
  // time, including single-port events. Device replay below still queues
  // single-port clients in FIFO order. A lone CTA uses the initial slot
  // and requires neither a refill policy nor a device wire table.
  static double replaySingle(py::tuple rows, py::tuple ids, py::sequence ports) {
    hcu_layout::SingleCtaGraph graph(rows, ids, ports);
    LocalCalendar calendar(graph);
    calendar.launch(0, 0, 0, 0, 0.);
    Resident &state = calendar.active.at(0);
    unsigned steps = 0;
    while (!calendar.heap.empty()) {
      if (++steps % 1024 == 0 && PyErr_CheckSignals() < 0)
        throw py::error_already_set();
      auto event = calendar.heap.top();
      calendar.heap.pop();
      int index = event.index;
      if (static_cast<size_t>(index) + 1 == state.ports.size())
        return std::max(event.time, calendar.tail());
      if (calendar.reserveReady(0, 0, index, state.ports.at(index), event.time))
        calendar.publish(0, state, index, event.time, std::nullopt);
    }
    throw std::invalid_argument("Single CTA clock did not retire");
  }

  LocalCalendar(py::sequence variants, py::sequence programs,
                py::sequence requests, int units, int portCount)
      : portCount(portCount) {
    if (units <= 0 || portCount < 0 || portCount > 1000000 / units ||
        variants.size() != programs.size() || requests.size() != programs.size())
      throw std::invalid_argument("Invalid local calendar dimensions");
    ports.resize(units * portCount);
    std::unordered_map<PyObject *, std::shared_ptr<const Program>> compiled;
    std::unordered_map<PyObject *, std::shared_ptr<const Rows>> tables;
    for (size_t i = 0; i < programs.size(); ++i) {
      Family &family = families.emplace_back();
      py::object spec = programs[i];
      if (spec.is_none())
        continue;
      auto &program = compiled[spec.ptr()];
      if (!program)
        program = std::make_shared<Program>(spec);
      family.program = program;
      for (py::handle request : requests[i])
        family.requests.push_back(!request.is_none());
      if (family.requests.empty() || family.requests.back() ||
          family.requests.size() > program->links.size())
        throw std::invalid_argument("Invalid retirement event");
      if (!program->shifts.empty() &&
          (program->stampCount > family.requests.size() ||
           program->firstShift < family.requests.size()))
        throw std::invalid_argument("Shifted join overlaps a physical event");
      for (py::handle graph : variants[i]) {
        py::object services = graph.cast<py::tuple>()[2];
        auto &table = tables[services.ptr()];
        if (!table) {
          table = std::make_shared<Rows>(services.cast<Rows>());
          for (const auto &event : *table)
            for (const auto &service : event)
              if (service.first < 0 || service.first >= portCount)
                throw std::invalid_argument("Invalid physical port index");
        }
        if (table->size() != family.requests.size() || !table->back().empty())
          throw std::invalid_argument("Inconsistent service table");
        family.rotations.push_back(table);
      }
    }
  }

  void enqueue(double time, int cta, int index) {
    heap.push({time, cta, index});
  }

  void wake(double time, py::object key) {
    deviceWakes.emplace(sequence, std::move(key));
    heap.push({time, -1, sequence++});
  }

  void launch(int cta, int cu, int kind, int rotation, double time) {
    const Family &family = families.at(kind);
    if (!family.program || cta < 0 || cu < 0 ||
        (portCount && static_cast<size_t>(cu) >= ports.size() / portCount))
      throw std::invalid_argument("Invalid CTA assignment");
    if (!active.try_emplace(cta, cu, family, rotation, time).second)
      throw std::invalid_argument("Duplicate resident CTA");
    enqueue(time, cta, 0);
  }

  void resume(int cta, int index, double time, std::optional<double> floor) {
    publish(cta, active.at(cta), index, time, floor);
  }

  py::object advance(std::optional<double> limit, std::optional<double> floor) {
    unsigned steps = 0;
    while (!heap.empty() && (!limit || heap.top().time < *limit)) {
      // Allow the scorer's per-candidate SIGALRM to interrupt long runs.
      if (++steps % 1024 == 0 && PyErr_CheckSignals() < 0)
        throw py::error_already_set();
      Event event = heap.top();
      heap.pop();
      double ready = event.time;
      if (floor)
        ready = *floor = std::max(*floor, ready);
      int cta = event.cta;
      int index = event.index;
      bool waking = cta < 0;
      if (waking) {
        if (event.localWake < 0) {
          auto key = deviceWakes.at(index);
          deviceWakes.erase(index);
          return py::make_tuple(ready, cta, index, key);
        }
        auto &queue = ports.at(event.localWake).waiting;
        if (queue.empty())
          continue;
        std::tie(cta, index) = queue.front();
        queue.pop_front();
      }
      Resident &state = active.at(cta);
      if (state.family.requests.at(index))
        return py::make_tuple(ready, cta, index, "");
      if (static_cast<size_t>(index) == state.ports.size() - 1) {
        active.erase(cta);
        return py::make_tuple(ready, cta, index, "");
      }
      if (reserve(state.cu, cta, index, state.ports[index], waking, ready))
        publish(cta, state, index, ready, std::nullopt);
    }
    return py::none();
  }

  double tail() const {
    double result = 0.;
    for (const auto &port : ports)
      result = std::max(result, port.free);
    return result;
  }
};
} // namespace

void init_hcu_local_calendar(py::module &layout) {
  py::class_<LocalCalendar>(layout, "LocalCalendar")
      .def_static("replay_single", &LocalCalendar::replaySingle)
      .def(py::init<py::sequence, py::sequence, py::sequence, int, int>())
      .def("launch", &LocalCalendar::launch)
      .def("wake", &LocalCalendar::wake)
      .def("enqueue", &LocalCalendar::enqueue)
      .def("advance", &LocalCalendar::advance)
      .def("resume", &LocalCalendar::resume)
      .def("tail", &LocalCalendar::tail);
  layout.attr("LocalCalendar").attr("supports_shifted") = py::bool_(true);
}
