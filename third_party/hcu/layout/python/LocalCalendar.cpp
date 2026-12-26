// CPU-only execution of a lowered max-plus clock program. Memory routing,
// ingress, cache state, retirement and CTA refill remain in the model.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstdint>
#include <deque>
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

  Resident(int cu, const Family &family, int rotation, double origin)
      : cu(cu), family(family), ports(*family.rotations.at(rotation)),
        origin(origin), pending(family.program->joins),
        arrivals(pending.size(), origin) {}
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

public:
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
      .def(py::init<py::sequence, py::sequence, py::sequence, int, int>())
      .def("launch", &LocalCalendar::launch)
      .def("wake", &LocalCalendar::wake)
      .def("enqueue", &LocalCalendar::enqueue)
      .def("advance", &LocalCalendar::advance)
      .def("resume", &LocalCalendar::resume)
      .def("tail", &LocalCalendar::tail);
}
