// Convert the cost model's immutable incoming clock rows to a ready graph.
// This file is private to the HCU layout extension.
#pragma once

#include <pybind11/pybind11.h>

#include <cmath>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hcu_layout {

// Many readers share the same immutable block of weighted parents. Keep a
// single maximum for each such block. Only the final, zero-delay link to
// each reader is new. Never reassociate two nonzero floating point lags.
struct SingleCtaGraph {
  using Edges = std::vector<std::pair<int, double>>;
  using Rows = std::vector<Edges>;
  Rows links;
  Rows services;
  std::vector<int> incoming;
  int portCount = 0;

  SingleCtaGraph(pybind11::tuple rows, pybind11::tuple ids,
                 pybind11::sequence ports) {
    namespace py = pybind11;
    if (rows.size() < 2 || rows.size() != ids.size() ||
        rows.size() != ports.size() || rows.size() > (1u << 21))
      throw std::invalid_argument("Invalid single CTA clock dimensions");
    const int count = static_cast<int>(rows.size());
    services.resize(count);
    links.resize(count);
    incoming.resize(count);
    std::unordered_map<PyObject *, int> joins;
    std::vector<int> index;
    py::dict slots;
    for (int i = 0; i < count; ++i) {
      if (!(i % 256) && PyErr_CheckSignals() < 0)
        throw py::error_already_set();
      int original = ids[i].cast<int>();
      if (original < 0 || original > (1 << 24) ||
          static_cast<size_t>(original) < index.size() || (!i && original))
        throw std::invalid_argument("Unordered clock identities");

      auto edge = [&](int target, py::handle id, py::handle weight) {
        int source = py::cast<int>(id);
        double lag = py::cast<double>(weight);
        if (source < 0 || static_cast<size_t>(source) >= index.size() ||
            index[source] < 0 || !std::isfinite(lag))
          throw std::invalid_argument("Invalid predecessor clock");
        links[index[source]].emplace_back(target, lag);
        ++incoming[target];
      };

      py::handle row = rows[i];
      if (py::isinstance<py::dict>(row)) {
        for (auto item : py::reinterpret_borrow<py::dict>(row))
          edge(i, item.first, item.second);
      } else {
        // rows retains every block for the lifetime of this conversion.
        for (auto range : row.attr("ranges")) {
          for (auto block : range.attr("blocks")) {
            auto [it, fresh] = joins.try_emplace(block.ptr(), links.size());
            int gate = it->second;
            if (fresh) {
              links.emplace_back();
              incoming.push_back(0);
              for (auto entry : block.attr("entries")) {
                auto pair = py::cast<py::tuple>(entry);
                if (pair.size() != 2)
                  throw std::invalid_argument("Invalid clock row entry");
                edge(gate, pair[0], pair[1]);
              }
              if (!incoming[gate])
                throw std::invalid_argument("Empty weighted join");
            }
            links[gate].emplace_back(i, 0.);
            ++incoming[i];
          }
        }
      }
      if (i && !incoming[i])
        throw std::invalid_argument("Unreachable clock");
      index.resize(original + 1, -1);
      index[original] = i;
      for (auto item : ports[i]) {
        auto pair = py::cast<py::tuple>(item);
        if (pair.size() != 2)
          throw std::invalid_argument("Invalid local reservation");
        py::handle name = pair[0];
        if (!slots.contains(name))
          slots[name] = portCount++;
        double amount = pair[1].cast<double>();
        if (!std::isfinite(amount) || amount < 0.)
          throw std::invalid_argument("Invalid port duration");
        services[i].emplace_back(slots[name].cast<int>(), amount);
      }
    }
    if (!services.front().empty() || !services.back().empty())
      throw std::invalid_argument("Invalid CTA admission or retirement");
  }
};
} // namespace hcu_layout
