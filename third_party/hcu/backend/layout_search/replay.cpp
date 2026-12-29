// Per-launch guards for verified HCU deployments. The matcher owns only
// metadata and launchers. Live tensors and addresses never escape the call.
#include <c10/macros/Macros.h>
// Some HCU torch wheels omit the headers for these optional dependencies.
#if !__has_include(<gflags/gflags.h>)
#undef C10_USE_GFLAGS
#endif
#if !__has_include(<glog/logging.h>)
#undef C10_USE_GLOG
#endif
#include <torch/csrc/Dtype.h>
#include <torch/csrc/autograd/python_variable.h>
#include <pybind11/stl.h>
#include <array>
#include <cstring>
#include <vector>

namespace py = pybind11;
namespace {

constexpr size_t MaxArgs = 256;
using Range = std::pair<size_t, size_t>;

bool sameValue(PyObject *value, PyObject *expected) {
  if (!expected || Py_TYPE(value) != Py_TYPE(expected))
    return false;
  if (value == expected)
    return true;
  if (PyFloat_CheckExact(value)) {
    const double a = PyFloat_AS_DOUBLE(value), b = PyFloat_AS_DOUBLE(expected);
    return std::memcmp(&a, &b, sizeof(double)) == 0;
  }
  if (PyBool_Check(value) || value == Py_None)
    return false;
  int result = PyObject_RichCompareBool(value, expected, Py_EQ);
  if (result < 0)
    throw py::error_already_set();
  return result == 1;
}

bool sameOptions(const py::dict &expected, const py::set &names, PyObject *kw) {
  // A cached CompiledKernel fixes the compiler options at construction.
  if (kw == Py_None)
    return true;
  if (!PyDict_Check(kw))
    return false;
  PyObject *name, *value;
  Py_ssize_t cursor = 0, count = 0;
  while (PyDict_Next(kw, &cursor, &name, &value)) {
    int argument = PySet_Contains(names.ptr(), name);
    if (argument < 0)
      throw py::error_already_set();
    if (argument)
      continue;
    if (!sameValue(value, PyDict_GetItem(expected.ptr(), name)))
      return false;
    ++count;
  }
  return count == PyDict_GET_SIZE(expected.ptr());
}

struct View {
  const c10::StorageImpl *storage;
  uintptr_t base, ptr;
  size_t bytes;
};

bool overlaps(uintptr_t a, size_t sizeA, uintptr_t b, size_t sizeB) {
  return a <= b ? b - a < sizeA : a - b < sizeB;
}

struct TensorGuard {
  size_t pos, bytes, residue;
  int64_t offset;
  at::ScalarType dtype;
  std::vector<int64_t> shape, strides;
  std::string object, storage;

  TensorGuard(size_t pos, py::dict desc)
      : pos(pos), bytes(desc["bytes"].cast<size_t>()),
        residue(desc["residue"].cast<size_t>()),
        offset(desc["offset"].cast<int64_t>()),
        shape(desc["shape"].cast<std::vector<int64_t>>()),
        strides(desc["strides"].cast<std::vector<int64_t>>()),
        object(desc["name"].cast<std::string>()),
        storage(desc["storage"].cast<std::string>()) {
    auto type = desc["dtype"];
    if (!THPDtype_Check(type.ptr()))
      throw py::value_error("Expected torch dtype");
    dtype = reinterpret_cast<THPDtype *>(type.ptr())->scalar_type;
  }

  bool check(PyObject *arg, int device, View &view) const {
    // Wrappers and subclasses with a custom data_ptr require a frontend codec.
    if (!THPVariable_CheckExact(arg))
      return false;
    const auto &tensor = THPVariable_Unpack(arg);
    if (!tensor.defined() || !tensor.is_cuda() || tensor.get_device() != device ||
        tensor.layout() != at::kStrided || tensor.scalar_type() != dtype ||
        tensor.is_neg() || tensor.is_conj() || !tensor.has_storage() ||
        tensor.sizes() != at::IntArrayRef(shape) ||
        tensor.strides() != at::IntArrayRef(strides) ||
        tensor.storage_offset() != offset)
      return false;
    const auto &allocation = tensor.storage();
    view = {allocation.unsafeGetStorageImpl(),
            reinterpret_cast<uintptr_t>(allocation.data()),
            reinterpret_cast<uintptr_t>(tensor.const_data_ptr()),
            allocation.nbytes()};
    return view.bytes == bytes && view.ptr % 16 == residue;
  }
};

struct Rule {
  py::object launch;
  py::tuple grid;
  py::dict options;
  std::vector<size_t> order, nonempty;
  std::vector<Range> disjoint, spans;
  std::vector<TensorGuard> tensors;
  std::vector<std::pair<size_t, py::object>> scalars;

  explicit Rule(py::dict plan)
      : launch(plan["launch"]), grid(plan["grid"].cast<py::tuple>()),
        options(plan["options"].cast<py::dict>()),
        order(plan["order"].cast<std::vector<size_t>>()),
        nonempty(plan["nonempty"].cast<std::vector<size_t>>()),
        disjoint(plan["disjoint"].cast<std::vector<Range>>()),
        spans(plan["spans"].cast<std::vector<Range>>()) {
    auto args = plan["arguments"].cast<py::list>();
    if (args.size() > MaxArgs || order.size() > MaxArgs || grid.size() != 3)
      throw py::value_error("Invalid HCU argument count or grid");
    std::array<bool, MaxArgs> tensorSlot{};
    size_t pos = 0;
    for (auto arg : args) {
      if (PyDict_Check(arg.ptr())) {
        tensors.emplace_back(pos, py::reinterpret_borrow<py::dict>(arg));
        tensorSlot[pos] = true;
      } else {
        scalars.emplace_back(pos, py::reinterpret_borrow<py::object>(arg));
      }
      ++pos;
    }
    for (auto i : order)
      if (i >= args.size())
        throw py::value_error("Invalid HCU ABI position");
    auto requireTensor = [&](size_t i) {
      if (i >= MaxArgs || !tensorSlot[i])
        throw py::value_error("Storage check needs a tensor");
    };
    for (auto i : nonempty)
      requireTensor(i);
    for (auto [a, b] : disjoint) {
      requireTensor(a);
      requireTensor(b);
    }
    for (auto [i, length] : spans) {
      requireTensor(i);
      if (!length)
        throw py::value_error("Empty HCU storage span");
    }
  }

  bool matches(const py::tuple &actual, const py::tuple &args, int device) const {
    if (args.size() != tensors.size() + scalars.size() || !actual.size() ||
        actual.size() > 3)
      return false;
    // CompiledKernel callers pad one- and two-dimensional grids with ones.
    for (size_t i = 0; i < 3; ++i) {
      auto expected = PyTuple_GET_ITEM(grid.ptr(), i);
      if (i < actual.size() ? !sameValue(PyTuple_GET_ITEM(actual.ptr(), i), expected)
                            : PyLong_AsLong(expected) != 1)
        return false;
    }
    auto get = [&](size_t i) { return PyTuple_GET_ITEM(args.ptr(), i); };
    for (auto &[i, value] : scalars)
      if (!sameValue(get(i), value.ptr()))
        return false;
    std::array<View, MaxArgs> views;
    for (size_t i = 0; i < tensors.size(); ++i) {
      const auto &a = tensors[i];
      if (!a.check(get(a.pos), device, views[a.pos]))
        return false;
      for (size_t j = 0; j < i; ++j) {
        const auto &b = tensors[j];
        if ((get(a.pos) == get(b.pos)) != (a.object == b.object) ||
            (views[a.pos].storage == views[b.pos].storage) != (a.storage == b.storage))
          return false;
      }
    }
    for (auto i : nonempty)
      if (!views[i].bytes || !views[i].base)
        return false;
    for (auto [i, j] : disjoint)
      if (overlaps(views[i].base, views[i].bytes, views[j].base, views[j].bytes))
        return false;
    for (size_t i = 0; i < spans.size(); ++i) {
      auto [slot, size] = spans[i];
      const auto &a = views[slot];
      if (!a.ptr || a.ptr < a.base || size > a.bytes || a.ptr - a.base > a.bytes - size)
        return false;
      for (size_t j = 0; j < i; ++j) {
        auto [other, length] = spans[j];
        if (overlaps(a.ptr, size, views[other].ptr, length))
          return false;
      }
    }
    return true;
  }
};

class Matcher {
  int device;
  py::set names;
  py::tuple streamKey = py::make_tuple("stream");
  std::vector<Rule> rules;

public:
  Matcher(int device, py::set names, py::list plans)
      : device(device), names(names) {
    for (auto plan : plans)
      rules.emplace_back(plan.cast<py::dict>());
  }

  bool run(py::tuple grid, py::tuple args, py::object stream, py::object kwargs) const {
    const Rule *hit = nullptr;
    try {
      for (const Rule &rule : rules) {
        if (rule.matches(grid, args, device) && sameOptions(rule.options, names, kwargs.ptr())) {
          if (hit)
            return false; // Never resolve ambiguous deployments by file order.
          hit = &rule;
        }
      }
    } catch (const c10::Error &) {
      return false;
    }
    if (!hit)
      return false;

    // No fallback after this point. Even a failed launch may have written data.
    PyObject *bound[MaxArgs + 1];
    size_t n = 0;
    for (auto pos : hit->order)
      bound[n++] = PyTuple_GET_ITEM(args.ptr(), pos);
    bound[n] = stream.ptr();
    PyObject *result = PyObject_Vectorcall(hit->launch.ptr(), bound, n, streamKey.ptr());
    if (!result)
      throw py::error_already_set();
    Py_DECREF(result);
    return true;
  }
};

} // namespace

PYBIND11_MODULE(_hcu_replay, module) {
  py::class_<Matcher>(module, "Matcher")
      .def(py::init<int, py::set, py::list>())
      .def("__call__", &Matcher::run);
}
