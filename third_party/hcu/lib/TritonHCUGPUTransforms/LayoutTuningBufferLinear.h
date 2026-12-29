// Piecewise linear Buffer service prices from the active hardware profile.
// This file has no scheduler dependencies. Both endpoints describe a physical
// wave batch. Device bandwidth and resource scheduling stay with the caller.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace layoutdp::buffer_linear {

struct Quote {
  double issue;
  double completion;
  const char *method;
};

class Model {
  using Int = int64_t;
  // Direction, bytes per lane, waves, packets. Never interpolate across them.
  using Scope = std::tuple<bool, Int, Int, Int>;
  struct Work {
    Int active = 0, distinct = 0, packets = 0;
    Int lines = 0, runs = 0, small = 0, large = 0, groups = 0;
    bool operator==(const Work &x) const {
      return active == x.active && distinct == x.distinct &&
             packets == x.packets && lines == x.lines && runs == x.runs &&
             small == x.small && large == x.large && groups == x.groups;
    }
  };
  struct Shape {
    Scope scope;
    Int residents;
    Work total;
    std::array<Int, 8> lanes{};
    Int unique = 0;
    // A common lane stride is meaningful only for non-replicated,
    // monotonically addressed active lanes in each packet.
    Int stride = 0;
    // Equal packet totals do not establish equal pressure as residency
    // changes. Preserve the complete layout for resident-CTA differences.
    enum Source { Static, Template, Basis } source = Static;
    std::string order, mask;
    std::vector<Int> identity;
  };
  struct Point {
    double issue, remaining;
  };
  struct Anchor {
    Shape shape;
    Int lanes;
    Int physicalWave; // -1 for a shared all-wave endpoint.
    Point time;
  };
  // Profiles own their anchors. Expand only scopes that actually miss a price.
  struct Bucket {
    std::vector<std::function<void(std::vector<Anchor> &)>> sources;
    mutable std::once_flag once;
    mutable std::vector<Anchor> values;
    const std::vector<Anchor> &get() const {
      std::call_once(once, [this] {
        for (const auto &f : sources)
          f(values);
      });
      return values;
    }
  };
  std::map<Scope, Bucket> anchors;

  static bool valid(const Scope &scope, Int c) {
    auto [store, b, w, p] = scope;
    return b > 0 && b <= 16 && !(b & (b - 1)) && w > 0 && w <= 8 &&
           !(w & (w - 1)) && p > 0 && p <= 128 && c > 0 && c <= 32;
  }
  static int bits(Int x) {
    int n = 0;
    for (; x > 1; x >>= 1)
      ++n;
    return n;
  }
  static Int offset(Int i, const std::vector<Int> &basis, int start) {
    Int value = 0;
    for (; i; i >>= 1, ++start)
      if (i & 1)
        value += basis[start];
    return value;
  }

  // Inactive offsets are -1. R and the two larger windows describe relative
  // geometry at a common aligned reference phase, not hardware transactions.
  template <class Address>
  static std::optional<Shape> measure(Scope scope, Int c, Address address) {
    if (!valid(scope, c))
      return {};
    const auto [store, b, w, p] = scope;
    Shape s{};
    s.scope = scope;
    s.residents = c;
    auto &x = s.total;
    std::vector<Int> all;
    all.reserve(w * p * 64);
    for (int v = 0; v < w; ++v)
      for (int j = 0; j < p; ++j) {
        std::array<Int, 64> a{};
        Int n = 0, last = -1, lastLane = -1, used = 0;
        std::array<Int, 8> lines{};
        for (int l = 0; l < 64; ++l) {
          if (!(l % 8))
            used = 0;
          Int u = address(v, j, l);
          if (u == -1)
            continue;
          if (u < 0 || u % b || u >= (Int(1) << 40))
            return {};
          if (last >= 0) {
            Int d = u - last;
            Int step =
                d > 0 && d % (l - lastLane) == 0 ? d / (l - lastLane) : -1;
            if (!s.stride)
              s.stride = step;
            if (s.stride != step)
              s.stride = -1;
          }
          last = u;
          lastLane = l;
          if (std::find(lines.begin(), lines.begin() + used, u / 128) ==
              lines.begin() + used) {
            lines[used++] = u / 128;
            ++x.groups;
          }
          a[n++] = u;
          all.push_back(u);
        }
        if (!n)
          continue;
        s.lanes[v] += n;
        ++x.packets;
        x.active += n;
        std::sort(a.begin(), a.begin() + n);
        for (Int k = 0; k < n; ++k) {
          if (k && a[k] == a[k - 1])
            continue;
          ++x.distinct;
          x.runs += (!k || a[k] - a[k - 1] != b);
          x.lines += (!k || a[k] / 128 != a[k - 1] / 128);
          x.small += (!k || a[k] / 4096 != a[k - 1] / 4096);
          x.large += (!k || a[k] / 65536 != a[k - 1] / 65536);
        }
      }
    std::sort(all.begin(), all.end());
    s.unique = std::unique(all.begin(), all.end()) - all.begin();
    if (store && s.unique != x.active)
      return {};
    return s;
  }

  template <class Key>
  static std::optional<Shape> regularShape(const Key &key) {
    const auto &[store, b, p, w, c, mask, order, stripe, role, basis, phase,
                 columns] = key;
    Scope scope{store, b, w, p};
    if (!valid(scope, c) || (p & (p - 1)) || columns ||
        (stripe != 1 && stripe != 2 && stripe != 4) || p % stripe ||
        phase < 0 || phase >= 16 || phase % b || role != "all" ||
        (mask != "full" && mask != "prefix32" && mask != "alternating32" &&
         mask != "alternate-packets" && mask != "zero"))
      return {};
    bool based = order == "address-basis";
    if (based) {
      if (stripe != 1 || mask != "full" ||
          basis.size() != size_t(6 + bits(w) + bits(p)))
        return {};
      // Signed increments require independently measured endpoints.
      for (Int d : basis)
        if (d < 0 || d >= (Int(1) << 31) || d % b)
          return {};
    } else if ((order != "wave-major" && order != "packet-major") ||
               !basis.empty() || phase)
      return {};
    auto s = measure(scope, c, [&](Int v, Int j, Int l) -> Int {
      if (mask == "zero" || (mask == "prefix32" && l >= 32) ||
          (mask == "alternating32" && (l & 1)) ||
          (mask == "alternate-packets" && (j & 1)))
        return -1;
      if (based)
        return phase + offset(l, basis, 0) + offset(v, basis, 6) +
               offset(j, basis, 6 + bits(w));
      Int cell = order == "wave-major" ? v * (p / stripe) + j / stripe
                                       : j / stripe * w + v;
      return (cell * 64 * stripe + l * stripe + j % stripe) * b;
    });
    if (s) {
      s->source = based ? Shape::Basis : Shape::Template;
      s->mask = mask;
      // A single wave or a single stripe group has the same physical
      // offsets in both traversal orders, including an "either" lookup.
      s->order = !based && (w == 1 || p == stripe) ? "wave-major" : order;
      s->identity = basis;
      s->identity.push_back(phase);
      s->identity.push_back(stripe);
    }
    return s;
  }
  template <class Key> static std::optional<Shape> maskedShape(const Key &key) {
    const auto &[store, b, w, p, c, offsets] = key;
    Scope scope{store, b, w, p};
    if (!valid(scope, c) || offsets.size() != size_t(w * p * 64))
      return {};
    auto s = measure(scope, c, [&](Int v, Int j, Int l) {
      return offsets[(v * p + j) * 64 + l];
    });
    if (s)
      s->identity = offsets;
    return s;
  }

  static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return (v[(v.size() - 1) / 2] + v[v.size() / 2]) * 0.5;
  }
  // Work is priced only between two measured knots. One component is
  // issue duration, the other is the nonnegative time remaining after issue.
  struct Curve {
    Int lo = -1, hi = -1;
    std::vector<Point> left, right;
    void add(Int x, Int target, Point value) {
      if (x <= target && x >= lo) {
        if (x != lo) {
          lo = x;
          left.clear();
        }
        left.push_back(value);
      }
      if (x >= target && (hi < 0 || x <= hi)) {
        if (x != hi) {
          hi = x;
          right.clear();
        }
        right.push_back(value);
      }
    }
    static Point knot(const std::vector<Point> &points) {
      std::vector<double> u, v;
      for (auto p : points) {
        u.push_back(p.issue);
        v.push_back(p.remaining);
      }
      return {median(u), median(v)};
    }
    std::optional<Quote> at(Int x, const char *method) const {
      if (left.empty() || right.empty())
        return {};
      Point l = knot(left), r = knot(right);
      double t = lo == hi ? 0. : double(x - lo) / (hi - lo);
      double issue = (1 - t) * l.issue + t * r.issue;
      double tail = (1 - t) * l.remaining + t * r.remaining;
      if (!std::isfinite(issue + tail) || issue < 0 || tail < 0 ||
          !(issue + tail > 0))
        return {};
      return Quote{issue, issue + tail, lo == hi ? "same-work" : method};
    }
  };
  static int state(Int lanes, Int p) {
    return lanes == 0 ? 0 : (lanes == 64 * p ? 2 : 1);
  }
  std::optional<Quote> estimate(const Shape &s, Int wave) const {
    const auto [store, b, w, p] = s.scope;
    auto it = anchors.find(s.scope);
    if (it == anchors.end() || wave < 0 || wave >= w || !s.total.active)
      return {};
    const auto &x = s.total;
    Int a = s.lanes[wave];
    // 128 B lines and 64 KiB windows are matching constraints. No
    // independent, stable slopes were established for either of them.
    Curve resident, active, small;
    for (const auto &r : it->second.get()) {
      const auto &y = r.shape.total;
      // Inactive and active waves have different issue retirement positions.
      // A role-shared price may cover any wave; a physical sample may not.
      if (r.physicalWave >= 0 &&
          (wave != r.physicalWave || s.source != Shape::Static))
        continue;
      if (state(a, p) != state(r.lanes, p))
        continue;
      if (s.residents != r.shape.residents &&
          (s.source != r.shape.source || s.mask != r.shape.mask ||
           s.order != r.shape.order || s.identity != r.shape.identity))
        continue;
      // Do not pool matching statistics from different calibration formats
      // when transferring a single measured endpoint.
      if (x == y && s.source != r.shape.source)
        continue;
      if (x == y && s.unique == r.shape.unique && a == r.lanes &&
          s.stride == r.shape.stride && s.lanes == r.shape.lanes)
        resident.add(r.shape.residents, s.residents, r.time);
      if (r.shape.residents != s.residents || !y.active)
        continue;
      // Same positive lane stride and no aliasing. Keep other waves fixed
      // for a partially active wave. A masked wave still has a service price.
      if (s.stride > 0 && s.stride == r.shape.stride && s.unique == x.active &&
          r.shape.unique == y.active &&
          (state(a, p) != 1 || x.active - a == y.active - r.lanes) &&
          (x.active != y.active ||
           (x == y && a == r.lanes && s.lanes == r.shape.lanes))) {
        active.add(y.active, x.active, r.time);
      }
      if (s.lanes != r.shape.lanes || a != r.lanes ||
          x.distinct != y.distinct || s.unique != r.shape.unique ||
          x.packets != y.packets || x.runs != y.runs || x.groups != y.groups ||
          s.stride != r.shape.stride)
        continue;
      if (x.lines == y.lines && x.large == y.large)
        small.add(y.small, x.small, r.time);
    }
    if (auto q = resident.at(s.residents, "resident-ctas"))
      return q;
    if (auto q = small.at(x.small, "regions-4k"))
      return q;
    return active.at(x.active, "active-slots");
  }

  // A sparse, piecewise multilinear service model. Each coordinate is a count
  // available before scheduling. Do not add a second device-bandwidth term.
  // The order fixes which contrasts are identifiable on a sparse grid:
  // address dispersion before residency, then packet and lane work,
  // and reuse within/across packets. Ratios use fixed point (64 per unit).
  using Counts = std::array<Int, 15>;
  static Counts counts(const Shape &s, Int local) {
    const auto &x = s.total;
    const Int packets = std::max<Int>(1, x.packets);
    return {64 * x.small / packets,
            64 * x.large / packets,
            64 * x.lines / std::max<Int>(1, x.distinct),
            s.residents,
            x.packets,
            local,
            x.active - local,
            x.lines,
            x.small,
            x.large,
            x.groups,
            x.runs,
            x.active - x.distinct,
            x.distinct - s.unique,
            std::max<Int>(s.stride, 0)};
  }
  struct Sample {
    Counts work;
    Point time;
  };
  struct Estimate {
    Point time;
    bool interpolated, boundary;
  };
  // Evaluate the remaining coordinates on both enclosing slices before
  // charging their difference. A singleton/outside range is held at the
  // measured boundary. Never continue a slope outside its support.
  static Estimate price(std::vector<Sample> &rows, size_t begin, size_t end,
                        const Counts &work, size_t axis) {
    bool boundary = false;
    for (; axis < work.size(); ++axis) {
      const Int x = work[axis];
      Int lo = -1, hi = -1;
      for (size_t j = begin; j < end; ++j) {
        Int v = rows[j].work[axis];
        if (v <= x && v > lo)
          lo = v;
        if (v >= x && (hi < 0 || v < hi))
          hi = v;
      }
      if (lo < 0 || hi < 0) {
        boundary = true;
        lo = hi = std::max(lo, hi);
      }
      auto select = [&](size_t first, Int value) {
        size_t last = first;
        for (size_t j = first; j < end; ++j)
          if (rows[j].work[axis] == value)
            std::swap(rows[j], rows[last++]);
        return last;
      };
      size_t mid = select(begin, lo);
      if (lo == hi) {
        end = mid;
        continue;
      }
      size_t last = select(mid, hi);
      Estimate l = price(rows, begin, mid, work, axis + 1);
      Estimate h = price(rows, mid, last, work, axis + 1);
      double f = double(x - lo) / (hi - lo);
      return {{(1 - f) * l.time.issue + f * h.time.issue,
               (1 - f) * l.time.remaining + f * h.time.remaining},
              true,
              boundary || l.boundary || h.boundary};
    }
    if (end == begin + 1)
      return {rows[begin].time, false, boundary};
    std::vector<double> issue, tail;
    for (size_t j = begin; j < end; ++j) {
      issue.push_back(rows[j].time.issue);
      tail.push_back(rows[j].time.remaining);
    }
    return {{median(issue), median(tail)}, false, boundary};
  }

  std::optional<Quote> workload(const Shape &s, Int wave) const {
    auto it = anchors.find(s.scope);
    if (it == anchors.end() || wave < 0 || wave >= std::get<2>(s.scope) ||
        !s.total.active)
      return {};
    const Int local = s.lanes[wave];
    std::vector<Sample> physical, shared;
    for (const auto &a : it->second.get()) {
      if (a.physicalWave >= 0 &&
          (s.source != Shape::Static || a.physicalWave != wave))
        continue;
      if ((a.lanes == 0) != (local == 0) ||
          !std::isfinite(a.time.issue + a.time.remaining) || a.time.issue < 0 ||
          a.time.remaining < 0 || !(a.time.issue + a.time.remaining > 0))
        continue;
      // A sparse grid can have only contiguous calibrations for a
      // page-scattered request (or the reverse). Holding the first/last
      // point across that transition can be wrong by orders of magnitude.
      // Require overlapping page density within one doubling, using
      // integer cross products. An all-zero template has no address axis.
      if (a.shape.total.packets) {
        const auto &x = s.total, &y = a.shape.total;
        auto comparable = [&](Int l, Int r) {
          Int u = l * y.packets, v = r * x.packets;
          return std::max(u, v) <= 2 * std::min(u, v);
        };
        if (!comparable(x.small, y.small) || !comparable(x.large, y.large))
          continue;
      }
      // A role-shared 'zero' template is a last-resort retirement
      // endpoint, never evidence for a particular physical wave position.
      auto &v = a.physicalWave < 0 ? shared : physical;
      v.push_back({counts(a.shape, a.lanes), a.time});
    }
    auto &v = physical.empty() ? shared : physical;
    if (v.empty())
      return {};
    auto p = price(v, 0, v.size(), counts(s, local), 0);
    const bool edge =
        p.boundary || (s.source == Shape::Static && physical.empty());
    const char *method =
        p.interpolated ? (edge ? "workload-linear-bounded" : "workload-linear")
                       : (edge ? "workload-boundary" : "workload-same");
    double t = p.time.issue + p.time.remaining;
    if (!std::isfinite(t) || !(t > 0))
      return {};
    return Quote{p.time.issue, t, method};
  }

public:
  // These are fallback-only entry points. The caller owns the measured
  // lookup and strict interpolation, and records provenance per wave.
  template <class Key>
  std::optional<Quote> workloadRegular(const Key &key, Int wave) const {
    auto s = regularShape(key);
    return s ? workload(*s, wave) : std::nullopt;
  }
  template <class Key>
  std::optional<Quote> workloadMasked(const Key &key, Int wave) const {
    auto s = maskedShape(key);
    return s ? workload(*s, wave) : std::nullopt;
  }

  template <class RegularMap, class StaticMap>
  void build(const RegularMap &regularPrices, const StaticMap &staticPrices) {
    anchors.clear();
    for (const auto &item : regularPrices) {
      const auto &key = item.first;
      Scope scope{std::get<0>(key), std::get<1>(key), std::get<3>(key),
                  std::get<2>(key)};
      anchors[scope].sources.emplace_back(
          [key, price = item.second](std::vector<Anchor> &dest) {
            if (auto s = regularShape(key))
              dest.push_back({*s,
                              s->lanes[0],
                              -1,
                              {price.issue, price.completion - price.issue}});
          });
    }
    for (const auto &item : staticPrices) {
      const auto &key = item.first;
      Scope scope{std::get<0>(key), std::get<1>(key), std::get<2>(key),
                  std::get<3>(key)};
      anchors[scope].sources.emplace_back(
          [key, prices = item.second](std::vector<Anchor> &dest) {
            if (auto s = maskedShape(key)) {
              if (prices.size() != size_t(std::get<2>(s->scope)))
                return;
              for (size_t w = 0; w < prices.size(); ++w) {
                const auto &price = prices[w];
                dest.push_back({*s,
                                s->lanes[w],
                                Int(w),
                                {price.issue, price.completion - price.issue}});
              }
            }
          });
    }
  }
  template <class Key>
  std::optional<Quote> regular(const Key &key, Int wave) const {
    auto s = regularShape(key);
    return s ? estimate(*s, wave) : std::nullopt;
  }
  template <class Key>
  std::optional<Quote> masked(const Key &key, Int wave) const {
    auto s = maskedShape(key);
    return s ? estimate(*s, wave) : std::nullopt;
  }
};
} // namespace layoutdp::buffer_linear
