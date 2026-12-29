// Independently validated, phase-specific row-spacing service curves.
// No dependency on the scheduler or historical workload boundary model.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace layoutdp::buffer_row_calibration {

using Int = int64_t;
// Direction, lane bytes, packets, waves, residents, relative base phase,
// ordered contiguous lane bits, ordered remaining lane/wave/packet multipliers.
using Family = std::tuple<bool, Int, Int, Int, Int, Int, std::vector<Int>, std::vector<Int>>;

struct Shape {
  Family family;
  Int pitch;
  std::vector<Int> windows;
};

inline int bits(Int n) {
  int count = 0;
  for (; n > 1; n >>= 1)
    ++count;
  return count;
}

inline std::vector<Int> expand(const std::vector<Int> &basis) {
  std::vector<Int> result{0};
  for (auto delta : basis) {
    size_t count = result.size();
    for (size_t index = 0; index < count; ++index)
      result.push_back(result[index] + delta);
  }
  return result;
}

// Reference window counts per ordered packet, per wave union and per CTA
// union at the three independently assayed allocation phases. These describe
// relative address geometry, not real hardware transactions or performance.
inline std::vector<Int> windowSignature(Int rowBytes,
    const std::vector<Int> &rows, const std::vector<Int> &waves,
    const std::vector<Int> &packets, Int origin) {
  std::vector<Int> result;
  for (Int phase : {0, 16, 64})
    for (Int width : {128, 4096, 65536}) {
      std::set<Int> ctaWindows;
      for (auto wave : waves) {
        std::set<Int> waveWindows;
        for (auto packet : packets) {
          std::set<Int> packetWindows;
          for (auto row : rows) {
            Int start = origin + phase + wave + packet + row;
            Int first = start / width;
            Int last = (start + rowBytes - 1) / width;
            for (auto window = first; window <= last; ++window)
              packetWindows.insert(window);
          }
          result.push_back(packetWindows.size());
          waveWindows.insert(packetWindows.begin(), packetWindows.end());
        }
        result.push_back(waveWindows.size());
        ctaWindows.insert(waveWindows.begin(), waveWindows.end());
      }
      result.push_back(ctaWindows.size());
    }
  return result;
}

// The typed relative basis itself defines the row. A contiguous row may
// occupy any lane-bit positions; retaining those positions distinguishes
// different physical lane permutations and their octet/coalescing regimes.
// A metadata-only description supports cheap family matching before expanding
// the full geometry. Only the complete description has a window certificate
// and can be passed to Curve::quote.
template <class Key> std::optional<Shape> describe(const Key &key,
                                                  bool withWindows = true) {
  const auto &[store, b, p, w, c, mask, order, stripe, role, basis, origin,
               prefixColumns] = key;
  if (b < 1 || b > 16 || (b & (b - 1)) ||
      w < 1 || w > 8 || (w & (w - 1)) ||
      p < 1 || p > 128 || (p & (p - 1)) ||
      c < 1 || c > 32 || mask != "full" || order != "address-basis" ||
      stripe != 1 || role != "all" || prefixColumns ||
      origin < 0 || origin >= 16 || origin % b ||
      basis.size() != size_t(6 + bits(w) + bits(p)))
    return std::nullopt;
  if (std::any_of(basis.begin(), basis.end(), [&](Int delta) {
        return delta < 0 || delta % b || delta >= (Int{1} << 31);
      }))
    return std::nullopt;
  std::vector<Int> rowBits, otherLane, waveBasis, packetBasis;
  unsigned used = 0;
  for (unsigned bit = 0; bit < 6; ++bit) {
    Int delta = b << bit;
    auto end = basis.begin() + 6;
    auto pos = std::find(basis.begin(), end, delta);
    if (pos == end)
      break;
    if (std::find(std::next(pos), end, delta) != end)
      return std::nullopt; // ambiguous row ownership
    Int index = pos - basis.begin();
    used |= 1u << index;
    rowBits.push_back(index);
  }
  // A lane-wise element with no contiguous row cannot use this model.
  if (rowBits.empty())
    return std::nullopt;
  for (unsigned bit = 0; bit < 6; ++bit)
    if (!(used & (1u << bit)))
      otherLane.push_back(basis[bit]);
  auto waveBegin = basis.begin() + 6;
  auto packetBegin = waveBegin + bits(w);
  waveBasis.assign(waveBegin, packetBegin);
  packetBasis.assign(packetBegin, basis.end());
  std::vector<Int> outer = otherLane;
  outer.insert(outer.end(), waveBasis.begin(), waveBasis.end());
  outer.insert(outer.end(), packetBasis.begin(), packetBasis.end());
  Int pitch = std::numeric_limits<Int>::max();
  for (auto step : outer)
    if (step > 0)
      pitch = std::min(pitch, step);
  Int rowBytes = b << rowBits.size();
  if (pitch == std::numeric_limits<Int>::max() || pitch < rowBytes)
    return std::nullopt;
  std::vector<Int> multipliers;
  for (auto step : outer) {
    if (step % pitch)
      return std::nullopt;
    multipliers.push_back(step / pitch);
  }
  Family family{store, b, p, w, c, origin, std::move(rowBits), std::move(multipliers)};
  if (!withWindows)
    return Shape{std::move(family), pitch, {}};
  auto offsets = expand(otherLane);
  auto waves = expand(waveBasis);
  auto packets = expand(packetBasis);
  // Integral disjoint rows do not alias unless their normalized origins
  // coincide. Reads may repeat, but their complete ordered alias topology is
  // then part of the family and cannot change during interpolation.
  if (store) {
    std::set<Int> owners;
    for (auto wave : waves)
      for (auto packet : packets)
        for (auto lane : offsets)
          if (!owners.insert(wave + packet + lane).second)
            return std::nullopt;
  }
  return Shape{std::move(family), pitch,
               windowSignature(rowBytes, offsets, waves, packets, origin)};
}

struct Validation {
  std::string source;
  Int samples = 0;
  Int independentRuns = 0;
  Int heldoutPitches = 0;
  double issueWape = 0;
  double issueP90 = 0;
  double completionWape = 0;
  double completionP90 = 0;
};

struct Quote {
  double issue, completion;
  Int pitch, lowerPitch, upperPitch;
  double lowerIssue, lowerRemaining, upperIssue, upperRemaining;
  Int supportingValidationShapes;
};

class Curve {
  struct Knot {
    double issue, remaining;
    std::vector<Int> windows;
  };
  std::optional<Family> family_;
  std::map<Int, Knot> anchors;
  // Independently validated geometry signatures, never heldout target times.
  std::map<Int, std::vector<Int>> heldoutWindows;
public:
  Validation validation;
  const std::optional<Family> &family() const { return family_; }

  bool addAnchor(const Shape &shape, double issue, double completion) {
    if (!std::isfinite(issue) || !std::isfinite(completion) || issue <= 0 ||
        completion <= issue || (family_ && *family_ != shape.family))
      return false;
    if (!family_)
      family_ = shape.family;
    return anchors.emplace(shape.pitch, Knot{issue, completion - issue, shape.windows}).second;
  }

  bool addValidationShape(const Shape &shape) {
    if (!family_ || *family_ != shape.family || anchors.size() < 3 ||
        anchors.count(shape.pitch) || shape.pitch <= anchors.begin()->first ||
        shape.pitch >= anchors.rbegin()->first)
      return false;
    return heldoutWindows.emplace(shape.pitch, shape.windows).second;
  }

  bool valid() const {
    return anchors.size() >= 3 &&
           heldoutWindows.size() == size_t(validation.heldoutPitches) &&
           validation.heldoutPitches >= 3 && validation.independentRuns >= 2 &&
           validation.samples >= validation.heldoutPitches * validation.independentRuns * 3;
  }

  std::optional<Quote> quote(const Shape &shape) const {
    if (!valid() || !family_ || *family_ != shape.family || shape.windows.empty())
      return std::nullopt;
    auto upper = anchors.lower_bound(shape.pitch);
    if (upper == anchors.begin() || upper == anchors.end() || upper->first == shape.pitch)
      return std::nullopt; // exact price, outside range or missing neighbor
    auto lower = std::prev(upper);
    const auto &a = lower->second;
    const auto &b = upper->second;
    // Enclose the query in observed local *geometry*, never extrapolate a
    // price across a new page regime. Training knots carry time; only
    // heldout shapes from this same pitch interval extend the geometry
    // certificate. The window envelope is not a hardware time bound.
    if (shape.windows.size() != a.windows.size() || a.windows.size() != b.windows.size())
      return std::nullopt;
    auto minimum = a.windows, maximum = a.windows;
    auto include = [&](const std::vector<Int> &windows) {
      if (windows.size() != minimum.size())
        return false;
      for (size_t i = 0; i < windows.size(); ++i) {
        minimum[i] = std::min(minimum[i], windows[i]);
        maximum[i] = std::max(maximum[i], windows[i]);
      }
      return true;
    };
    if (!include(b.windows))
      return std::nullopt;
    Int heldout = 0;
    for (auto it = heldoutWindows.upper_bound(lower->first);
         it != heldoutWindows.end() && it->first < upper->first; ++it) {
      if (!include(it->second))
        return std::nullopt;
      ++heldout;
    }
    if (!heldout)
      return std::nullopt;
    for (size_t i = 0; i < shape.windows.size(); ++i)
      if (shape.windows[i] < minimum[i] || shape.windows[i] > maximum[i])
        return std::nullopt;

    double f = double(shape.pitch - lower->first) / double(upper->first - lower->first);
    double issue = (1 - f) * a.issue + f * b.issue;
    double tail = (1 - f) * a.remaining + f * b.remaining;
    if (!std::isfinite(issue + tail) || issue <= 0 || tail <= 0 ||
        issue + tail <= issue)
      return std::nullopt;
    return Quote{issue, issue + tail, shape.pitch, lower->first, upper->first,
                 a.issue, a.remaining, b.issue, b.remaining, heldout};
  }
};

} // namespace layoutdp::buffer_row_calibration
