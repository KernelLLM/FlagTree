#include "third_party/hcu/lib/TritonHCUGPUTransforms/LayoutTuningBufferLinear.h"
#include <gtest/gtest.h>

namespace {
using layoutdp::buffer_linear::Model;
using I = int64_t;
using Basis = std::vector<I>;
using Key = std::tuple<bool, I, I, I, I, std::string, std::string, I,
                       std::string, Basis, I, I>;
using Mask = std::tuple<bool, I, I, I, I, Basis>;
struct Price {
  double issue, completion;
};
using Ordinary = std::map<Key, Price>;
using Masked = std::map<Mask, std::vector<Price>>;

Key full(I c, Basis basis = {}) {
  return {false,
          16,
          8,
          1,
          c,
          "full",
          basis.empty() ? "wave-major" : "address-basis",
          1,
          "all",
          basis,
          0,
          0};
}
Mask prefix(I lanes, bool store = false) {
  Basis offsets(128, -1);
  for (I l = 0; l < lanes; l++)
    offsets[l] = l * 4;
  return {store, 4, 2, 1, 1, offsets};
}
TEST(BufferLinear, BracketedResidentAndTail) {
  Model m;
  m.build(Ordinary{{full(1), {0, 200}}, {full(5), {100, 220}}}, Masked{});
  auto q = m.regular(full(2), 0);
  ASSERT_TRUE(q);
  EXPECT_STREQ(q->method, "resident-ctas");
  EXPECT_DOUBLE_EQ(q->issue, 25);
  EXPECT_DOUBLE_EQ(q->completion, 205);
  EXPECT_FALSE(m.regular(full(6), 0));
  EXPECT_FALSE(m.regular(full(2), 1));
  auto k = full(2);
  std::get<0>(k) = true;
  EXPECT_FALSE(m.regular(k, 0));
}
TEST(BufferLinear, SameFootprintDifferentLaneAndRegionMapping) {
  Model m;
  auto a =
      full(6, {16, 32, 64, 57344, 114688, 229376, 458752, 917504, 1835008});
  auto permuted =
      full(6, {57344, 114688, 229376, 16, 32, 64, 458752, 917504, 1835008});
  auto compact = full(6, {16, 32, 64, 4096, 8192, 16384, 32768, 65536, 131072});
  m.build(Ordinary{{a, {1212, 2449}}}, Masked{});
  EXPECT_FALSE(m.regular(full(6), 0));
  EXPECT_FALSE(m.regular(permuted, 0));
  EXPECT_FALSE(m.regular(compact, 0));
  auto q = m.regular(a, 0);
  ASSERT_TRUE(q);
  EXPECT_STREQ(q->method, "same-work");
}
TEST(BufferLinear, ActiveAndInactiveWavesHaveSeparateEndpoints) {
  Model m;
  m.build(Ordinary{}, Masked{{prefix(8), {{2, 100}, {1, 5}}},
                             {prefix(32), {{8, 220}, {4, 8}}}});
  auto a = m.masked(prefix(16), 0);
  auto b = m.masked(prefix(16), 1);
  ASSERT_TRUE(a);
  ASSERT_TRUE(b);
  EXPECT_STREQ(a->method, "active-slots");
  EXPECT_DOUBLE_EQ(a->issue, 4);
  EXPECT_DOUBLE_EQ(a->completion, 140);
  EXPECT_DOUBLE_EQ(b->issue, 2);
  EXPECT_DOUBLE_EQ(b->completion, 6);
  EXPECT_FALSE(m.masked(prefix(7), 0));
  EXPECT_FALSE(m.masked(prefix(34), 0));
  EXPECT_FALSE(m.masked(prefix(16, true), 0));
}
TEST(BufferLinear, MalformedAndUnsupportedGeometryFailsClosed) {
  Model m;
  m.build(Ordinary{{full(1), {1, 3}}}, Masked{{prefix(8), {{2, 100}, {1, 5}}}});
  auto k = full(1);
  std::get<5>(k) = "mixed";
  EXPECT_FALSE(m.regular(k, 0));
  EXPECT_FALSE(
      m.regular(full(1, {16, 32, 64, -128, 256, 512, 1024, 2048, 4096}), 0));
  EXPECT_FALSE(m.regular(full(1, {16, 32, 64}), 0));
  auto bad = prefix(8);
  std::get<5>(bad)[0] = 1;
  EXPECT_FALSE(m.masked(bad, 0));
  std::get<5>(bad).pop_back();
  EXPECT_FALSE(m.masked(bad, 0));
  EXPECT_FALSE(m.masked(prefix(8), -1));
}
TEST(BufferLinear, DifferentProfilesDoNotShareAnchors) {
  Model m;
  m.build(Ordinary{{full(1), {5, 6}}}, Masked{});
  ASSERT_TRUE(m.regular(full(1), 0));
  m.build(Ordinary{}, Masked{});
  EXPECT_FALSE(m.regular(full(1), 0));
}
Key splitPacket(I step) {
  return {false,
          16,
          1,
          1,
          1,
          "full",
          "address-basis",
          1,
          "all",
          Basis{16, 32, 64, step, 2 * step, 4 * step},
          0,
          0};
}
TEST(BufferLinear, InterpolatePacketWindowsOnlyWhenBracketed) {
  Model m;
  // One, two and four 4 KiB windows, all with eight separate 128 B runs.
  m.build(
      Ordinary{{splitPacket(512), {10, 100}}, {splitPacket(2048), {40, 160}}},
      Masked{});
  auto q = m.regular(splitPacket(1024), 0);
  ASSERT_TRUE(q);
  EXPECT_STREQ(q->method, "regions-4k");
  EXPECT_DOUBLE_EQ(q->issue, 20);
  EXPECT_DOUBLE_EQ(q->completion, 120);
  EXPECT_FALSE(m.regular(splitPacket(4096), 0));
  m.build(
      Ordinary{{splitPacket(4096), {10, 100}}, {splitPacket(65536), {40, 160}}},
      Masked{});
  EXPECT_FALSE(m.regular(splitPacket(16384), 0));
}
TEST(BufferLinear, DuplicateStoresAndUnprovedInactivePlansFailClosed) {
  Model m;
  auto dup = prefix(8, true);
  std::get<5>(dup)[2] = 0;
  m.build(Ordinary{},
          Masked{{dup, {{5, 10}, {2, 4}}}, {prefix(0), {{2, 3}, {2, 3}}}});
  EXPECT_FALSE(m.masked(dup, 0));
  EXPECT_FALSE(m.masked(prefix(0), 0));
}
TEST(BufferLinear, TraversalEquivalenceAndResidencyIdentity) {
  Model m;
  m.build(Ordinary{{full(1), {10, 20}}, {full(3), {30, 60}}}, Masked{});
  auto same = full(2);
  std::get<6>(same) = "packet-major";
  auto q = m.regular(same, 0);
  ASSERT_TRUE(q);
  EXPECT_DOUBLE_EQ(q->issue, 20);
  auto based = full(2, {16, 32, 64, 128, 256, 512, 1024, 2048, 4096});
  EXPECT_FALSE(m.regular(based, 0));
  auto lo = full(1, {16, 32, 64, 128, 256, 512, 1024, 2048, 4096});
  auto hi = full(3, {16, 32, 64, 128, 256, 512, 524288, 1048576, 2097152});
  m.build(Ordinary{{lo, {10, 20}}, {hi, {30, 60}}}, Masked{});
  EXPECT_FALSE(m.regular(based, 0));
}
TEST(BufferLinear, InactiveWavesKeepPhysicalPositions) {
  auto plan = [](I n) {
    Basis offsets(256, -1);
    for (I i = 0; i < n; ++i)
      offsets[i] = i * 4;
    return Mask{false, 4, 4, 1, 1, offsets};
  };
  Model m;
  m.build(Ordinary{},
          Masked{{plan(8), {{2, 100}, {1, 10}, {3, 30}, {5, 50}}},
                 {plan(24), {{6, 120}, {3, 20}, {7, 40}, {9, 60}}}});
  for (int wave = 1; wave <= 3; ++wave) {
    auto q = m.masked(plan(16), wave);
    ASSERT_TRUE(q);
    EXPECT_DOUBLE_EQ(q->issue, (std::array<double, 4>{0, 2, 5, 7})[wave]);
    EXPECT_DOUBLE_EQ(q->completion, 20 * wave - 5);
    EXPECT_STREQ(q->method, "active-slots");
  }
}


// The packet occupies one 4 KiB window for both population sizes, with
// one line per active lane. Check interpolation in two independent axes.
Mask sparse(I active, I c, I stride = 128) {
  Basis v(128, -1);
  for (I i = 0; i < active; ++i)
    v[i] = i * stride;
  return {false, 4, 2, 1, c, v};
}
TEST(BufferWorkload, BilinearOnResidentAndLocalWork) {
  Masked prices;
  for (I c : {1, 3})
    for (I n : {4, 8}) {
      double issue = 3 * n + c * n;
      prices[sparse(n, c)] = {{issue, issue + 100 + c}, {2., 10.}};
    }
  Model model;
  model.build(Ordinary{}, prices);
  auto key = sparse(6, 2);
  EXPECT_FALSE(model.masked(key, 0));
  auto q = model.workloadMasked(key, 0);
  ASSERT_TRUE(q);
  EXPECT_STREQ(q->method, "workload-linear-bounded");
  EXPECT_DOUBLE_EQ(q->issue, 30);
  EXPECT_DOUBLE_EQ(q->completion, 132);
  auto idle = model.workloadMasked(key, 1);
  ASSERT_TRUE(idle);
  EXPECT_DOUBLE_EQ(idle->issue, 2);
  EXPECT_DOUBLE_EQ(idle->completion, 10);
  EXPECT_FALSE(model.workloadMasked(key, 2));
}
TEST(BufferWorkload, BoundsAndPhysicalWavePosition) {
  Model model;
  model.build(Ordinary{}, Masked{{sparse(4, 2), {{4., 21.}, {8., 25.}}}});
  auto edge = model.workloadMasked(sparse(8, 4), 0);
  ASSERT_TRUE(edge);
  EXPECT_STREQ(edge->method, "workload-boundary");
  EXPECT_DOUBLE_EQ(edge->issue, 4);
  EXPECT_DOUBLE_EQ(edge->completion, 21);
  auto swap = sparse(4, 2);
  auto &offsets = std::get<5>(swap);
  std::rotate(offsets.begin(), offsets.begin() + 64, offsets.end());
  EXPECT_FALSE(model.workloadMasked(swap, 0));
  EXPECT_FALSE(model.workloadMasked(swap, 1));
  EXPECT_FALSE(model.workloadMasked(sparse(0, 1), 0));
}
TEST(BufferWorkload, RejectCrossPageDensityOutliersInBothDirections) {
  Model m;
  auto a = sparse(8, 1);
  auto b = sparse(8, 1, 4096);
  for (auto &k : {a, b}) {
    m.build(Ordinary{}, Masked{{k, {{6., 44.}, {8., 25.}}}});
    for (I i : {0, 1}) {
      EXPECT_TRUE(m.workloadMasked(k, i));
      EXPECT_FALSE(m.workloadMasked(k == a ? b : a, i));
    }
  }
}
TEST(BufferWorkload, RepeatedLoadsOnlyAndNoUnpricedScope) {
  Model m;
  Mask repeated = sparse(12, 1, 0);
  Mask store = repeated;
  std::get<0>(store) = true;
  m.build(Ordinary{}, Masked{{repeated, {{3., 30.}, {8., 38.}}},
                             {store, {{6., 77.}, {7., 88.}}}});
  auto price = m.workloadMasked(repeated, 0);
  ASSERT_TRUE(price);
  EXPECT_STREQ(price->method, "workload-same");
  EXPECT_DOUBLE_EQ(price->issue, 3);
  EXPECT_FALSE(m.workloadMasked(store, 0));
  EXPECT_FALSE(m.workloadRegular(full(1), 0));
}
TEST(BufferWorkload, MalformedPricesCannotBecomeAnchors) {
  Model m;
  m.build(Ordinary{{full(1), {50., 20.}}}, Masked{});
  EXPECT_FALSE(m.workloadRegular(full(3), 0));
  m.build(Ordinary{{full(1), {20., 50.}}}, Masked{});
  auto q = m.workloadRegular(full(3), 0);
  ASSERT_TRUE(q);
  EXPECT_DOUBLE_EQ(q->issue, 20);
  EXPECT_DOUBLE_EQ(q->completion, 50);
  EXPECT_FALSE(m.workloadRegular(full(3), 1));
}
} // namespace
