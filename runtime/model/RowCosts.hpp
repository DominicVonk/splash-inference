#pragma once

#include "model/StepCosts.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace splash::model {

// A depth is tested only when its prefix survived. A rejection at the
// first token says nothing about the second and third tokens.
template <uint32_t Depths> class DraftAcceptance final {
public:
  DraftAcceptance() {
    // Two prior trials at 75% decay along with later observations.
    trials_.fill(2.0);
    kept_.fill(1.5);
  }

  void observe(uint32_t drafted, uint32_t accepted) {
    for (uint32_t j = 0; j < drafted && j <= accepted; ++j) {
      trials_[j] = 0.85 * trials_[j] + 1.0;
      kept_[j] = 0.85 * kept_[j] + (j < accepted);
    }
  }

  [[nodiscard]] double conditional(uint32_t j) const { return kept_[j] / trials_[j]; }

private:
  std::array<double, Depths> trials_, kept_;
};

// A cycle pays for one anchor per lane and a prefix of at most one chain
// per lane. The longest MTP prefix sets the number of sequential passes.
template <uint32_t MaxLanes> class RowCosts final {
public:
  static constexpr uint32_t kBlockRows = StepCosts::kNarrowCap;
  static constexpr uint32_t kDepths = 4; // Direct or copy-only, then one to three predictor passes.
  static constexpr uint32_t kExploreCycles = 16;

  struct Chain {
    uint32_t count = 0;
    double survival = 1.0;
    std::array<double, kBlockRows> expected{};

    void append(double conditional) {
      survival *= conditional;
      expected[count + 1] = expected[count] + survival;
      ++count;
    }
  };
  struct Options {
    Chain draft, lookup;
  };
  struct Pick {
    uint32_t depth = 0;
    bool lookup = false;
  };
  struct Plan {
    std::array<Pick, MaxLanes> picks{};
    uint32_t rows = 0;
    uint32_t maxDepth = 0;
    double milliseconds = 0.0;
  };

  explicit RowCosts(uint32_t lanes, bool externalDraft = false)
      : widths_(lanes), lines_(kDepths, CostLine(lanes, kClasses)), externalDraft_(externalDraft) {}

  // A lane can offer both a copied chain and a draft. Sorting individual
  // tokens could splice them together. For each row count and predictor
  // depth keep the best whole prefixes. Descending row order means each
  // lane contributes once; depth zero keeps its anchor.
  [[nodiscard]] Plan choose(std::span<const Options> lanes, uint32_t capacity, bool constrained,
                            double boundMilliseconds = std::numeric_limits<double>::infinity()) {
    if (lanes.empty()) return {};
    const auto n = static_cast<uint32_t>(lanes.size());
    auto &width = widths_[n - 1];
    const bool bounded = std::isfinite(boundMilliseconds);
    const bool explore = !bounded && ++width.cycles % kExploreCycles == 0;
    // One MTP lane has just one row count per depth. Price each prefix
    // promptly, then revisit the full chain to keep testing deeper drafts.
    if (n == 1 && !bounded && !externalDraft_ && !lanes[0].lookup.count) {
      for (uint32_t k = lanes[0].draft.count; k > 0; --k) {
        const auto &entry = width.costs[constrained][k][k + 1];
        if (k + 1 > capacity || (!explore && entry.samples)) continue;
        Plan probe{.rows = k + 1, .maxDepth = k, .milliseconds = entry.ms};
        probe.picks[0].depth = k;
        return probe;
      }
    }
    // Measure the anchors themselves before extrapolating back from drafts.
    // A waiting prompt or an available copy chain takes precedence.
    if (!bounded && n >= 4 && !width.costs[constrained][0][n].samples &&
        std::ranges::none_of(lanes, [](const Options &lane) { return lane.lookup.count; }))
      return {.rows = n};

    const uint32_t limit = std::min(capacity, n * kBlockRows);
    struct State {
      double tokens = 0.0;
      std::array<Pick, MaxLanes> picks{};
    };
    std::array<std::array<State, kDepths>, MaxLanes * kBlockRows + 1> best{};
    best[n][0].tokens = n;
    uint32_t most = n;
    for (uint32_t i = 0; i < n; ++i) {
      for (uint32_t rows = most; rows >= n; --rows) {
        for (uint32_t depth = 0; depth < kDepths; ++depth) {
          const auto &from = best[rows][depth];
          if (!from.tokens) continue;
          auto extend = [&](const Chain &chain, bool lookup) {
            for (uint32_t k = 1; k <= chain.count && rows + k <= limit; ++k) {
              // DFlash proposes the whole chain in a single pass.
              const uint32_t passes = lookup ? 0u : externalDraft_ ? 1u : k;
              auto &to = best[rows + k][std::max(depth, passes)];
              const double tokens = from.tokens + chain.expected[k];
              if (tokens <= to.tokens) continue;
              to.tokens = tokens;
              to.picks = from.picks;
              to.picks[i] = {k, lookup};
            }
          };
          extend(lanes[i].lookup, true);
          extend(lanes[i].draft, false);
        }
      }
      most = std::min(limit, most + std::max(lanes[i].draft.count, lanes[i].lookup.count));
    }

    // Until a depth has its own fit, borrow the next deeper one if priced,
    // otherwise the deepest measured one. Never mix their observations.
    std::array<std::optional<std::pair<double, double>>, kDepths> fits;
    for (uint32_t d = 0; d < kDepths; ++d) fits[d] = lines_[d].line(n, constrained);
    for (uint32_t d = kDepths - 1; d > 0; --d)
      if (!fits[d - 1]) fits[d - 1] = fits[d];
    for (uint32_t d = 1; d < kDepths; ++d)
      if (!fits[d]) fits[d] = fits[d - 1];
    Plan plan;
    double bestRate = -1.0;
    uint32_t fewest = UINT32_MAX;
    for (uint32_t rows = n; rows <= most; ++rows) {
      for (uint32_t depth = 0; depth < kDepths; ++depth) {
        const auto &state = best[rows][depth];
        if (!state.tokens) continue;
        const auto &entry = width.costs[constrained][depth][rows];
        const auto &fit = fits[depth];
        const double ms = entry.samples ? entry.ms : fit ? fit->first + fit->second * rows : 0.0;
        // A kernel change can make a later row count cheaper. Skip, don't
        // stop. Anchors always run, even before the first bounded sample.
        if (bounded && rows > n && (ms <= 0.0 || ms > boundMilliseconds)) continue;
        const double rate = state.tokens / (ms > 0.0 ? ms : CostLine::seed(n, rows));
        if (explore ? entry.samples >= fewest : rate <= bestRate) continue;
        bestRate = rate;
        fewest = entry.samples;
        plan = {state.picks, rows, depth, ms};
      }
    }
    return plan;
  }

  void observe(uint32_t lanes, bool constrained, const Plan &plan, uint32_t tokens, double milliseconds) {
    if (!(milliseconds > 0.0) || !std::isfinite(milliseconds)) return;
    lines_[plan.maxDepth].observe(lanes, constrained, plan.rows, tokens, milliseconds);
    auto &entry = widths_[lanes - 1].costs[constrained][plan.maxDepth][plan.rows];
    entry.ms = entry.samples ? entry.ms + 0.25 * (milliseconds - entry.ms) : milliseconds;
    ++entry.samples;
  }

private:
  static constexpr std::array<uint32_t, 4> kClasses{1, 2, 5, 9};
  struct Entry {
    double ms = 0.0;
    uint32_t samples = 0;
  };
  struct Width {
    Entry costs[2][kDepths][MaxLanes * kBlockRows + 1]{};
    uint32_t cycles = 0;
  };
  std::vector<Width> widths_;
  std::vector<CostLine> lines_;
  bool externalDraft_;
};

} // namespace splash::model
