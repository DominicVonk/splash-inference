#pragma once

#include "model/Model.hpp"
#include "model/NemoChonk.hpp"
#include "model/StepCosts.hpp"
#include "model/WeightMemory.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <functional>
#include <optional>
#include <span>
#include <vector>
#include <unordered_map>

namespace splash::model {

// The measured cost of a decode cycle by its lanes and rows. A decode step's
// cost climbs in steps where its kernels change (on an M3 Ultra 4 and 5 rows
// both take about 60 ms, and 8 and 9 rows about 119), which a line through
// every row count (CostLine) prices as a steady slope.
class RowCosts final {
public:
  static constexpr uint32_t kExploreCycles = 16;
  static constexpr double kWeight = 0.25;

  explicit RowCosts(uint32_t lanes)
      : lanes_(lanes), width_(lanes * CostLine::kBlockRows), costs_(size_t{lanes} * width_), cycles_(lanes) {}

  // A committed cycle of `lanes` lanes that verified `rows` rows in `milliseconds`.
  void observe(uint32_t lanes, uint32_t rows, double milliseconds) {
    if (!lanes || lanes > lanes_ || rows < lanes || rows > lanes * CostLine::kBlockRows || !(milliseconds > 0.0))
      return;
    Entry &e = entry(lanes, rows);
    e.milliseconds = e.samples ? e.milliseconds + kWeight * (milliseconds - e.milliseconds) : milliseconds;
    ++e.samples;
  }

  // Each lane's draft rows for a cycle, its chances best first: of the cycles
  // that verify every anchor and the draft rows with the best chances, the one
  // with the most expected tokens per millisecond, a row count priced by its
  // own samples or else by the line, and among equals the fewest rows; with no
  // price, every row (CostLine's block). Every kExploreCycles-th cycle of a
  // lane count takes the row count it has sampled least, so a cheap row count
  // the line prices high is found.
  std::vector<uint32_t> depths(std::span<const std::span<const float>> chances,
                               const std::optional<std::pair<double, double>> &line,
                               double boundMilliseconds = std::numeric_limits<double>::infinity()) {
    const auto lanes = static_cast<uint32_t>(chances.size());
    struct Draft {
      float chance;
      uint32_t lane;
    };
    std::vector<Draft> drafts;
    for (uint32_t lane = 0; lane < lanes; ++lane)
      for (const float chance : chances[lane]) drafts.push_back({chance, lane});
    std::ranges::stable_sort(drafts, std::ranges::greater{}, &Draft::chance);
    const auto most = static_cast<uint32_t>(drafts.size());
    uint32_t take = most;
    if (lanes && lanes <= lanes_ && lanes + most <= width_) {
      const bool bounded = std::isfinite(boundMilliseconds);
      if (++cycles_[lanes - 1] % kExploreCycles == 0 && !bounded) {
        uint32_t fewest = UINT32_MAX;
        for (uint32_t k = 0; k <= most; ++k)
          if (const uint32_t n = entry(lanes, lanes + k).samples; n < fewest) {
            fewest = n;
            take = k;
          }
      } else {
        double best = -1.0, expected = lanes;
        for (uint32_t k = 0; k <= most; ++k) {
          if (k) expected += drafts[k - 1].chance;
          const Entry &e = entry(lanes, lanes + k);
          const double price = e.samples ? e.milliseconds : (line ? line->first + line->second * (lanes + k) : 0.0);
          if (!(price > 0.0)) {
            take = bounded ? 0 : most;
            break;
          }
          if (k && price > boundMilliseconds) break;
          if (const double rate = expected / price; rate > best) {
            best = rate;
            take = k;
          }
        }
      }
    }
    std::vector<uint32_t> depth(lanes, 0);
    for (uint32_t k = 0; k < take; ++k) ++depth[drafts[k].lane];
    return depth;
  }

  // A lane's cycle that drafted `drafted` rows and kept `accepted` of them:
  // each row it tested, the first and each one whose rows before it were
  // accepted, counts toward its position's acceptance, over every lane.
  void noteAcceptance(uint32_t drafted, uint32_t accepted) {
    for (uint32_t d = 0; d < std::min<uint32_t>(drafted, kDepths) && d <= accepted; ++d) {
      tested_[d] = kPositionDecay * tested_[d] + 1.0;
      kept_[d] = kPositionDecay * kept_[d] + (d < accepted ? 1.0 : 0.0);
    }
  }
  // The chance a draft row at `depth` (from 1) is accepted where the rows
  // before it were, over every lane. A lane that drafts one row a cycle tests
  // only its first, so its own rate cannot price its deeper rows.
  [[nodiscard]] double conditional(uint32_t depth) const {
    const uint32_t d = std::min(depth, kDepths) - 1;
    return (kept_[d] + kPriorTrials * kPriorRate) / (tested_[d] + kPriorTrials);
  }

private:
  static constexpr uint32_t kDepths = NemoChonk::predictionDepth;
  static constexpr double kPositionDecay = 0.99;
  static constexpr double kPriorTrials = 2.0;
  static constexpr double kPriorRate = 0.75;
  struct Entry {
    double milliseconds = 0.0;
    uint32_t samples = 0;
  };
  Entry &entry(uint32_t lanes, uint32_t rows) { return costs_[size_t{lanes - 1} * width_ + (rows - 1)]; }
  uint32_t lanes_;
  uint32_t width_;
  std::vector<Entry> costs_;
  std::vector<uint32_t> cycles_;
  std::array<double, kDepths> tested_{};
  std::array<double, kDepths> kept_{};
};


// A target with its own predictor has no external draft. Each lane owns its
// recurrent state. After preemption the engine replays the committed tokens,
// so no page alone is a reusable prompt.
class ResidentDecoder final : public Model, public kv::ExtentStorage {
public:
  static constexpr std::string_view family = NemoChonk::family;
  static constexpr uint32_t maximumContext = NemoChonk::maximumContext;
  static constexpr uint32_t maximumLanes = NemoChonk::maximumLanes;
  static constexpr uint32_t vocabulary = NemoChonk::vocabulary;
  static constexpr bool imageRowSeparators = NemoChonk::imageRowSeparators;
  static constexpr uint32_t imagePatchPixels = NemoChonk::imagePatchPixels;
  using ExpertStreaming = NemoExpertStreaming;
  static bool trunkIsQ8(const std::filesystem::path &directory) { return NemoChonk::trunkIsQ8(directory); }
  static uint64_t minimumExpertMemoryBytes(const std::filesystem::path &directory) {
    return NemoChonk::minimumExpertMemoryBytes(directory);
  }
  static uint64_t totalExpertMemoryBytes(const std::filesystem::path &directory) {
    return NemoChonk::totalExpertMemoryBytes(directory);
  }
  static uint64_t nonExpertBytes(const std::filesystem::path &directory, uint32_t context, uint32_t lanes = 1,
                                 bool quantizeTrunk = false, bool externalDraft = false, uint32_t imagePatches = 0,
                                 bool streamedExperts = false) {
    return NemoChonk::nonExpertBytes(directory, context, lanes, quantizeTrunk, externalDraft, imagePatches,
                                     streamedExperts);
  }
  static uint64_t requiredBytes(const std::filesystem::path &directory, uint32_t context, uint32_t lanes = 1,
                                bool quantizeTrunk = false, uint64_t expertMemoryBytes = 0,
                                bool externalDraft = false, uint32_t imagePatches = 0);
  ResidentDecoder(metal::MetalBackend &backend, const std::filesystem::path &directory, uint32_t context,
                  uint32_t imagePatches, uint32_t lanes = 1, bool quantizeTrunk = false,
                  NemoExpertStreaming expertStreaming = {},
                  std::optional<std::filesystem::path> draftDirectory = std::nullopt);
  ~ResidentDecoder() override;
  [[nodiscard]] CommandLimits commandLimits() const noexcept override;
  [[nodiscard]] StateAdmission begin(const ModelRequest &request) override;
  void suspend(uint64_t id) override;
  [[nodiscard]] StateAdmission resume(const ModelRequest &request) override;
  void end(uint64_t id) override;
  std::unique_ptr<StateRestore> beginRestore(uint64_t id, uint32_t boundary,
                                            std::shared_ptr<const CompositeState> state, bool restoreDraft,
                                            std::function<void()> completion) override;
  void setDraftContextPlan(uint64_t, DraftContextPlan) override {}
  std::shared_ptr<StateReservation> reserveState(uint64_t id, uint32_t tokens,
                                                 metal::AllocationFailure &refusal) override;
  std::shared_ptr<const CompositeState> snapshot(uint64_t id) override;
  uint64_t releaseIdleBuffer(bool) noexcept override { return 0; }
  [[nodiscard]] std::span<ElasticPool *const> pools() noexcept override { return model_.pools(); }
  [[nodiscard]] std::optional<ExpertStoreStats> expertStoreStats() const { return model_.expertStoreStats(); }
  std::optional<std::string> provideMask(uint64_t id, std::span<const uint32_t> words,
                                         std::span<const uint32_t> forced) override;
  std::unique_ptr<ModelBatchTicket> submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
                                            std::function<void()> completion) override;

  [[nodiscard]] ModelTelemetry telemetry() const noexcept { return telemetry_; }
  void preparePipelines() { model_.preparePipelines(); }
  WeightMemory &weightMemory() noexcept { return model_.weightMemory(); }

  uint32_t pageCount() const noexcept override { return pages_; }
  uint32_t extentPages() const noexcept override { return pages_; }
  uint64_t bytesPerPage(kv::PageForm form) const noexcept override;
  metal::AllocationResult allocateExtent(uint32_t extent, kv::PageForm form) override;
  void releaseExtent(uint32_t extent) override;
  void copyPages(std::span<const kv::PageCopy> copies) override;
  void clearPages(std::span<const uint32_t> pages) override;

private:
  struct Sequence;
  ModelTelemetry telemetry_;
  uint32_t lanes_;
  uint32_t commandRows_;
  uint32_t pages_;
  uint32_t maxCachedStates_;
  std::shared_ptr<std::atomic<uint32_t>> liveStates_;
  bool allocated_ = false;
  NemoChonk model_;
  // The measured cost of a decode cycle's rows (CostLine), which sets each
  // lane's built-in predictor depth; none with an external draft.
  std::optional<CostLine> costLine_;
  // The measured cost of a cycle by its lanes and rows, which picks an
  // unconstrained cycle's depths; none with an external draft.
  std::optional<RowCosts> rowCosts_;
  std::vector<std::optional<uint64_t>> laneOwner_;
  std::unordered_map<uint64_t, std::unique_ptr<Sequence>> sequences_;
};

} // namespace splash::model
