#include "ops/HybridText.hpp"

#include "metal/abi/Gguf.h"
#include "ops/BufferExtent.hpp"
#include "ops/SparseSelect.hpp"

#include <algorithm>
#include <stdexcept>

namespace splash::ops {

using metal::CommandGraph;
using metal::MetalBuffer;

namespace {
constexpr uint32_t kScoreRows = 64;
}

HybridText::HybridText(metal::MetalBackend &backend, uint32_t rows, uint32_t context, HybridTextConfig config)
    : backend_(backend), linear_(backend.capabilities()), config_(config), capacity_(rows), context_(context) {
  const bool validLatent = (config_.latentWidth == LATENT_WIDTH && config_.latentHidden == LATENT_HIDDEN) ||
                           (config_.latentWidth == LATENT_WIDTH_FLASH && config_.latentHidden == LATENT_HIDDEN_FLASH);
  const bool validIndex = config_.sparseIndexHeads == 4 || config_.sparseIndexHeads == 8;
  const bool validQuery = config_.sparseQueryHeads == 16 || config_.sparseQueryHeads == 32;
  if (!rows || rows > 8192 || !context || context > 1048576 || !config_.dim || config_.dim % 256 ||
      config_.dim > 6144 || !config_.denseHidden || config_.denseHidden % 256 || !validLatent || !validIndex ||
      !validQuery || !config_.gdpHeads || config_.gdpHeads > 64)
    throw std::invalid_argument("invalid hybrid workspace");
  const auto bytes = [&](uint64_t size) {
    return backend.allocateBuffer(size, metal::BufferStorage::Shared, "hybrid text scratch");
  };
  auto matrix = [&](uint64_t width) { return bytes(width * DenseLinear::paddedRows(rows) * 2); };
  const uint32_t queryWidth = config_.sparseQueryHeads * SPARSE_MQA_WIDTH;
  const uint32_t indexWidth = config_.sparseIndexHeads * SPARSE_INDEX_WIDTH;
  const uint32_t gdpPacked = DeltaProduct::packedWidth(config_.gdpHeads);
  const uint32_t gdpOutput = DeltaProduct::outputWidth(config_.gdpHeads);
  const auto gdpWidths = DeltaProduct::widthsFor(config_.gdpHeads);
  const uint32_t expandedWidth = std::max({config_.denseHidden, config_.latentHidden, 2u * config_.dim, queryWidth});
  constexpr uint32_t page = SPLASH_TARGET_KV_BLOCK_TOKENS;
  const uint32_t count = (context + page - 1) / page;
  pages = bytes(count * 4);
  for (uint32_t i = 0; i < count; ++i) static_cast<uint32_t *>(pages.contents())[i] = i;
  streams = bytes(uint64_t{rows} * 3 * config_.dim * 4);
  input = matrix(config_.dim);
  prediction = matrix(config_.dim);
  shortcut = matrix(config_.dim);
  update = matrix(config_.dim);
  const uint32_t zeroWidth = std::max(gdpPacked, expandedWidth);
  zeros_ = bytes(uint64_t{zeroWidth} * 2);
  std::fill_n(static_cast<uint16_t *>(zeros_.contents()), zeroWidth, uint16_t{});
  expanded_ = matrix(expandedWidth);
  delta.packed = matrix(gdpPacked);
  for (uint32_t i = 0; i < 3; ++i)
    delta.convolved[i] = bytes(uint64_t{rows} * gdpWidths[i] * 4);
  delta.recurrent = bytes(uint64_t{rows} * gdpOutput * 4);
  delta.output = matrix(gdpOutput);
  latent_ = matrix(config_.latentWidth);
  logits_ = bytes(rows * LATENT_EXPERTS * 4);
  routes_ = bytes(rows * LATENT_ROUTES * 4);
  grouped_ = bytes(uint64_t{rows} * LATENT_ROUTES * 4);
  tileDescs_ = bytes((1 + uint64_t{rows} * LATENT_ROUTES / 4 + LATENT_EXPERTS) * 16);
  groupedLatent_ = bytes((uint64_t{rows} * LATENT_ROUTES + 64) * config_.latentWidth * 2);
  scales_ = bytes(rows * LATENT_ROUTES * 4);
  expertHidden_ = bytes((uint64_t{rows} * LATENT_ROUTES + 64) * config_.latentHidden * 2);
  std::fill_n(static_cast<uint16_t *>(groupedLatent_.contents()) + uint64_t{rows} * LATENT_ROUTES * config_.latentWidth,
              uint64_t{64} * config_.latentWidth, uint16_t{});
  std::fill_n(static_cast<uint16_t *>(expertHidden_.contents()) + uint64_t{rows} * LATENT_ROUTES * config_.latentHidden,
              uint64_t{64} * config_.latentHidden, uint16_t{});
  expertOut_ = matrix(LATENT_ROUTES * config_.latentWidth);
  routedOut_ = matrix(config_.dim);
  queries_ = matrix(queryWidth);
  keys_ = matrix(SPARSE_MQA_WIDTH);
  values_ = matrix(SPARSE_MQA_WIDTH);
  indexQ_ = matrix(indexWidth);
  indexK_ = matrix(SPARSE_INDEX_WIDTH);
  indexHeads_ = matrix(config_.sparseIndexHeads);
  scores_ = bytes(uint64_t{std::min(rows, kScoreRows)} * context * 4);
  positions_ = bytes(uint64_t{rows} * SPARSE_KEYS * 4);
  selectScratch_ = bytes(SparseSelect::scratchBytes(std::min(rows, kScoreRows), SPARSE_KEYS));
  mqaPartials_ = bytes(uint64_t{64} * config_.sparseQueryHeads * SPARSE_MQA_WIDTH * 4);
  mqaMeta_ = bytes(uint64_t{64} * config_.sparseQueryHeads * 8);
}

void HybridText::project(CommandGraph &graph, const TextMatrix &m, const MetalBuffer &x, const MetalBuffer &out,
                         uint32_t rows, bool floatOutput) const {
  if (!rows || rows > capacity_ || !m.outputs || !m.inputs || m.inputs % 4 || m.inputs > 32768 || m.outputs > 262144)
    throw std::invalid_argument("invalid hybrid projection");
  requireBytes(m.values, uint64_t{m.inputs} * m.outputs * 2, "text matrix");
  requireBytes(x, uint64_t{rows} * m.inputs * 2, "text input");
  requireBytes(out, uint64_t{rows} * m.outputs * (floatOutput ? 4 : 2), "text output");
  if (rows >= 32 && !floatOutput && m.outputs % DenseLinear::kOutputMultiple == 0 &&
      m.inputs % DenseLinear::kInputMultiple == 0) {
    DenseWeights w{m.values, zeros_};
    DenseLinear::requireWeights(w, m.outputs, m.inputs, "text projection");
    linear_.add(graph, w, m.outputs, m.inputs, x, out, rows);
  } else if (rows >= 16 && m.inputs % 32 == 0) {
    const GgufFloatParams p{rows, m.inputs, {m.outputs, 0}, {m.outputs, 0}, {0, 0}};
    graph.add(floatOutput ? "gguf_float_na_bf16_f32" : "gguf_float_na_bf16_bf16",
              {x, m.values, out, m.values, out}, p, {(m.outputs + 31) / 32, (rows + 63) / 64, 1}, {128, 1, 1});
  } else if (!floatOutput && rows >= 5 && m.outputs % 64 == 0 && m.inputs % 128 == 0 &&
             x.sizeBytes() >= uint64_t{(rows + 7) / 8 * 8} * m.inputs * 2) {
    graph.add("text_project_bf16_mpp8", {x, m.values, out}, TextProjectionParams{m.inputs, m.outputs, rows},
              {m.outputs / 64, (rows + 7) / 8, 1}, {256, 1, 1});
  } else if (!floatOutput && rows <= 4 && m.inputs % 8 == 0) {
    static constexpr const char *kDual[4] = {"text_project_bf16_r1", "text_project_bf16_r2", "text_project_bf16_r3",
                                             "text_project_bf16_r4"};
    graph.add(kDual[rows - 1], {x, m.values, out}, TextProjectionParams{m.inputs, m.outputs, rows},
              {(m.outputs + 7) / 8, 1, 1}, {128, 1, 1});
  } else {
    graph.add(floatOutput ? "text_project_f32" : "text_project_bf16", {x, m.values, out},
              TextProjectionParams{m.inputs, m.outputs, rows}, {(m.outputs + 7) / 8, (rows + 7) / 8, 1});
  }
}

void HybridText::embed(CommandGraph &graph, const MetalBuffer &tokens, const MetalBuffer &table, uint32_t rows) const {
  if (!rows || rows > capacity_) throw std::invalid_argument("invalid embedding rows");
  requireBytes(tokens, uint64_t{rows} * 4, "token IDs");
  requireBytes(table, uint64_t{262144} * config_.dim * 2, "token table");
  graph.add("wide_embed", {tokens, table, streams}, config_.dim, {config_.dim / 256, rows, 1});
}

void HybridText::read(CommandGraph &graph, const WideReader &r, const MetalBuffer &out, uint32_t rows) const {
  if (!rows || rows > capacity_) throw std::invalid_argument("invalid reader rows");
  requireBytes(r.read, 6, "read logits");
  requireBytes(r.norm, config_.dim * 2, "read norm");
  requireBytes(out, uint64_t{rows} * config_.dim * 2, "read output");
  graph.add("wide_read_norm", {streams, r.read, r.norm, out}, config_.dim, {rows, 1, 1});
}

void HybridText::write(CommandGraph &graph, const WideWriter &w, uint32_t rows) const {
  if (!rows || rows > capacity_) throw std::invalid_argument("invalid writer rows");
  requireBytes(w.write, 6, "write logits");
  requireBytes(w.retention, 6, "retention logits");
  graph.add("wide_write", {streams, update, w.write, w.retention}, config_.dim,
            {(config_.dim / 4 + 255) / 256, rows, 1});
}

void HybridText::dense(CommandGraph &graph, const TextMatrix &up, const TextMatrix &down, uint32_t rows) const {
  if (up.outputs % 256 || up.outputs > config_.denseHidden || down.inputs != up.outputs)
    throw std::invalid_argument("invalid squared ReLU projection");
  project(graph, up, input, expanded_, rows);
  graph.add("clamped_squared_relu", {expanded_}, {uint64_t{rows} * up.outputs / 256, 1, 1});
  project(graph, down, expanded_, update, rows);
}

void HybridText::routed(CommandGraph &graph, const LatentWeights &w, uint32_t rows, const MetalBuffer *source) const {
  const uint64_t elements = uint64_t{LATENT_EXPERTS} * config_.latentHidden * config_.latentWidth;
  for (const auto *m : {&w.expand, &w.contract}) {
    requireBytes(m->codes, elements / 2, "expert weights");
    requireBytes(m->scales, elements / 32, "expert scales");
  }
  requireBytes(w.norm, config_.latentWidth * 2, "expert norm");
  requireBytes(w.bias, LATENT_EXPERTS * 4, "router bias");
  const MetalBuffer &in = source ? *source : shortcut;
  project(graph, w.gate, in, logits_, rows, true);
  project(graph, w.down, in, latent_, rows);
  const uint32_t biasMode = config_.routerBiasInLogits ? 1u : 0u;
  graph.add("latent_routes", {logits_, w.bias, routes_, scales_}, biasMode, {rows, 1, 1}, {32, 1, 1});
  const uint32_t count = rows * LATENT_ROUTES;
  const bool flash = config_.latentWidth == LATENT_WIDTH_FLASH;
  struct GroupParams {
    uint32_t count;
    uint32_t maxRows;
  };
  if (rows >= 128) {
    const uint32_t tiles = count / 64 + LATENT_EXPERTS;
    graph.add("latent_group", {routes_, grouped_, tileDescs_}, GroupParams{count, 64u}, {1, 1, 1},
              {LATENT_EXPERTS, 1, 1});
    graph.add("latent_gather_x", {latent_, grouped_, groupedLatent_}, config_.latentWidth, {count, 1, 1}, {128, 1, 1});
    graph.add(flash ? "latent_expand_batch_flash" : "latent_expand_batch",
              {groupedLatent_, w.expand.codes, w.expand.scales, grouped_, tileDescs_, expertHidden_},
              {config_.latentHidden / 64, tiles, 1}, {128, 1, 1});
    graph.add(flash ? "latent_contract_batch_flash" : "latent_contract_batch",
              {expertHidden_, w.contract.codes, w.contract.scales, grouped_, tileDescs_, expertOut_},
              {config_.latentWidth / 64, tiles, 1}, {128, 1, 1});
  } else if (rows >= 2) {
    graph.add("latent_group", {routes_, grouped_, tileDescs_}, GroupParams{count, 4u}, {1, 1, 1},
              {LATENT_EXPERTS, 1, 1});
    graph.add(flash ? "latent_expand_dedup_flash" : "latent_expand_dedup",
              {latent_, w.expand.codes, w.expand.scales, grouped_, tileDescs_, expertHidden_},
              {config_.latentHidden / 16, count, 1});
    graph.add(flash ? "latent_contract_dedup_flash" : "latent_contract_dedup",
              {expertHidden_, w.contract.codes, w.contract.scales, grouped_, tileDescs_, expertOut_},
              {config_.latentWidth / 16, count, 1});
  } else {
    graph.add(flash ? "latent_expand_flash" : "latent_expand",
              {latent_, w.expand.codes, w.expand.scales, routes_, expertHidden_},
              {config_.latentHidden / 16, count, 1});
    graph.add(flash ? "latent_contract_flash" : "latent_contract",
              {expertHidden_, w.contract.codes, w.contract.scales, routes_, expertOut_},
              {config_.latentWidth / 16, count, 1});
  }
  graph.add("latent_combine", {expertOut_, scales_, w.norm, latent_}, config_.latentWidth, {rows, 1, 1});
  project(graph, w.up, latent_, routedOut_, rows);
  graph.add("shared_routed_sum", {update, routedOut_}, {rows * config_.dim / 256, 1, 1});
}

void HybridText::attention(CommandGraph &graph, const SparseWeights &w, const SparseHistory &cache,
                           uint32_t offset, uint32_t rows, SparsePass pass) const {
  const AttentionLane single{0u, rows, offset, pages};
  attention(graph, w, cache, {&single, 1}, pass);
}

void HybridText::attention(CommandGraph &graph, const SparseWeights &w, const SparseHistory &cache,
                           std::span<const AttentionLane> lanes, SparsePass pass) const {
  if (lanes.empty()) throw std::invalid_argument("empty sparse attention batch");
  uint32_t totalRows = 0;
  bool anySparse = false;
  for (const auto &lane : lanes) {
    if (!lane.rows || lane.rowOffset != totalRows || uint64_t{lane.position} + lane.rows > context_ || !lane.pages)
      throw std::invalid_argument("invalid sparse attention range");
    totalRows += lane.rows;
    if (lane.position + lane.rows > SPARSE_KEYS) anySparse = true;
  }
  if (!totalRows || totalRows > capacity_) throw std::invalid_argument("invalid sparse attention range");
  const uint32_t queryWidth = config_.sparseQueryHeads * SPARSE_MQA_WIDTH;
  const uint32_t indexHeads = config_.sparseIndexHeads;
  const uint32_t indexWidth = indexHeads * SPARSE_INDEX_WIDTH;
  const bool h8 = indexHeads == 8;
  const bool fp8Kv = pass == SparsePass::Target;
  auto rowView = [&](const MetalBuffer &b, uint32_t rowOff, uint32_t count, uint32_t rowBytes) {
    return backend_.view(b, uint64_t{rowOff} * rowBytes, uint64_t{count} * rowBytes);
  };
  auto quantize = [&](MetalBuffer x, MetalBuffer codes, MetalBuffer scales, const MetalBuffer &lanePages,
                      uint32_t offset, uint32_t rows, uint32_t width) {
    requireBytes(codes, uint64_t{context_} * width, "sparse FP8 cache");
    requireBytes(scales, uint64_t{context_} * (width / 128u), "sparse FP8 scales");
    graph.add("sparse_quantize_fp8", {std::move(x), std::move(codes), std::move(scales), lanePages},
              SparseRows{offset, rows, width, 1, 0}, {rows * width / 128, 1, 1}, {128, 1, 1});
  };
  auto appendKv = [&](MetalBuffer x, MetalBuffer cacheRows, MetalBuffer cacheScales, const MetalBuffer &lanePages,
                      uint32_t offset, uint32_t rows) {
    if (fp8Kv) {
      quantize(std::move(x), std::move(cacheRows), std::move(cacheScales), lanePages, offset, rows, SPARSE_MQA_WIDTH);
    } else {
      requireBytes(cacheRows, uint64_t{context_} * SPARSE_MQA_WIDTH * 2, "sparse BF16 cache");
      graph.add("sparse_store", {std::move(x), std::move(cacheRows), lanePages},
                SparseRows{offset, rows, SPARSE_MQA_WIDTH, 1, 0}, {rows * SPARSE_MQA_WIDTH / 256, 1, 1});
    }
  };
  auto norm = [&](MetalBuffer x, MetalBuffer weight, MetalBuffer bias, MetalBuffer out, uint32_t width) {
    requireBytes(weight, width * 2, "indexer weight");
    requireBytes(bias, width * 2, "indexer bias");
    graph.add("sparse_layer_norm", {std::move(x), std::move(weight), std::move(bias), std::move(out)}, width,
              {totalRows, 1, 1}, {128, 1, 1});
  };
  project(graph, w.k, input, keys_, totalRows);
  project(graph, w.v, input, values_, totalRows);
  for (const auto &lane : lanes) {
    appendKv(rowView(keys_, lane.rowOffset, lane.rows, SPARSE_MQA_WIDTH * 2), cache.keys, cache.keyScales, lane.pages,
             lane.position, lane.rows);
    appendKv(rowView(values_, lane.rowOffset, lane.rows, SPARSE_MQA_WIDTH * 2), cache.values, cache.valueScales,
             lane.pages, lane.position, lane.rows);
  }
  project(graph, w.indexK, input, indexK_, totalRows);
  norm(indexK_, w.normK, w.biasK, keys_, SPARSE_INDEX_WIDTH);
  for (const auto &lane : lanes) {
    quantize(rowView(keys_, lane.rowOffset, lane.rows, SPARSE_INDEX_WIDTH * 2), cache.index, cache.indexScales,
             lane.pages, lane.position, lane.rows, SPARSE_INDEX_WIDTH);
  }
  if (pass == SparsePass::PredictionCache) return;
  project(graph, w.q, input, queries_, totalRows);
  if (anySparse) {
    norm(input, w.normQ, w.biasQ, expanded_, config_.dim);
    project(graph, w.indexQ, expanded_, indexQ_, totalRows);
    graph.add("sparse_round", {indexQ_, expanded_, lanes.front().pages}, SparseRows{0, 0, indexWidth, 1, 0},
              {totalRows * indexWidth / 128, 1, 1}, {128, 1, 1});
    project(graph, w.heads, input, indexHeads_, totalRows);
    for (const auto &lane : lanes) {
      const uint32_t end = lane.position + lane.rows;
      if (end <= SPARSE_KEYS) continue;
      const uint32_t dense = lane.position < SPARSE_KEYS ? SPARSE_KEYS - lane.position : 0;
      for (uint32_t first = dense; first < lane.rows; first += kScoreRows) {
        const uint32_t count = std::min(kScoreRows, lane.rows - first);
        const uint32_t stride = lane.position + first + count;
        const uint32_t rowBase = lane.rowOffset + first;
        auto part = [&](const MetalBuffer &b, uint32_t bytes) {
          return backend_.view(b, uint64_t{rowBase} * bytes, uint64_t{count} * bytes);
        };
        if (count >= 16) {
          graph.add(h8 ? "sparse_token_scores_prefill_h8" : "sparse_token_scores_prefill",
                    {part(expanded_, indexWidth * 2), cache.index, cache.indexScales,
                     part(indexHeads_, indexHeads * 2), scores_, lane.pages},
                    SparseRows{lane.position + first, count, stride, 1, 0},
                    {(stride + 63) / 64, (count + 15) / 16, 1}, {128, 1, 1});
        } else if (count == 1) {
          graph.add(h8 ? "sparse_token_scores_row1_h8" : "sparse_token_scores_row1",
                    {part(expanded_, indexWidth * 2), cache.index, cache.indexScales,
                     part(indexHeads_, indexHeads * 2), scores_, lane.pages},
                    SparseRows{lane.position + first, 1, stride, 1, 0}, {(stride + 31) / 32, 1, 1}, {128, 1, 1});
        } else {
          graph.add(h8 ? "sparse_token_scores_decode_h8" : "sparse_token_scores_decode",
                    {part(expanded_, indexWidth * 2), cache.index, cache.indexScales,
                     part(indexHeads_, indexHeads * 2), scores_, lane.pages},
                    SparseRows{lane.position + first, count, stride, 1, 0},
                    {(stride + 63) / 64, (count + 3) / 4, 1}, {128, 1, 1});
        }
        SparseSelect::add(graph, scores_, part(positions_, SPARSE_KEYS * 4), count,
                          {lane.position + first, stride, SPARSE_KEYS, 1, 0}, selectScratch_);
      }
    }
  }
  const uint32_t headGroups = config_.sparseQueryHeads / 16u;
  for (const auto &lane : lanes) {
    const uint32_t end = lane.position + lane.rows;
    const uint32_t maxKeys = std::min(end, SPARSE_KEYS);
    uint32_t mqaSplits = 1;
    if (lane.rows <= 16 && maxKeys >= 128)
      mqaSplits = std::clamp<uint32_t>(std::min<uint32_t>(maxKeys / 64, 64u / lane.rows), 1u, SPARSE_MQA_MAX_SPLITS);
    const SparseRows mqaParams{lane.position, lane.rows, end, mqaSplits, config_.sparseQueryHeads};
    auto laneQ = rowView(queries_, lane.rowOffset, lane.rows, queryWidth * 2);
    auto lanePos = rowView(positions_, lane.rowOffset, lane.rows, SPARSE_KEYS * 4);
    auto laneOut = rowView(expanded_, lane.rowOffset, lane.rows, queryWidth * 2);
    if (mqaSplits > 1) {
      if (fp8Kv) {
        graph.add("sparse_mqa_split_fp8",
                  {laneQ, cache.keys, cache.keyScales, cache.values, cache.valueScales, lanePos,
                   mqaPartials_, mqaMeta_, lane.pages},
                  mqaParams, {mqaSplits, lane.rows, headGroups}, {128, 1, 1});
      } else {
        graph.add("sparse_mqa_split_bf16",
                  {laneQ, cache.keys, cache.values, lanePos, mqaPartials_, mqaMeta_, lane.pages},
                  mqaParams, {mqaSplits, lane.rows, headGroups}, {128, 1, 1});
      }
      graph.add("sparse_mqa_reduce", {mqaPartials_, mqaMeta_, laneOut}, mqaParams,
                {config_.sparseQueryHeads, lane.rows, 1}, {SPARSE_MQA_WIDTH, 1, 1});
    } else if (fp8Kv) {
      graph.add("sparse_mqa_fp8",
                {laneQ, cache.keys, cache.keyScales, cache.values, cache.valueScales, lanePos, laneOut, lane.pages},
                mqaParams, {1, lane.rows, headGroups}, {128, 1, 1});
    } else {
      graph.add("sparse_mqa_bf16", {laneQ, cache.keys, cache.values, lanePos, laneOut, lane.pages}, mqaParams,
                {1, lane.rows, headGroups}, {128, 1, 1});
    }
  }
  project(graph, w.out, expanded_, update, totalRows);
}

void HybridText::predict(CommandGraph &graph, const PredictionWeights &w, const SparseHistory &cache,
                         const MetalBuffer &ids, const MetalBuffer &embedding, const MetalBuffer &hidden,
                         uint32_t offset, uint32_t rows, bool cacheOnly) const {
  const AttentionLane single{0u, rows, offset, pages};
  predict(graph, w, cache, ids, embedding, hidden, {&single, 1}, cacheOnly);
}

void HybridText::predict(CommandGraph &graph, const PredictionWeights &w, const SparseHistory &cache,
                         const MetalBuffer &ids, const MetalBuffer &embedding, const MetalBuffer &hidden,
                         std::span<const AttentionLane> lanes, bool cacheOnly) const {
  uint32_t rows = 0;
  for (const auto &lane : lanes) rows += lane.rows;
  if (!rows || rows > capacity_) throw std::invalid_argument("invalid prediction range");
  requireBytes(ids, uint64_t{rows} * 4, "prediction tokens");
  requireBytes(hidden, uint64_t{rows} * config_.dim * 2, "prediction hidden rows");
  requireBytes(embedding, uint64_t{262144} * config_.dim * 2, "prediction embeddings");
  for (const auto &weight : {w.normE, w.normH, w.attentionNorm, w.ffnNorm, w.outputNorm})
    requireBytes(weight, config_.dim * 2, "prediction norm");
  if (config_.mtpShortcutMoe) requireBytes(w.shortcutNorm, config_.dim * 2, "prediction shortcut norm");
  graph.add("prediction_pair", {ids, embedding, hidden, w.normE, w.normH, expanded_}, config_.dim, {2, rows, 1});
  project(graph, w.projection, expanded_, prediction, rows);
  auto norm = [&](MetalBuffer weight, MetalBuffer out) {
    graph.add("prediction_norm", {prediction, std::move(weight), std::move(out)}, config_.dim, {rows, 1, 1});
  };
  norm(w.attentionNorm, input);
  attention(graph, w.attention, cache, lanes, cacheOnly ? SparsePass::PredictionCache : SparsePass::Prediction);
  if (cacheOnly) return;
  if (config_.mtpShortcutMoe) norm(w.shortcutNorm, shortcut);
  graph.add("shared_routed_sum", {prediction, update}, {rows * config_.dim / 256, 1, 1});
  norm(w.ffnNorm, input);
  dense(graph, w.up, w.down, rows);
  routed(graph, w.routed, rows, config_.mtpShortcutMoe ? &shortcut : &input);
  graph.add("shared_routed_sum", {prediction, update}, {rows * config_.dim / 256, 1, 1});
  norm(w.outputNorm, prediction);
}

void HybridText::propose(CommandGraph &graph, const DraftHeadMatrix &head, const MetalBuffer &id, uint32_t allowMask,
                         float invTemperature, uint64_t seed, const MetalBuffer &draftLogits) const {
  requireBytes(id, 4, "proposal token");
  requireBytes(head.codes, uint64_t{head.outputs} * (head.inputs / 2), "draft head codes");
  requireBytes(head.scales, uint64_t{head.outputs} * (head.inputs / 32) * 2, "draft head scales");
  const bool writeLogits = static_cast<bool>(draftLogits);
  if (writeLogits) requireBytes(draftLogits, uint64_t{head.outputs} * 4, "draft logits");
  const uint32_t groups = (head.outputs + 63) / 64;
  const uint64_t bytes = uint64_t{groups} * 4;
  requireBytes(streams, bytes * 2, "proposal argmax scratch");
  auto values = backend_.view(streams, 0, bytes);
  auto indices = backend_.view(streams, bytes, bytes);
  const TextArgmaxParams p{head.inputs,
                           head.outputs,
                           1u,
                           allowMask,
                           invTemperature,
                           static_cast<uint32_t>(seed & 0xffffffffULL),
                           static_cast<uint32_t>(seed >> 32),
                           writeLogits ? 1u : 0u};
  graph.add("text_project_q4_argmax",
            {prediction, head.codes, head.scales, values, indices, writeLogits ? draftLogits : values}, p,
            {groups, 1, 1});
  graph.add("prediction_argmax_pairs", {values, indices, id}, TextArgmaxReduceParams{groups, 1u}, {1, 1, 1});
}

void HybridText::proposeBatch(CommandGraph &graph, const DraftHeadMatrix &head, const MetalBuffer &idsOut,
                              const MetalBuffer &rowParams, uint32_t rows, const MetalBuffer &draftLogits) const {
  if (!rows || rows > 8) throw std::invalid_argument("invalid proposal batch size");
  requireBytes(idsOut, uint64_t{rows} * 4, "proposal tokens");
  requireBytes(rowParams, uint64_t{rows} * sizeof(TextDraftRowParams), "proposal row params");
  requireBytes(head.codes, uint64_t{head.outputs} * (head.inputs / 2), "draft head codes");
  requireBytes(head.scales, uint64_t{head.outputs} * (head.inputs / 32) * 2, "draft head scales");
  const bool writeLogits = static_cast<bool>(draftLogits);
  if (writeLogits) requireBytes(draftLogits, uint64_t{rows} * head.outputs * 4, "batch draft logits");
  const uint32_t groups = (head.outputs + 63) / 64;
  const uint64_t bytes = uint64_t{rows} * groups * 4;
  requireBytes(streams, bytes * 2, "proposal batch argmax scratch");
  auto values = backend_.view(streams, 0, bytes);
  auto indices = backend_.view(streams, bytes, bytes);
  const TextArgmaxParams p{head.inputs, head.outputs, rows, 0u, 0.0f, 0u, 0u, writeLogits ? 1u : 0u};
  graph.add("text_project_q4_argmax_batch",
            {prediction, head.codes, head.scales, values, indices, writeLogits ? draftLogits : values, rowParams}, p,
            {groups, 1, 1});
  graph.add("prediction_argmax_pairs", {values, indices, idsOut}, TextArgmaxReduceParams{groups, rows}, {1, rows, 1});
}

void HybridText::projectArgmax(CommandGraph &graph, const TextMatrix &head, const MetalBuffer &in,
                               const MetalBuffer &idsOut, uint32_t rows, uint32_t allowMask) const {
  if (!rows || rows > 8) throw std::invalid_argument("invalid argmax row count");
  requireBytes(head.values, uint64_t{head.inputs} * head.outputs * 2, "argmax head");
  requireBytes(in, uint64_t{rows} * head.inputs * 2, "argmax input");
  requireBytes(idsOut, uint64_t{rows} * 4, "argmax ids");
  const uint32_t groups = (head.outputs + 63) / 64;
  const uint64_t bytes = uint64_t{rows} * groups * 4;
  requireBytes(streams, bytes * 2, "verify argmax scratch");
  auto values = backend_.view(streams, 0, bytes);
  auto indices = backend_.view(streams, bytes, bytes);
  const TextArgmaxParams p{head.inputs, head.outputs, rows, allowMask, 0.0f, 0u, 0u, 0u};
  graph.add("text_project_argmax", {in, head.values, values, indices}, p, {groups, 1, 1});
  graph.add("prediction_argmax_pairs", {values, indices, idsOut}, TextArgmaxReduceParams{groups, rows}, {1, rows, 1});
}

void HybridText::logitsArgmax(CommandGraph &graph, const MetalBuffer &logits, const MetalBuffer &rowMasks,
                              const MetalBuffer &idsOut, uint32_t rows, uint32_t outputs) const {
  if (!rows || rows > capacity_) throw std::invalid_argument("invalid logits argmax rows");
  requireBytes(logits, uint64_t{rows} * outputs * 4, "logits argmax input");
  requireBytes(rowMasks, uint64_t{rows} * 4, "logits argmax masks");
  requireBytes(idsOut, uint64_t{rows} * 4, "logits argmax ids");
  constexpr uint32_t groups = 256;
  const uint64_t bytes = uint64_t{rows} * groups * 4;
  requireBytes(streams, bytes * 2, "logits argmax scratch");
  auto values = backend_.view(streams, 0, bytes);
  auto indices = backend_.view(streams, bytes, bytes);
  graph.add("text_logits_row_argmax", {logits, rowMasks, values, indices},
            TextLogitsArgmaxParams{outputs, rows, groups}, {groups, rows, 1}, {256, 1, 1});
  graph.add("prediction_argmax_pairs", {values, indices, idsOut}, TextArgmaxReduceParams{groups, rows}, {1, rows, 1});
}

void HybridText::packVerifyIds(CommandGraph &graph, const MetalBuffer &anchorIds, const MetalBuffer &draftIds,
                               const MetalBuffer &meta, const MetalBuffer &targetIds, uint32_t lanes) const {
  if (!lanes || lanes > 8) throw std::invalid_argument("invalid verify pack lanes");
  graph.add("pack_verify_ids", {anchorIds, draftIds, meta, targetIds}, lanes, {1, 1, 1}, {32, 1, 1});
}

void HybridText::packMtpCacheRows(CommandGraph &graph, const MetalBuffer &targetIds, const MetalBuffer &batchReadout,
                                  const MetalBuffer &prevReadouts, const MetalBuffer &meta,
                                  const MetalBuffer &mtpTokens, const MetalBuffer &mtpHidden, uint32_t maxCount,
                                  uint32_t lanes) const {
  if (!lanes || !maxCount) throw std::invalid_argument("invalid MTP cache pack shape");
  graph.add("pack_mtp_cache_rows", {targetIds, batchReadout, prevReadouts, meta, mtpTokens, mtpHidden},
            TextPackCacheParams{config_.dim, lanes}, {maxCount, lanes, 1});
}

void HybridText::gatherRows(CommandGraph &graph, const MetalBuffer &src, const MetalBuffer &indices,
                            const MetalBuffer &dst, uint32_t count) const {
  if (!count) throw std::invalid_argument("invalid gather row count");
  graph.add("gather_bf16_rows", {src, indices, dst}, config_.dim, {count, 1, 1});
}

} // namespace splash::ops
