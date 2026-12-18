#include "model/NemoChonk.hpp"

#include "model/Model.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightImages.hpp"
#include "ops/HybridText.hpp"
#include "ops/Pixtral.hpp"
#include "ops/SparseSelect.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <optional>
#include <string>
#include <thread>
#include <variant>
#include <vector>

namespace splash::model {
namespace {

using metal::CommandGraph;
using metal::MetalBackend;
using metal::MetalBuffer;
using ops::TextMatrix;

struct NemoChonkConfig final {
  std::string_view family;
  std::string_view layers;
  ops::HybridTextConfig text;
  float decayLowerBound;
  uint64_t residentFloorBytes;
};

constexpr NemoChonkConfig kNanoConfig{
    .family = NemoChonk::family,
    .layers = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
    .text = {.dim = WIDE_WIDTH,
             .denseHidden = 12288,
             .sparseQueryHeads = SPARSE_QUERY_HEADS,
             .sparseIndexHeads = SPARSE_INDEX_HEADS,
             .gdpHeads = GDP_HEADS,
             .latentWidth = LATENT_WIDTH,
             .latentHidden = LATENT_HIDDEN,
             .routerBiasInLogits = false,
             .mtpShortcutMoe = true},
    .decayLowerBound = -INFINITY,
    .residentFloorBytes = 62ULL << 30,
};

constexpr NemoChonkConfig kFlashConfig{
    .family = NemoChonk::flashFamily,
    .layers = "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-",
    .text = {.dim = WIDE_WIDTH_FLASH,
             .denseHidden = 22528,
             .sparseQueryHeads = 32,
             .sparseIndexHeads = 8,
             .gdpHeads = 40,
             .latentWidth = LATENT_WIDTH_FLASH,
             .latentHidden = LATENT_HIDDEN_FLASH,
             .routerBiasInLogits = true,
             .mtpShortcutMoe = false},
    .decayLowerBound = -20.0f,
    .residentFloorBytes = 252ULL << 30,
};

struct Delta final {
  TextMatrix input, output;
  ops::DeltaProductWeights weights;
};

struct Mixer final {
  ops::WideReader reader;
  ops::WideWriter writer;
  std::variant<Delta, ops::SparseWeights> attention;
};

struct Shortcut final {
  ops::WideReader reader;
  ops::LatentWeights weights;
};

struct FeedForward final {
  ops::WideReader reader;
  ops::WideWriter writer;
  TextMatrix up, down;
  std::optional<Shortcut> shortcut;
};

struct Layer final {
  std::optional<Mixer> mixer;
  std::optional<FeedForward> ffn;
};

struct Weights final {
  MetalBuffer embedding;
  std::vector<Layer> layers;
  ops::WideReader readout;
  TextMatrix output;
  ops::DraftHeadMatrix draftOutput;
  ops::PredictionWeights predictor;
};

bool isNullOrNil(id value) { return !value || [value isKindOfClass:NSNull.class]; }

bool checkDsaSharing(id value, std::string_view layers) {
  if (isNullOrNil(value)) return true;
  if (![value isKindOfClass:NSString.class]) return false;
  NSArray<NSString *> *parts = [static_cast<NSString *>(value) componentsSeparatedByString:@","];
  if (parts.count != layers.size()) return false;
  for (size_t i = 0; i < layers.size(); ++i) {
    NSString *expected = layers[i] == '*' ? @"full" : @"off";
    if (![parts[i] isEqual:expected]) return false;
  }
  return true;
}

NemoChonkConfig parseParameters(const std::filesystem::path &directory, bool vision) {
  @autoreleasepool {
    NSData *data = [NSData dataWithContentsOfFile:@((directory / "params.json").c_str())];
    id root = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
    if (![root isKindOfClass:NSDictionary.class]) throw WeightStoreError("invalid NemoChonk params.json");
    const NemoChonkConfig *selected = nullptr;
    if ([root[@"dim"] isEqual:@(kNanoConfig.text.dim)]) selected = &kNanoConfig;
    else if ([root[@"dim"] isEqual:@(kFlashConfig.text.dim)]) selected = &kFlashConfig;
    if (!selected) throw WeightStoreError("unsupported NemoChonk checkpoint geometry");
    const NemoChonkConfig cfg = *selected;
    auto section = [&](NSString *key) -> NSDictionary * {
      if (![root[key] isKindOfClass:NSDictionary.class]) throw WeightStoreError("missing NemoChonk configuration");
      return root[key];
    };
    if (vision) {
      NSDictionary *v = section(@"vision_encoder");
      if (![v[@"image_token_id"] isEqual:@10] || ![v[@"image_break_token_id"] isEqual:@12] ||
          ![v[@"image_end_token_id"] isEqual:@13] || ![v[@"patch_size"] isEqual:@(ops::Pixtral::patch)] ||
          ![v[@"hidden_size"] isEqual:@(ops::Pixtral::hidden)] || ![v[@"num_hidden_layers"] isEqual:@30] ||
          ![v[@"num_attention_heads"] isEqual:@16] || ![v[@"intermediate_size"] isEqual:@(ops::Pixtral::intermediate)] ||
          ![v[@"max_image_size"] isEqual:@1540] || ![v[@"mm_projector_id"] isEqual:@"patch_merge"] ||
          ![v[@"spatial_merge_size"] isEqual:@2] || ![v[@"rope_theta"] isEqual:@10000] ||
          ![v[@"add_pre_mm_projector_layer_norm"] isEqual:@YES] || ![v[@"adapter_bias"] isEqual:@NO] ||
          ![v[@"projector_gelu_tanh_approximate"] isEqual:@YES])
        throw WeightStoreError("unsupported Pixtral configuration");
    }
    NSDictionary *index = section(@"dsa"), *delta = section(@"gdp"), *moe = section(@"moe");
    NSDictionary *mtp = section(@"mtp");
    id mtpIndex = mtp[@"dsa"];
    id mtpShortcut = mtp[@"shortcut_moe"];
    const bool mtpShortcutOk = cfg.text.mtpShortcutMoe ? [mtpShortcut isEqual:@YES]
                                                       : (isNullOrNil(mtpShortcut) || [mtpShortcut isEqual:@NO]);
    if (![mtpIndex isKindOfClass:NSDictionary.class] || ![mtp[@"n_layers"] isEqual:@1] ||
        ![mtp[@"depth"] isEqual:@(NemoChonk::predictionDepth)] || ![mtp[@"is_moe"] isEqual:@YES] ||
        ![mtp[@"norm_strategy"] isEqual:@"megatron"] || ![mtp[@"target_activation_layers"] isEqual:@"-1"] ||
        !mtpShortcutOk || ![mtp[@"nope"] isEqual:@"nope"] ||
        ![mtpIndex[@"fp8_kv_cache"] isEqual:@NO] || ![mtpIndex[@"fp8_indexer"] isEqual:@YES] ||
        ![mtpIndex[@"topk"] isEqual:@(SPARSE_KEYS)] || ![mtpIndex[@"head_dim"] isEqual:@(SPARSE_INDEX_WIDTH)] ||
        ![mtpIndex[@"n_heads"] isEqual:@(cfg.text.sparseIndexHeads)] || ![mtpIndex[@"norm_eps"] isEqual:@1e-6])
      throw WeightStoreError("unsupported NemoChonk predictor configuration");
    id decayObj = delta[@"decay"];
    if (![decayObj isKindOfClass:NSDictionary.class] || ![decayObj[@"activation"] isEqual:@"softplus"])
      throw WeightStoreError("unsupported NemoChonk decay configuration");
    id lowerBound = decayObj[@"lower_bound"];
    const bool decayBoundOk = std::isfinite(cfg.decayLowerBound)
                                  ? ([lowerBound isKindOfClass:NSNumber.class] &&
                                     static_cast<NSNumber *>(lowerBound).floatValue == cfg.decayLowerBound)
                                  : isNullOrNil(lowerBound);
    id routerBiasSpace = moe[@"router_bias_space"];
    const bool routerBiasOk = cfg.text.routerBiasInLogits
                                  ? [routerBiasSpace isEqual:@"logit"]
                                  : (isNullOrNil(routerBiasSpace) || [routerBiasSpace isEqual:@"score"]);
    if (![root[@"dim"] isEqual:@(cfg.text.dim)] || ![root[@"hidden_dim"] isEqual:@(cfg.text.denseHidden)] ||
        ![root[@"vocab_size"] isEqual:@(NemoChonk::vocabulary)] ||
        ![root[@"n_layers"] isEqual:@(cfg.layers.size())] || ![root[@"hybrid_layer_pattern"] isEqual:@(cfg.layers.data())] ||
        ![root[@"max_position_embeddings"] isEqual:@(NemoChonk::maximumContext)] ||
        ![root[@"head_dim"] isEqual:@(SPARSE_MQA_WIDTH)] || ![root[@"n_heads"] isEqual:@(cfg.text.sparseQueryHeads)] ||
        ![root[@"n_kv_heads"] isEqual:@1] || ![root[@"nope"] isEqual:@"nope"] ||
        ![root[@"norm_eps"] isEqual:@1e-5] || ![root[@"squared_relu_tanh_clamp_scale"] isEqual:@16] ||
        ![index[@"topk"] isEqual:@(SPARSE_KEYS)] || ![index[@"n_heads"] isEqual:@(cfg.text.sparseIndexHeads)] ||
        ![index[@"head_dim"] isEqual:@(SPARSE_INDEX_WIDTH)] || ![index[@"norm_eps"] isEqual:@1e-6] ||
        ![index[@"fp8_indexer"] isEqual:@YES] || ![index[@"fp8_kv_cache"] isEqual:@YES] ||
        !checkDsaSharing(index[@"sharing"], cfg.layers) ||
        ![delta[@"num_householder"] isEqual:@(GDP_STEPS)] || ![delta[@"conv_kernel_size"] isEqual:@(GDP_TAPS)] ||
        ![delta[@"n_qk_heads"] isEqual:@(cfg.text.gdpHeads)] || ![delta[@"n_v_heads"] isEqual:@(cfg.text.gdpHeads)] ||
        ![delta[@"qk_head_dim"] isEqual:@(GDP_KEY)] || ![delta[@"v_head_dim"] isEqual:@(GDP_VALUE)] || !decayBoundOk ||
        ![moe[@"num_experts"] isEqual:@(LATENT_EXPERTS)] || ![moe[@"num_experts_per_tok"] isEqual:@(LATENT_ROUTES)] ||
        ![moe[@"expert_latent_dim"] isEqual:@(cfg.text.latentWidth)] ||
        ![moe[@"expert_hidden_dim"] isEqual:@(cfg.text.latentHidden)] ||
        ![moe[@"routed_scale"] isEqual:@3.16] || ![moe[@"shortcut_moe_pos1"] isEqual:@YES] ||
        ![moe[@"expert_latent_rms_norm"] isEqual:@YES] || ![moe[@"renorm_strategy"] isEqual:@"NORMALIZED_SIGMOID"] ||
        !routerBiasOk)
      throw WeightStoreError("unsupported NemoChonk checkpoint geometry");
    return cfg;
  }
}

MetalBuffer shared(MetalBackend &backend, uint64_t bytes, std::string_view label) {
  return backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
}

// Inspection and loading walk the same tensor manifest. Only the latter
// allocates Metal buffers and reads payloads.
class Loader final {
public:
  Loader(const SafetensorsCheckpoint &source, const NemoChonkConfig &config, WeightImages *storage,
         MetalBackend *backend = nullptr)
      : source_(source), config_(config), storage_(storage), backend_(backend) {}

  Layer loadLayer(size_t i) const {
    const std::string p = "layers." + std::to_string(i) + ".";
    const auto &t = config_.text;
    Layer layer;
    if (config_.layers[i] != '-') {
      auto &m = layer.mixer.emplace();
      m.reader = reader(p + "attention_connection.reader.", p + "attention_norm.");
      m.writer = writer(p + "attention_connection.writer.");
      if (config_.layers[i] == 'M') m.attention = delta(p + "attention.");
      else m.attention = sparse(p + "attention.");
    }
    const bool routed = i + 1 < config_.layers.size() && config_.layers[i + 1] == 'E';
    if (config_.layers[i] == '-' || routed) {
      auto &ffn = layer.ffn.emplace();
      ffn.reader = reader(p + "ffn_connection.reader.", p + "ffn_norm.");
      ffn.writer = writer(p + "ffn_connection.writer.");
      const auto f = p + (routed ? "shared_experts." : "ffn.ffn.");
      const uint32_t hidden = routed ? t.latentHidden : t.denseHidden;
      ffn.up = matrix(f + "w1", hidden, t.dim);
      ffn.down = matrix(f + "w2", t.dim, hidden);
      if (routed)
        ffn.shortcut = Shortcut{reader(p + "shortcut_moe_reader.", p + "shortcut_moe_pre_norm."), latent(p)};
    }
    return layer;
  }

  ops::PixtralWeights vision() const {
    ops::PixtralWeights result;
    constexpr uint32_t width = ops::Pixtral::hidden, ff = ops::Pixtral::intermediate;
    const uint32_t dim = config_.text.dim;
    result.patches = tensor("vision_encoder.patch_conv.weight", {width, 3, 14, 14});
    result.inputNorm = tensor("vision_encoder.ln_pre.weight", {width});
    for (size_t i = 0; i < result.blocks.size(); ++i) {
      const auto p = "vision_encoder.transformer.layers." + std::to_string(i) + ".";
      auto attention = [&](const char *name) { return tensor(p + "attention." + name + ".weight", {width, width}); };
      result.blocks[i] = {tensor(p + "attention_norm.weight", {width}),
                          attention("wq"), attention("wk"), attention("wv"), attention("wo"),
                          tensor(p + "ffn_norm.weight", {width}),
                          tensor(p + "feed_forward.w1.weight", {ff, width}),
                          tensor(p + "feed_forward.w3.weight", {ff, width}),
                          tensor(p + "feed_forward.w2.weight", {width, ff})};
    }
    result.mergerNorm = tensor("pre_mm_projector_norm.weight", {width});
    result.merge = tensor("patch_merger.merging_layer.weight", {width, width * 4});
    result.adaptIn = tensor("vision_language_adapter.w_in.weight", {dim, width});
    result.adaptOut = tensor("vision_language_adapter.w_out.weight", {dim, dim});
    source_.checkUnchanged();
    return result;
  }

  Weights load() const {
    const auto &t = config_.text;
    Weights result;
    result.embedding = tensor("tok_embeddings.weight", {NemoChonk::vocabulary, t.dim});
    for (size_t i = 0; i < config_.layers.size(); ++i) {
      if (config_.layers[i] == 'E') continue;
      result.layers.push_back(loadLayer(i));
    }
    result.readout = reader("wide_residual_readout.", "norm.");
    result.output = matrix("output", NemoChonk::vocabulary, t.dim);
    result.draftOutput = draftHead("output", NemoChonk::vocabulary, t.dim);
    const std::string p = "mtp_layers.0.";
    auto norm = [&](const std::string &name) { return tensor(name + ".weight", {t.dim}); };
    MetalBuffer shortcutNorm = t.mtpShortcutMoe ? norm(p + "shortcut_moe_pre_norm") : MetalBuffer{};
    result.predictor = {norm("mtp_norm_e"), norm("mtp_norm_h"), matrix("mtp_linear", t.dim, 2 * t.dim),
                        norm(p + "attention_norm"), std::move(shortcutNorm), norm(p + "ffn_norm"),
                        norm("mtp_norm"), sparse(p + "attention."),
                        matrix(p + "shared_experts.w1", t.latentHidden, t.dim),
                        matrix(p + "shared_experts.w2", t.dim, t.latentHidden), latent(p)};
    source_.checkUnchanged();
    return result;
  }

private:
  const SafetensorsCheckpoint &source_;
  const NemoChonkConfig &config_;
  WeightImages *storage_;
  MetalBackend *backend_;

  const SourceTensor &require(const std::string &name, const std::vector<uint64_t> &shape, const char *type) const {
    const auto &t = source_.require(name);
    if (t.dtype != type || t.shape != shape) throw WeightStoreError("unexpected type or shape for " + name);
    return t;
  }

  MetalBuffer tensor(const std::string &name, const std::vector<uint64_t> &shape, const char *type = "BF16") const {
    const auto &t = require(name, shape, type);
    if (!storage_) return {};
    return storage_->loadBuffer(name, t.bytes, [&t](std::span<uint8_t> bytes, const MetalBuffer &) {
      t.read(0, bytes);
      t.file->checkUnchanged();
    });
  }

  TextMatrix matrix(const std::string &name, uint32_t out, uint32_t in) const {
    return {tensor(name + ".weight", {out, in}), out, in};
  }

  ops::DraftHeadMatrix draftHead(const std::string &name, uint32_t out, uint32_t in) const {
    const auto &t = require(name + ".weight", {out, in}, "BF16");
    if (!storage_) return {{}, {}, out, in};
    const uint64_t codeBytes = uint64_t{out} * (in / 2);
    const uint64_t scaleBytes = uint64_t{out} * (in / 32) * 2;
    auto combined = storage_->loadBuffer(
        name + ".draft_q4", codeBytes + scaleBytes,
        [&t, out, in, codeBytes](std::span<uint8_t> data, const MetalBuffer &) {
          std::vector<uint16_t> raw(uint64_t{out} * in);
          t.read(0, {reinterpret_cast<uint8_t *>(raw.data()), raw.size() * 2});
          t.file->checkUnchanged();
          auto *codes = data.data();
          auto *scales = reinterpret_cast<uint16_t *>(data.data() + codeBytes);
          const uint32_t blocks = in / 32;
          const uint32_t workers = std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
          auto quantizeRows = [&](uint32_t rBegin, uint32_t rEnd) {
            for (uint32_t r = rBegin; r < rEnd; ++r) {
              const uint16_t *src = raw.data() + uint64_t{r} * in;
              uint8_t *dstCode = codes + uint64_t{r} * (in / 2);
              uint16_t *dstScale = scales + uint64_t{r} * blocks;
              for (uint32_t b = 0; b < blocks; ++b) {
                float vals[32];
                float maxAbs = 0.0f;
                for (uint32_t k = 0; k < 32; ++k) {
                  uint32_t u = uint32_t{src[b * 32 + k]} << 16;
                  float f;
                  std::memcpy(&f, &u, sizeof(f));
                  vals[k] = f;
                  const float a = std::fabs(f);
                  if (a > maxAbs) maxAbs = a;
                }
                const float scale = maxAbs / 7.0f;
                uint32_t su;
                std::memcpy(&su, &scale, sizeof(su));
                su += 0x7fffu + ((su >> 16) & 1u);
                dstScale[b] = static_cast<uint16_t>(su >> 16);
                const float inv = maxAbs > 0.0f ? 7.0f / maxAbs : 0.0f;
                uint8_t *outBlk = dstCode + b * 16;
                for (uint32_t k = 0; k < 16; ++k) {
                  const int q0 = std::clamp<int>(static_cast<int>(std::lround(vals[2 * k] * inv)), -7, 7) + 8;
                  const int q1 = std::clamp<int>(static_cast<int>(std::lround(vals[2 * k + 1] * inv)), -7, 7) + 8;
                  outBlk[k] = static_cast<uint8_t>(q0 | (q1 << 4));
                }
              }
            }
          };
          std::vector<std::thread> threads;
          const uint32_t chunk = (out + workers - 1) / workers;
          for (uint32_t w = 0; w < workers; ++w) {
            const uint32_t b = w * chunk, e = std::min(out, b + chunk);
            if (b < e) threads.emplace_back(quantizeRows, b, e);
          }
          for (auto &th : threads) th.join();
        });
    return {backend_->view(combined, 0, codeBytes), backend_->view(combined, codeBytes, scaleBytes), out, in};
  }

  ops::WideReader reader(const std::string &p, const std::string &norm) const {
    return {tensor(p + "read_logit", {3}), tensor(norm + "weight", {config_.text.dim})};
  }

  ops::WideWriter writer(const std::string &p) const {
    return {tensor(p + "write_logit", {3}), tensor(p + "discount.retention_logit", {3})};
  }

  Delta delta(const std::string &p) const {
    Delta result;
    const uint32_t dim = config_.text.dim;
    const uint32_t heads = config_.text.gdpHeads;
    const auto widths = ops::DeltaProduct::widthsFor(heads);
    const uint32_t output = ops::DeltaProduct::outputWidth(heads);
    const uint32_t packed = ops::DeltaProduct::packedWidth(heads);
    std::array<const SourceTensor *, 6> parts{};
    for (uint32_t j = 0; j < 3; ++j) {
      const auto width = widths[j];
      const char key = "qkv"[j];
      parts[j] = &require(p + "w" + key + ".weight", {width, dim}, "BF16");
      result.weights.convolution[j] = tensor(p + key + "_conv1d.weight", {width, GDP_TAPS});
    }
    parts[3] = &require(p + "wo_gate.weight", {output, dim}, "BF16");
    parts[4] = &require(p + "w_beta.weight", {heads * GDP_STEPS, dim}, "BF16");
    parts[5] = &require(p + "w_decay.weight", {heads, dim}, "BF16");
    if (storage_) {
      const uint64_t packedBytes = uint64_t{packed} * dim * 2;
      result.input = {
          storage_->loadBuffer(p + "in_proj.weight", packedBytes,
                               [parts, &source = source_](std::span<uint8_t> data, const MetalBuffer &) {
                                 uint64_t off = 0;
                                 for (const auto *part : parts) {
                                   part->read(0, data.subspan(off, part->bytes));
                                   off += part->bytes;
                                 }
                                 std::memset(data.data() + off, 0, data.size() - off);
                                 source.checkUnchanged();
                               }),
          packed, dim};
    } else {
      result.input = {{}, packed, dim};
    }
    result.weights.logA = tensor(p + "decay.A_log", {heads});
    result.weights.bias = tensor(p + "decay.dt_bias", {heads});
    result.weights.norm = tensor(p + "o_norm.weight", {output});
    result.output = matrix(p + "wo", dim, output);
    return result;
  }

  ops::SparseWeights sparse(const std::string &p) const {
    const auto ix = p + "indexer.";
    const auto &t = config_.text;
    const uint32_t query = t.sparseQueryHeads * SPARSE_MQA_WIDTH;
    return {matrix(p + "wq", query, t.dim), matrix(p + "wk", SPARSE_MQA_WIDTH, t.dim),
            matrix(p + "wv", SPARSE_MQA_WIDTH, t.dim), matrix(p + "wo", t.dim, query),
            matrix(ix + "wq_b", t.sparseIndexHeads * SPARSE_INDEX_WIDTH, t.dim),
            matrix(ix + "wk", SPARSE_INDEX_WIDTH, t.dim), matrix(ix + "weights_proj", t.sparseIndexHeads, t.dim),
            tensor(ix + "q_input_norm.weight", {t.dim}), tensor(ix + "q_input_norm.bias", {t.dim}),
            tensor(ix + "k_norm.weight", {SPARSE_INDEX_WIDTH}), tensor(ix + "k_norm.bias", {SPARSE_INDEX_WIDTH})};
  }

  ops::ExpertMatrix experts(const std::string &p, const std::string &name, uint32_t out, uint32_t in) const {
    auto bank = [&](const char *suffix, uint32_t columns) {
      std::vector<const SourceTensor *> tensors;
      for (uint32_t i = 0; i < LATENT_EXPERTS; ++i) {
        const auto key = p + "experts." + std::to_string(i) + "." + name + suffix;
        tensors.push_back(&require(key, {out, columns}, "U8"));
      }
      if (!storage_) return MetalBuffer{};
      const uint64_t bytes = uint64_t{out} * columns;
      return storage_->loadBuffer(p + name + suffix, bytes * LATENT_EXPERTS,
          [tensors = std::move(tensors), bytes, &source = source_](std::span<uint8_t> data, const MetalBuffer &) {
            for (const auto *tensor : tensors) {
              tensor->read(0, data.first(bytes));
              data = data.subspan(bytes);
            }
            source.checkUnchanged();
          });
    };
    return {bank(".weight", in / 2), bank(".weight_scale", in / 32)};
  }

  ops::LatentWeights latent(const std::string &p) const {
    const auto &t = config_.text;
    return {matrix(p + "gate", LATENT_EXPERTS, t.dim), matrix(p + "routed_expert_down_proj", t.latentWidth, t.dim),
            matrix(p + "routed_expert_up_proj", t.dim, t.latentWidth), tensor(p + "router_biases", {LATENT_EXPERTS}, "F32"),
            tensor(p + "routed_expert_norm.weight", {t.latentWidth}),
            experts(p, "w1", t.latentHidden, t.latentWidth), experts(p, "w2", t.latentWidth, t.latentHidden)};
  }
};

} // namespace

std::string_view NemoChonk::inspect(const std::filesystem::path &directory, bool vision) {
  const auto config = parseParameters(directory, vision);
  const SafetensorsCheckpoint source(directory, SourceContents::Headers);
  Loader(source, config, nullptr).load();
  if (vision) Loader(source, config, nullptr).vision();
  return config.family;
}

uint64_t NemoChonk::requiredBytes(const std::filesystem::path &directory, uint32_t context) {
  const auto config = parseParameters(directory, false);
  const uint32_t sparseLayers = static_cast<uint32_t>(std::ranges::count(config.layers, '*'));
  return config.residentFloorBytes + pageCount(context) * pageBytes(sparseLayers);
}

struct NemoChonk::Impl final {
  MetalBackend &backend;
  NemoChonkConfig config;
  SafetensorsCheckpoint source;
  WeightImages storage;
  uint32_t context, capacity, rowBytes, used = 0;
  Weights weights;
  ops::HybridText text;
  MetalBuffer ids, greedyIds, logits, draftLogitsBuf, readout;
  struct ImageRow {
    uint32_t offset, count;
    MetalBuffer embeddings;
  };
  std::unique_ptr<ops::Pixtral> encoder;
  std::vector<ImageRow> images;
  bool predict = false;
  uint32_t tail = 0, logitRow = 0, pending = 0;
  static constexpr uint32_t verifyRows = 1 + predictionDepth;
  std::vector<ops::DeltaProductState> states;
  std::vector<ops::SparseHistory> history;

  Impl(MetalBackend &device, const std::filesystem::path &directory, uint32_t window, uint32_t rows, uint32_t imagePatches)
      : backend(device), config(parseParameters(directory, imagePatches != 0)), source(directory), storage(device, {}),
        context(window), capacity(rows), rowBytes(config.text.dim * 2), text(backend, rows, window, config.text) {
    Loader(source, config, nullptr).load();
    if (imagePatches) {
      Loader(source, config, nullptr).vision();
      encoder = std::make_unique<ops::Pixtral>(backend, Loader(source, config, &storage).vision(), imagePatches,
                                               config.text.dim);
    }
    weights = Loader(source, config, &storage, &backend).load();
    ids = shared(backend, rows * 4, "token IDs");
    greedyIds = shared(backend, verifyRows * 4, "greedy verify IDs");
    logits = shared(backend, verifyRows * vocabulary * 4, "output logits");
    draftLogitsBuf = shared(backend, predictionDepth * vocabulary * 4, "draft logits");
    readout = shared(backend, (rows + 1) * rowBytes, "target readouts");
    const auto gdpWidths = ops::DeltaProduct::widthsFor(config.text.gdpHeads);
    const uint64_t gdpStateBytes = ops::DeltaProduct::stateBytesFor(config.text.gdpHeads);
    for (const auto &layer : weights.layers) {
      if (!layer.mixer) continue;
      if (std::holds_alternative<Delta>(layer.mixer->attention)) {
        auto &s = states.emplace_back();
        for (uint32_t j = 0; j < 3; ++j)
          s.history[j] = shared(backend, verifyRows * (GDP_TAPS - 1) * gdpWidths[j] * 2, "delta carry");
        s.memory = shared(backend, verifyRows * gdpStateBytes, "delta memory");
      }
    }
    const uint64_t positions = uint64_t{pageCount(context)} * kv::kPageTokens;
    // Idle release gives the KV back with the weights. Every visible row
    // is overwritten by the next request before it is read.
    auto cache = [&](const char *name, uint64_t size) {
      return storage.loadBuffer(name, size, [](std::span<uint8_t>, const MetalBuffer &) {});
    };
    const size_t targetSparse = static_cast<size_t>(std::ranges::count(config.layers, '*'));
    for (size_t i = 0; i < targetSparse; ++i)
      history.push_back({cache("sparse keys", positions * SPARSE_MQA_WIDTH),
                         cache("sparse key scales", positions * (SPARSE_MQA_WIDTH / 128u)),
                         cache("sparse values", positions * SPARSE_MQA_WIDTH),
                         cache("sparse value scales", positions * (SPARSE_MQA_WIDTH / 128u)),
                         cache("index keys", positions * SPARSE_INDEX_WIDTH),
                         cache("index scales", positions)});
    history.push_back({cache("predictor keys", positions * SPARSE_MQA_WIDTH * 2), {},
                       cache("predictor values", positions * SPARSE_MQA_WIDTH * 2), {},
                       cache("predictor index", positions * SPARSE_INDEX_WIDTH),
                       cache("predictor index scales", positions)});
    reset();
  }

  void reset() {
    for (auto &s : states) {
      for (const auto &h : s.history) std::memset(h.contents(), 0, h.sizeBytes());
      std::memset(s.memory.contents(), 0, s.memory.sizeBytes());
      s.slot = 0;
    }
    used = tail = logitRow = pending = 0;
  }

  void recurrent(CommandGraph &graph, const Delta &d, ops::DeltaProductState &state, uint32_t rows) {
    const auto &b = text.delta;
    text.project(graph, d.input, text.input, b.packed, rows);
    ops::DeltaProduct::add(graph, d.weights, state, b, rows, pending != 0, config.text.gdpHeads, config.decayLowerBound);
    text.project(graph, d.output, b.output, text.update, rows);
  }

  metal::CommandTicket forward(std::span<const uint32_t> tokens, bool last, metal::CommandCompletion completion,
                               uint32_t proposals = 0, DraftOptions options = {}) {
    const uint32_t rows = static_cast<uint32_t>(tokens.size()) + proposals;
    pending = proposals;
    std::memcpy(ids.contents(), tokens.data(), tokens.size_bytes());
    CommandGraph graph;
    if (predict && used) {
      auto *base = static_cast<uint8_t *>(readout.contents());
      std::memcpy(base, base + tail * rowBytes, rowBytes);
      const bool sampledDraft = options.invTemperature > 0.0f;
      const uint32_t draftMask = options.allowMask ? options.allowMask : TEXT_ALLOW_ALL;
      for (uint32_t j = 0; j < proposals; ++j) {
        text.predict(graph, weights.predictor, history.back(), backend.view(ids, j * 4, 4), weights.embedding,
                     j ? text.prediction : readout, used - 1 + j, 1, false);
        MetalBuffer dLogits = sampledDraft
                                  ? backend.view(draftLogitsBuf, uint64_t{j} * vocabulary * 4, uint64_t{vocabulary} * 4)
                                  : MetalBuffer{};
        text.propose(graph, weights.draftOutput, backend.view(ids, (j + 1) * 4, 4), draftMask, options.invTemperature,
                     options.seed + uint64_t{j} * 0x9e3779b97f4a7c15ULL, dLogits);
      }
    }
    text.embed(graph, ids, weights.embedding, rows);
    for (const auto &image : images) {
      const auto begin = std::max(used, image.offset);
      const auto end = std::min(used + rows, image.offset + image.count);
      if (begin >= end) continue;
      auto part = backend.view(image.embeddings, (begin - image.offset) * rowBytes, (end - begin) * rowBytes);
      ops::Pixtral::inject(graph, part, text.streams, begin - used, end - begin, config.text.dim);
    }
    size_t stateIndex = 0, historyIndex = 0;
    for (const auto &layer : weights.layers) {
      // The routed path reads before the mixer, the shared path after it.
      if (layer.ffn && layer.ffn->shortcut)
        text.read(graph, layer.ffn->shortcut->reader, text.shortcut, rows);
      if (layer.mixer) {
        const auto &m = *layer.mixer;
        text.read(graph, m.reader, text.input, rows);
        if (const auto *d = std::get_if<Delta>(&m.attention))
          recurrent(graph, *d, states.at(stateIndex++), rows);
        else
          text.attention(graph, std::get<ops::SparseWeights>(m.attention), history.at(historyIndex++), used, rows);
        text.write(graph, m.writer, rows);
      }
      if (layer.ffn) {
        const auto &ffn = *layer.ffn;
        text.read(graph, ffn.reader, text.input, rows);
        text.dense(graph, ffn.up, ffn.down, rows);
        if (ffn.shortcut) text.routed(graph, ffn.shortcut->weights, rows);
        text.write(graph, ffn.writer, rows);
      }
    }
    tail = rows;
    logitRow = 0;
    auto hidden = backend.view(readout, rowBytes, rows * rowBytes);
    if (last || predict) text.read(graph, weights.readout, hidden, rows);
    if (last) {
      if (proposals && options.allowMask && options.invTemperature == 0.0f) {
        text.projectArgmax(graph, weights.output, hidden, greedyIds, proposals + 1, options.allowMask);
      } else {
        if (!proposals) hidden = backend.view(readout, rows * rowBytes, rowBytes);
        text.project(graph, weights.output, hidden, logits, proposals + 1, true);
      }
    }
    // Position t of the predictor consumes target[t] and token[t+1].
    // Rebuild its speculative keys with the actual target readouts.
    const uint32_t skip = used ? 0 : 1;
    if (predict && rows > skip) {
      const uint32_t count = rows - skip;
      text.predict(graph, weights.predictor, history.back(), backend.view(ids, skip * 4, count * 4), weights.embedding,
                   backend.view(readout, skip * rowBytes, count * rowBytes), used + skip - 1, count, true);
    }
    auto ticket = backend.submitCommandAsync(graph.dispatches(), std::move(completion));
    used += rows;
    return ticket;
  }
};

NemoChonk::NemoChonk(MetalBackend &backend, const std::filesystem::path &directory, uint32_t context, uint32_t chunk,
                     uint32_t imagePatches)
    : impl_(std::make_unique<Impl>(backend, directory, context, chunk, imagePatches)) {}

NemoChonk::~NemoChonk() = default;
WeightMemory &NemoChonk::weightMemory() noexcept { return impl_->storage; }
uint64_t NemoChonk::visionArenaBytes() const noexcept { return impl_->encoder ? impl_->encoder->arenaBytes() : 0; }

void NemoChonk::reset(bool predict) {
  dropImages();
  impl_->reset();
  impl_->predict = predict;
}

void NemoChonk::dropImages() { impl_->images.clear(); }

void NemoChonk::prepareImages(const ModelRequest &request) {
  auto &model = *impl_;
  auto &backend = model.backend;
  auto pixels = request.imagePixels;
  for (const auto &image : request.images) {
    const auto bytes = image.pixelBytes(imagePatchPixels);
    const auto width = image.gridWidth / 2, height = image.gridHeight / 2;
    if (!model.encoder || image.pixelsOmitted || pixels.size() < bytes ||
        uint64_t{image.offset} + image.tokens + height > request.prompt.size())
      throw std::invalid_argument("invalid Pixtral image span");
    const auto input = shared(backend, bytes, "Pixtral image");
    std::memcpy(input.contents(), pixels.data(), bytes);
    pixels = pixels.subspan(bytes);
    const auto output = shared(backend, image.tokens * model.rowBytes, "image embeddings");
    CommandGraph graph;
    model.encoder->encode(graph, image.grid(), input, output);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    // Each grid row has its own separator. Those positions keep the text
    // embedding even when the row straddles two prefill commands.
    for (uint32_t y = 0; y < height; ++y) {
      const auto start = image.offset + y * (width + 1);
      const auto row = request.prompt.subspan(start, width);
      if (!std::ranges::all_of(row, [](uint32_t id) { return id == 10; }) ||
          request.prompt[start + width] != (y + 1 == height ? 13u : 12u))
        throw std::invalid_argument("invalid Pixtral image markers");
      model.images.push_back({start, width, backend.view(output, y * width * model.rowBytes, width * model.rowBytes)});
    }
  }
}

uint32_t NemoChonk::length() const noexcept { return impl_->used; }

std::span<const float> NemoChonk::append(std::span<const uint32_t> tokens) {
  if (tokens.empty() || tokens.size() > impl_->context - impl_->used)
    throw std::invalid_argument("Nano input outside the context window");
  if (std::any_of(tokens.begin(), tokens.end(), [](auto id) { return id >= vocabulary; }))
    throw std::invalid_argument("Nano token outside the vocabulary");
  while (!tokens.empty()) {
    const auto part = tokens.first(std::min<size_t>(impl_->capacity, tokens.size()));
    tokens = tokens.subspan(part.size());
    static_cast<void>(impl_->forward(part, tokens.empty(), {}).wait());
  }
  return logits();
}

metal::CommandTicket NemoChonk::submit(std::span<const uint32_t> tokens, bool last, std::span<const uint32_t> pages,
                                       metal::CommandCompletion completion, uint32_t proposals, DraftOptions options) {
  if (impl_->pending || proposals > predictionDepth ||
      (proposals && (!impl_->predict || !length() || !last || tokens.size() != 1)))
    throw std::invalid_argument("invalid prediction command");
  const size_t rows = tokens.size() + proposals;
  const size_t count = (length() + rows + kv::kPageTokens - 1) / kv::kPageTokens;
  if (tokens.empty() || rows > impl_->capacity || rows > impl_->context - length() ||
      pages.size() < count || std::ranges::any_of(tokens, [](uint32_t token) { return token >= vocabulary; }))
    throw std::invalid_argument("invalid Nano command");
  pages = pages.first(count);
  if (std::ranges::any_of(pages, [&](uint32_t p) { return p >= pageCount(impl_->context); }))
    throw std::invalid_argument("invalid Nano cache page");
  std::memcpy(impl_->text.pages.contents(), pages.data(), pages.size_bytes());
  return impl_->forward(tokens, last, std::move(completion), proposals, options);
}

std::span<const float> NemoChonk::logits() const {
  return {static_cast<const float *>(impl_->logits.contents()) + impl_->logitRow * vocabulary, vocabulary};
}

uint32_t NemoChonk::proposal(uint32_t index) const {
  if (index >= impl_->pending) throw std::out_of_range("prediction index");
  return static_cast<const uint32_t *>(impl_->ids.contents())[index + 1];
}

uint32_t NemoChonk::verifiedArgmax(uint32_t index) const {
  if (index > impl_->pending) throw std::out_of_range("verification argmax index");
  return static_cast<const uint32_t *>(impl_->greedyIds.contents())[index];
}

std::span<const float> NemoChonk::verifiedLogits(uint32_t index) const {
  if (index >= impl_->pending) throw std::out_of_range("verification index");
  return {static_cast<const float *>(impl_->logits.contents()) + index * vocabulary, vocabulary};
}

std::span<const float> NemoChonk::draftLogits(uint32_t index) const {
  if (index >= impl_->pending) throw std::out_of_range("draft logits index");
  return {static_cast<const float *>(impl_->draftLogitsBuf.contents()) + index * vocabulary, vocabulary};
}

void NemoChonk::commit(uint32_t acceptedProposals) {
  if (!impl_->pending || acceptedProposals > impl_->pending)
    throw std::invalid_argument("invalid verified prefix");
  for (auto &state : impl_->states)
    ops::DeltaProduct::commit(state, acceptedProposals + 1, impl_->config.text.gdpHeads);
  impl_->used -= impl_->pending - acceptedProposals;
  impl_->tail = acceptedProposals + 1;
  impl_->logitRow = acceptedProposals;
  impl_->pending = 0;
}

uint64_t NemoChonk::pageBytes() const noexcept {
  return pageBytes(static_cast<uint32_t>(std::ranges::count(impl_->config.layers, '*')));
}

uint64_t NemoChonk::pageBytes(uint32_t targetSparseLayers) {
  const uint64_t targetPerToken = 2 * (SPARSE_MQA_WIDTH + SPARSE_MQA_WIDTH / 128u) + SPARSE_INDEX_WIDTH + 1u;
  const uint64_t predictorPerToken = 2 * SPARSE_MQA_WIDTH * 2 + SPARSE_INDEX_WIDTH + 1u;
  return kv::kPageTokens * (uint64_t{targetSparseLayers} * targetPerToken + predictorPerToken);
}

void NemoChonk::copyPage(uint32_t from, uint32_t to) {
  if (std::max(from, to) >= pageCount(impl_->context)) throw std::out_of_range("Nano cache page");
  for (auto &layer : impl_->history)
    for (const auto &buffer :
         {layer.keys, layer.keyScales, layer.values, layer.valueScales, layer.index, layer.indexScales}) {
      if (!buffer) continue;
      auto *base = static_cast<uint8_t *>(buffer.contents());
      const size_t bytes = buffer.sizeBytes() / pageCount(impl_->context);
      std::memmove(base + to * bytes, base + from * bytes, bytes);
    }
}

void NemoChonk::clearPage(uint32_t page) {
  if (page >= pageCount(impl_->context)) throw std::out_of_range("Nano cache page");
  for (auto &layer : impl_->history)
    for (const auto &buffer :
         {layer.keys, layer.keyScales, layer.values, layer.valueScales, layer.index, layer.indexScales}) {
      if (!buffer) continue;
      const size_t bytes = buffer.sizeBytes() / pageCount(impl_->context);
      std::memset(static_cast<uint8_t *>(buffer.contents()) + page * bytes, 0, bytes);
    }
}

} // namespace splash::model
