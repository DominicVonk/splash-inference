#include "ops/DeltaProduct.hpp"

#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace splash::ops {

void DeltaProduct::add(metal::CommandGraph &graph, const DeltaProductWeights &w, DeltaProductState &s,
                       const DeltaProductBuffers &b, uint32_t rows, bool capture, uint32_t heads,
                       float decayLowerBound) {
  const auto w3 = widthsFor(heads);
  const uint32_t qWidth = w3[0], kWidth = w3[1], vWidth = w3[2];
  const uint32_t outWidth = outputWidth(heads);
  const uint32_t packed = packedWidth(heads);
  const uint32_t gateOffset = qWidth + kWidth + vWidth;
  const uint32_t betaOffset = gateOffset + outWidth;
  const uint32_t decayOffset = betaOffset + heads * GDP_STEPS;
  if (!heads || !rows || rows > UINT32_MAX / kWidth - GDP_TAPS)
    throw std::invalid_argument("invalid delta product row count");
  const uint32_t snapshots = capture ? rows : 1;
  const uint32_t requiredSlots = std::max(snapshots, s.slot + 1);
  const bool usePacked = static_cast<bool>(b.packed);
  if (usePacked) requireBytes(b.packed, uint64_t{rows} * packed * 2, "delta packed projection");
  for (uint32_t i = 0; i < w3.size(); ++i) {
    const uint64_t width = w3[i];
    requireBytes(w.convolution[i], width * GDP_TAPS * 2, "delta convolution");
    requireBytes(s.history[i], width * (GDP_TAPS - 1) * 2 * requiredSlots, "delta carry");
    if (!usePacked) requireBytes(b.projected[i], width * rows * 2, "delta projection");
    requireBytes(b.convolved[i], width * rows * 4, "delta convolved");
  }
  requireBytes(w.logA, heads * 2, "delta log A");
  requireBytes(w.bias, heads * 2, "delta bias");
  requireBytes(w.norm, outWidth * 2, "delta norm");
  requireBytes(s.memory, stateBytesFor(heads) * requiredSlots, "delta state");
  const uint64_t rowHeads = uint64_t{rows} * heads;
  if (!usePacked) {
    requireBytes(b.strength, rowHeads * GDP_STEPS * 2, "delta strength");
    requireBytes(b.decay, rowHeads * 2, "delta decay");
    requireBytes(b.gate, rowHeads * GDP_VALUE * 2, "delta gate");
  }
  requireBytes(b.recurrent, rowHeads * GDP_VALUE * 4, "delta recurrent");
  requireBytes(b.output, rowHeads * GDP_VALUE * 2, "delta output");

  const uint32_t readSlot = s.slot;
  if (usePacked) {
    const DeltaConvParams p{rows, 0u, 0u, 1.0F / std::sqrt(float(GDP_KEY)), snapshots, readSlot, packed, 0u, heads};
    graph.add("delta_conv_qkv",
              {b.packed, s.history[0], s.history[1], s.history[2], w.convolution[0], w.convolution[1], w.convolution[2],
               b.convolved[0], b.convolved[1], b.convolved[2]},
              p, {heads + 2u * heads * GDP_STEPS, rows, 1}, {GDP_KEY, 1, 1});
    graph.add("delta_carry_qkv", {b.packed, s.history[0], s.history[1], s.history[2]}, p,
              {(qWidth + kWidth + vWidth) / 128u, 1, 1}, {128, 1, 1});
  } else {
    for (uint32_t i = 0; i < w3.size(); ++i) {
      const DeltaConvParams p{rows, w3[i], i == 2 ? GDP_VALUE : GDP_KEY,
                              i == 0 ? 1.0F / std::sqrt(float(GDP_KEY)) : i == 1 ? 1.0F : 0.0F, snapshots, readSlot,
                              w3[i], 0u, heads};
      graph.add("delta_conv", {b.projected[i], s.history[i], w.convolution[i], b.convolved[i]}, p,
                {p.width / p.head_width, rows, 1}, {p.head_width, 1, 1});
      graph.add("delta_carry", {b.projected[i], s.history[i]}, p, {p.width / 128, 1, 1}, {128, 1, 1});
    }
  }
  const DeltaScanParams scan{rows,
                             snapshots,
                             readSlot,
                             usePacked ? packed : heads * GDP_STEPS,
                             usePacked ? betaOffset : 0u,
                             usePacked ? packed : heads,
                             usePacked ? decayOffset : 0u,
                             heads,
                             decayLowerBound};
  graph.add("delta_product",
            {b.convolved[0], b.convolved[1], b.convolved[2], usePacked ? b.packed : b.strength,
             usePacked ? b.packed : b.decay, w.logA, w.bias, s.memory, b.recurrent},
            scan, {heads * (GDP_VALUE / 16u), 1, 1}, {128, 1, 1});
  const DeltaGateParams gateParams{usePacked ? packed : outWidth, usePacked ? gateOffset : 0u, heads};
  graph.add("delta_gate", {b.recurrent, usePacked ? b.packed : b.gate, w.norm, b.output}, gateParams,
            {rowHeads, 1, 1}, {GDP_VALUE, 1, 1});
  if (!capture) s.slot = 0;
}

void DeltaProduct::commit(DeltaProductState &state, uint32_t acceptedRows, uint32_t heads) {
  if (!acceptedRows) throw std::invalid_argument("empty verified prefix");
  const auto w3 = widthsFor(heads);
  requireBytes(state.memory, stateBytesFor(heads) * acceptedRows, "delta snapshot");
  for (uint32_t i = 0; i < w3.size(); ++i)
    requireBytes(state.history[i], w3[i] * (GDP_TAPS - 1) * 2 * acceptedRows, "delta snapshot");
  state.slot = acceptedRows - 1;
}

} // namespace splash::ops
