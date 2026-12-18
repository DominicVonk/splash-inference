#include "metal/abi/DeltaProduct.h"

using namespace metal;

// Input rows follow the previous chunk's last three raw projection rows.
// Round the convolution's SiLU output before normalizing the query and keys.
kernel void delta_conv(device const bfloat *x [[buffer(0)]],
                       device const bfloat *history [[buffer(1)]],
                       device const bfloat *weights [[buffer(2)]],
                       device float *out [[buffer(3)]],
                       constant DeltaConvParams &p [[buffer(4)]],
                       uint2 group [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint column = group.x * p.head_width + tid;
  float sum = 0;
  for (uint j = 0; j < GDP_TAPS; ++j) {
    const uint row = group.y + j;
    const float value = row < GDP_TAPS - 1
                            ? float(history[(p.read_slot * (GDP_TAPS - 1) + row) * p.width + column])
                            : float(x[ulong(row - (GDP_TAPS - 1)) * p.input_stride + p.input_offset + column]);
    sum += value * float(weights[column * GDP_TAPS + j]);
  }
  float value = float(bfloat(sum / (1.0f + exp(-sum))));
  if (p.query_scale != 0.0f) {
    threadgroup float partial[GDP_KEY / 32];
    const float square = simd_sum(value * value);
    if (!lane) partial[sg] = square;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float norm = partial[0] + partial[1] + partial[2] + partial[3];
    value *= p.query_scale * rsqrt(norm + 1e-6f);
  }
  out[ulong(group.y) * p.width + column] = value;
}

// A thread owns all taps of a column and stages the prior carry in registers
// before overwriting snapshot slots.
kernel void delta_carry(device const bfloat *x [[buffer(0)]],
                        device bfloat *history [[buffer(1)]],
                        constant DeltaConvParams &p [[buffer(2)]],
                        uint column [[thread_position_in_grid]]) {
  bfloat carry[GDP_TAPS - 1];
  for (uint j = 0; j < GDP_TAPS - 1; ++j)
    carry[j] = history[(p.read_slot * (GDP_TAPS - 1) + j) * p.width + column];
  for (uint slot = 0; slot < p.snapshots; ++slot) {
    const uint end = p.rows - p.snapshots + 1 + slot;
    for (uint j = 0; j < GDP_TAPS - 1; ++j) {
      const uint row = end + j;
      history[(slot * (GDP_TAPS - 1) + j) * p.width + column] =
          row < GDP_TAPS - 1 ? carry[row]
                             : x[ulong(row - (GDP_TAPS - 1)) * p.input_stride + p.input_offset + column];
    }
  }
}

// Fused Q/K/V depthwise convolution + SiLU + L2 norm over the packed GDP input
// buffer (1 dispatch per layer instead of 3). Grid.x = heads * (1 + 2 * GDP_STEPS).
kernel void delta_conv_qkv(device const bfloat *packed [[buffer(0)]],
                           device const bfloat *hist_q [[buffer(1)]],
                           device const bfloat *hist_k [[buffer(2)]],
                           device const bfloat *hist_v [[buffer(3)]],
                           device const bfloat *w_q [[buffer(4)]],
                           device const bfloat *w_k [[buffer(5)]],
                           device const bfloat *w_v [[buffer(6)]],
                           device float *out_q [[buffer(7)]],
                           device float *out_k [[buffer(8)]],
                           device float *out_v [[buffer(9)]],
                           constant DeltaConvParams &p [[buffer(10)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint kQHeads = p.heads;
  const uint kKHeads = p.heads * GDP_STEPS;
  const uint q_width = p.heads * GDP_KEY;
  const uint k_width = kKHeads * GDP_KEY;
  const uint v_width = kKHeads * GDP_VALUE;
  const uint packed_stride = p.input_stride;
  device const bfloat *history;
  device const bfloat *weights;
  device float *out;
  uint width, input_offset, column;
  float q_scale;
  if (group.x < kQHeads) {
    history = hist_q; weights = w_q; out = out_q;
    width = q_width; input_offset = 0u;
    column = group.x * GDP_KEY + tid;
    q_scale = p.query_scale;
  } else if (group.x < kQHeads + kKHeads) {
    history = hist_k; weights = w_k; out = out_k;
    width = k_width; input_offset = q_width;
    column = (group.x - kQHeads) * GDP_KEY + tid;
    q_scale = 1.0f;
  } else {
    if (tid >= GDP_VALUE) return;
    history = hist_v; weights = w_v; out = out_v;
    width = v_width; input_offset = q_width + k_width;
    column = (group.x - kQHeads - kKHeads) * GDP_VALUE + tid;
    q_scale = 0.0f;
  }
  float sum = 0.0f;
  for (uint j = 0; j < GDP_TAPS; ++j) {
    const uint row = group.y + j;
    const float val = row < GDP_TAPS - 1
                          ? float(history[(p.read_slot * (GDP_TAPS - 1) + row) * width + column])
                          : float(packed[ulong(row - (GDP_TAPS - 1)) * packed_stride + input_offset + column]);
    sum += val * float(weights[column * GDP_TAPS + j]);
  }
  float value = float(bfloat(sum / (1.0f + exp(-sum))));
  if (q_scale != 0.0f) {
    threadgroup float partial[GDP_KEY / 32];
    const float square = simd_sum(value * value);
    if (!lane) partial[sg] = square;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float norm = partial[0] + partial[1] + partial[2] + partial[3];
    value *= q_scale * rsqrt(norm + 1e-6f);
  }
  out[ulong(group.y) * width + column] = value;
}

// Fused Q/K/V carry update over the packed GDP input buffer (1 dispatch instead of 3).
kernel void delta_carry_qkv(device const bfloat *packed [[buffer(0)]],
                            device bfloat *hist_q [[buffer(1)]],
                            device bfloat *hist_k [[buffer(2)]],
                            device bfloat *hist_v [[buffer(3)]],
                            constant DeltaConvParams &p [[buffer(4)]],
                            uint gcol [[thread_position_in_grid]]) {
  const uint q_width = p.heads * GDP_KEY;
  const uint k_width = p.heads * GDP_STEPS * GDP_KEY;
  const uint v_width = p.heads * GDP_STEPS * GDP_VALUE;
  const uint packed_stride = p.input_stride;
  device bfloat *history;
  uint width, input_offset, column;
  if (gcol < q_width) {
    history = hist_q; width = q_width; input_offset = 0u; column = gcol;
  } else if (gcol < q_width + k_width) {
    history = hist_k; width = k_width; input_offset = q_width; column = gcol - q_width;
  } else {
    history = hist_v; width = v_width; input_offset = q_width + k_width; column = gcol - q_width - k_width;
  }
  bfloat carry[GDP_TAPS - 1];
  for (uint j = 0; j < GDP_TAPS - 1; ++j)
    carry[j] = history[(p.read_slot * (GDP_TAPS - 1) + j) * width + column];
  for (uint slot = 0; slot < p.snapshots; ++slot) {
    const uint end = p.rows - p.snapshots + 1 + slot;
    for (uint j = 0; j < GDP_TAPS - 1; ++j) {
      const uint row = end + j;
      history[(slot * (GDP_TAPS - 1) + j) * width + column] =
          row < GDP_TAPS - 1 ? carry[row]
                             : packed[ulong(row - (GDP_TAPS - 1)) * packed_stride + input_offset + column];
    }
  }
}

// Threadgroup-staged Gated DeltaProduct recurrence: each 128-thread group owns
// 16 value rows of one head (8 lanes x 16 keys = 128 per value row, 3 shuffles
// per dot product). Blocks of 4 tokens keep threadgroup memory at 8.8 KiB so
// 3 threadgroups run concurrently per core.
constant constexpr uint kDeltaBlock = 4;
constant constexpr uint kDeltaRows = 16;

struct DeltaStage {
  alignas(16) float k[kDeltaBlock * GDP_STEPS * GDP_KEY];
  alignas(16) float q[kDeltaBlock * GDP_KEY];
  alignas(16) float v[kDeltaBlock * GDP_STEPS * kDeltaRows];
  float decay[kDeltaBlock];
  float beta[kDeltaBlock * GDP_STEPS];
};

kernel void delta_product(device const float4 *query [[buffer(0)]],
                          device const float4 *key [[buffer(1)]],
                          device const float *value [[buffer(2)]],
                          device const bfloat *strength [[buffer(3)]],
                          device const bfloat *decay [[buffer(4)]],
                          device const bfloat *log_a [[buffer(5)]],
                          device const bfloat *bias [[buffer(6)]],
                          device float4 *state [[buffer(7)]],
                          device float *out [[buffer(8)]],
                          constant DeltaScanParams &p [[buffer(9)]],
                          uint group [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup DeltaStage stage;
  constexpr uint kGroupsPerHead = GDP_VALUE / kDeltaRows;
  const uint gdp_heads = p.heads;
  const uint state_quads = (gdp_heads * GDP_VALUE) * GDP_KEY / 4;
  const uint head = group / kGroupsPerHead;
  const uint v_base = (group % kGroupsPerHead) * kDeltaRows;
  const uint v_local = sg * 4 + (lane >> 3);
  const uint v = v_base + v_local;
  const uint k_lane = lane & 7u;
  const uint state_quad = (head * GDP_VALUE + v) * (GDP_KEY / 4) + k_lane * 4;

  float4 m0 = state[ulong(p.read_slot) * state_quads + state_quad + 0];
  float4 m1 = state[ulong(p.read_slot) * state_quads + state_quad + 1];
  float4 m2 = state[ulong(p.read_slot) * state_quads + state_quad + 2];
  float4 m3 = state[ulong(p.read_slot) * state_quads + state_quad + 3];

  const float a = -exp(float(log_a[head]));
  const float b_head = float(bias[head]);
  const uint snap_start = p.rows - p.snapshots;

  for (uint start = 0; start < p.rows; start += kDeltaBlock) {
    const uint count = min(kDeltaBlock, p.rows - start);

    // Stage keys: count * 3 * 32 float4s (up to 768 float4s across 128 threads).
    for (uint i = tid; i < count * GDP_STEPS * 32; i += 128) {
      const uint t = i / (GDP_STEPS * 32);
      const uint rem = i % (GDP_STEPS * 32);
      const uint j = rem / 32;
      const uint q_idx = rem % 32;
      const ulong step = (ulong(start + t) * gdp_heads + head) * GDP_STEPS + j;
      reinterpret_cast<threadgroup float4 *>(stage.k)[i] = key[step * 32 + q_idx];
    }
    // Stage queries: count * 32 float4s (up to 256 float4s).
    for (uint i = tid; i < count * 32; i += 128) {
      const uint t = i / 32;
      const uint q_idx = i % 32;
      const ulong r = ulong(start + t) * gdp_heads + head;
      reinterpret_cast<threadgroup float4 *>(stage.q)[i] = query[r * 32 + q_idx];
    }
    // Stage values for our 16 value rows: count * 3 * 16 floats (up to 384 floats).
    for (uint i = tid; i < count * GDP_STEPS * kDeltaRows; i += 128) {
      const uint t = i / (GDP_STEPS * kDeltaRows);
      const uint rem = i % (GDP_STEPS * kDeltaRows);
      const uint j = rem / kDeltaRows;
      const uint vl = rem % kDeltaRows;
      const ulong step = (ulong(start + t) * gdp_heads + head) * GDP_STEPS + j;
      stage.v[i] = value[step * GDP_VALUE + v_base + vl];
    }
    // Precompute decay and beta scalars once per block.
    if (tid < count) {
      const float dt = float(decay[ulong(start + tid) * p.decay_stride + p.decay_offset + head]) + b_head;
      const float log_decay =
          max(a * (max(dt, 0.0f) + (abs(dt) > 10.0f ? exp(-abs(dt)) : log(1.0f + exp(-abs(dt))))),
              p.decay_lower_bound);
      stage.decay[tid] = exp(log_decay);
    }
    if (tid < count * GDP_STEPS) {
      const uint t = tid / GDP_STEPS;
      const uint j = tid % GDP_STEPS;
      const float s = float(strength[ulong(start + t) * p.strength_stride + p.strength_offset + head * GDP_STEPS + j]);
      stage.beta[tid] = 1.0f / (1.0f + exp(-s));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0; t < count; ++t) {
      const float d = stage.decay[t];
      m0 *= d;
      m1 *= d;
      m2 *= d;
      m3 *= d;
      for (uint j = 0; j < GDP_STEPS; ++j) {
        const threadgroup float4 *kp = reinterpret_cast<const threadgroup float4 *>(
            stage.k + (t * GDP_STEPS + j) * GDP_KEY) + k_lane * 4;
        const float4 k0 = kp[0], k1 = kp[1], k2 = kp[2], k3 = kp[3];
        float pred = dot(k0, m0) + dot(k1, m1) + dot(k2, m2) + dot(k3, m3);
        pred += simd_shuffle_xor(pred, 1);
        pred += simd_shuffle_xor(pred, 2);
        pred += simd_shuffle_xor(pred, 4);
        const float upd = stage.beta[t * GDP_STEPS + j] * (stage.v[(t * GDP_STEPS + j) * kDeltaRows + v_local] - pred);
        m0 = fma(k0, float4(upd), m0);
        m1 = fma(k1, float4(upd), m1);
        m2 = fma(k2, float4(upd), m2);
        m3 = fma(k3, float4(upd), m3);
      }
      const threadgroup float4 *qp = reinterpret_cast<const threadgroup float4 *>(stage.q + t * GDP_KEY) + k_lane * 4;
      float res = dot(qp[0], m0) + dot(qp[1], m1) + dot(qp[2], m2) + dot(qp[3], m3);
      res += simd_shuffle_xor(res, 1);
      res += simd_shuffle_xor(res, 2);
      res += simd_shuffle_xor(res, 4);
      const uint abs_t = start + t;
      if (!k_lane) out[(ulong(abs_t) * gdp_heads + head) * GDP_VALUE + v] = res;
      if (abs_t >= snap_start) {
        const ulong dst = ulong(abs_t - snap_start) * state_quads + state_quad;
        state[dst + 0] = m0;
        state[dst + 1] = m1;
        state[dst + 2] = m2;
        state[dst + 3] = m3;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void delta_gate(device const float *rows [[buffer(0)]],
                       device const bfloat *gate [[buffer(1)]],
                       device const bfloat *norm [[buffer(2)]],
                       device bfloat *out [[buffer(3)]],
                       constant DeltaGateParams &p [[buffer(4)]],
                       uint tid [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[GDP_VALUE / 32];
  const uint output_width = p.heads * GDP_VALUE;
  const uint row = tid / output_width;
  const uint col = tid % output_width;
  const float g = float(gate[ulong(row) * p.gate_stride + p.gate_offset + col]);
  const float value = rows[tid] * float(bfloat(g / (1.0f + exp(-g))));
  const float sum = simd_sum(value * value);
  if (!lane) partial[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inverse = rsqrt((partial[0] + partial[1]) / GDP_VALUE + 1e-5f);
  out[tid] = bfloat(value * inverse * float(norm[col]));
}
