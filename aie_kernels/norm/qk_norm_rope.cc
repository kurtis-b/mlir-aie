//===- qk_norm_rope.cc ------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// y = rope(rms_norm(x) * w) per head of D = 128, FLUX.2's QK norm. cos, sin
// arrive as bf16 hi + lo limbs so the bf16 multipliers keep float32 angles;
// the result rounds to bf16 once. Written by Claude at Curt Bansil's request.

#include "../aie_kernel_utils.h"
#include "../common/scalar_f32.h"

#include <aie_api/aie.hpp>
#include <stdint.h>

namespace {

constexpr int D = 128;
constexpr int PAIRS = D / 2;
constexpr int L = 32; // pairs a step: one 64-element half of the row
constexpr int TABLE = 4 * PAIRS + D; // a token's parameters

using v32 = ::aie::vector<bfloat16, L>;
using v64 = ::aie::vector<bfloat16, 2 * L>;
using acc32 = ::aie::accum<accfloat, L>;
using acc64 = ::aie::accum<accfloat, 2 * L>;

// The bf16 below an accumulator's own rounding: hi + lo is a to 16 bits.
template <unsigned N>
inline ::aie::vector<bfloat16, N> low_limb(const ::aie::accum<accfloat, N> &a,
                                           ::aie::vector<bfloat16, N> hi) {
  return ::aie::msc(a, hi, ::aie::broadcast<bfloat16, N>(1.0f))
      .template to_vector<bfloat16>();
}

// (a_hi + a_lo) * (b_hi + b_lo) into acc, less the lo * lo product.
inline acc32 mac3(acc32 acc, v32 a_hi, v32 a_lo, v32 b_hi, v32 b_lo) {
  acc = ::aie::mac(acc, a_hi, b_hi);
  acc = ::aie::mac(acc, a_hi, b_lo);
  return ::aie::mac(acc, a_lo, b_hi);
}
inline acc32 msc3(acc32 acc, v32 a_hi, v32 a_lo, v32 b_hi, v32 b_lo) {
  acc = ::aie::msc(acc, a_hi, b_hi);
  acc = ::aie::msc(acc, a_hi, b_lo);
  return ::aie::msc(acc, a_lo, b_hi);
}

// One accumulated half times the row's scale r = r_hi + r_lo, rounded once.
inline v32 scaled(const acc32 &a, v32 r_hi, v32 r_lo) {
  const v32 hi = a.to_vector<bfloat16>();
  const v32 lo = low_limb(a, hi);
  acc32 y = ::aie::mul(hi, r_hi);
  y = ::aie::mac(y, hi, r_lo);
  return ::aie::mac(y, lo, r_hi).to_vector<bfloat16>();
}

// One row: x and y D elements, t its token's parameters.
inline void norm_rope_row(const bfloat16 *__restrict x,
                          const bfloat16 *__restrict t, bfloat16 *__restrict y,
                          float eps) {
  const bfloat16 *w = t + 4 * PAIRS;
  const v64 x0 = ::aie::load_v<2 * L>(x);
  const v64 x1 = ::aie::load_v<2 * L>(x + 2 * L);
  acc64 ss = ::aie::mul_square(x0);
  ss = ::aie::mac_square(ss, x1);
  const float mean =
      scalar_mul(::aie::reduce_add(ss.to_vector<float>()), 1.0f / D);
  acc32 r;
  r.from_vector(::aie::broadcast<float, L>(scalar_invsqrt(mean + eps)));
  const v32 r_hi = r.to_vector<bfloat16>();
  const v32 r_lo = low_limb(r, r_hi);

  for (int h = 0; h < 2; h++) {
    const acc64 u =
        ::aie::mul(h ? x1 : x0, ::aie::load_v<2 * L>(w + 2 * L * h));
    const v64 u_hi = u.to_vector<bfloat16>();
    const v64 u_lo = low_limb(u, u_hi);
    const v32 e_hi = ::aie::filter_even(u_hi, 1),
              o_hi = ::aie::filter_odd(u_hi, 1);
    const v32 e_lo = ::aie::filter_even(u_lo, 1),
              o_lo = ::aie::filter_odd(u_lo, 1);
    const bfloat16 *tp = t + L * h;
    const v32 c_hi = ::aie::load_v<L>(tp), s_hi = ::aie::load_v<L>(tp + PAIRS);
    const v32 c_lo = ::aie::load_v<L>(tp + 2 * PAIRS);
    const v32 s_lo = ::aie::load_v<L>(tp + 3 * PAIRS);

    // even' = e cos - o sin, odd' = e sin + o cos
    acc32 ev = ::aie::zeros<accfloat, L>(), od = ::aie::zeros<accfloat, L>();
    ev = mac3(ev, e_hi, e_lo, c_hi, c_lo);
    ev = msc3(ev, o_hi, o_lo, s_hi, s_lo);
    od = mac3(od, e_hi, e_lo, s_hi, s_lo);
    od = mac3(od, o_hi, o_lo, c_hi, c_lo);

    auto [lo, hi] = ::aie::interleave_zip(scaled(ev, r_hi, r_lo),
                                          scaled(od, r_hi, r_lo), 1);
    ::aie::store_v(y + 2 * L * h, ::aie::concat(lo, hi));
  }
}

} // namespace

extern "C" {

// x, y: tokens * heads rows of D bf16, token-major. table: a row of TABLE
// bf16 per token, [cos_hi | sin_hi | cos_lo | sin_lo | w], PAIRS bf16 each
// but the weight row's D.
void qk_norm_rope(bfloat16 *x, bfloat16 *table, bfloat16 *y, int32_t heads,
                  int32_t tokens, float eps) {
  event0();
  ::aie::rounding_mode saved =
      ::aie::swap_rounding(::aie::rounding_mode::conv_even);
  for (int32_t t = 0; t < tokens; t++) {
    AIE_LOOP_MIN_ITERATION_COUNT(1)
    for (int32_t r = 0; r < heads; r++) {
      const int32_t row = (t * heads + r) * D;
      norm_rope_row(x + row, table + TABLE * t, y + row, eps);
    }
  }
  ::aie::set_rounding(saved);
  event1();
}

} // extern "C"
