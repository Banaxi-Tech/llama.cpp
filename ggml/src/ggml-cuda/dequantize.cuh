#include "common.cuh"

static __device__ __forceinline__ void dequantize_q1_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q1_0 * x = (const block_q1_0 *) vx;

    const float d = x[ib].d;

    const int bit_index_0 = iqs;
    const int bit_index_1 = iqs + 1;

    const int byte_index_0 = bit_index_0 / 8;
    const int bit_offset_0 = bit_index_0 % 8;

    const int byte_index_1 = bit_index_1 / 8;
    const int bit_offset_1 = bit_index_1 % 8;

    // Extract bits: 1 = +d, 0 = -d (branchless)
    const int bit_0 = (x[ib].qs[byte_index_0] >> bit_offset_0) & 1;
    const int bit_1 = (x[ib].qs[byte_index_1] >> bit_offset_1) & 1;

    v.x = (2*bit_0 - 1) * d;
    v.y = (2*bit_1 - 1) * d;
}

static __device__ __forceinline__ uint8_t qn_0_get_high_bits_cuda(const uint8_t * qh, const int nbits, const int i) {
    uint8_t h = 0;
#pragma unroll
    for (int bit = 0; bit < 5; ++bit) {
        if (bit < nbits) {
            h |= ((qh[bit*(QK3_0/8) + i/8] >> (i % 8)) & 1u) << bit;
        }
    }
    return h;
}

static __device__ __forceinline__ void dequantize_q2_0(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_q2_0 * x = (const block_q2_0 *) vx;

    const float d = x[ib].d;
    const int i0 = iqs;
    const int i1 = iqs + QK2_0/2;
    const uint8_t q0 = (x[ib].qs[i0/4] >> (2*(i0 % 4))) & 0x03;
    const uint8_t q1 = (x[ib].qs[i1/4] >> (2*(i1 % 4))) & 0x03;

    v.x = ((int) q0 - 2) * d;
    v.y = ((int) q1 - 2) * d;
}

static __device__ __forceinline__ void dequantize_q3_0(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_q3_0 * x = (const block_q3_0 *) vx;

    const float d = x[ib].d;
    const int i0 = iqs;
    const int i1 = iqs + QK3_0/2;
    const uint8_t q0 = ((x[ib].ql[i0/4] >> (2*(i0 % 4))) & 0x03) | (qn_0_get_high_bits_cuda(x[ib].qh, 1, i0) << 2);
    const uint8_t q1 = ((x[ib].ql[i1/4] >> (2*(i1 % 4))) & 0x03) | (qn_0_get_high_bits_cuda(x[ib].qh, 1, i1) << 2);

    v.x = ((int) q0 - 4) * d;
    v.y = ((int) q1 - 4) * d;
}

static __device__ __forceinline__ void dequantize_q4_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q4_0 * x = (const block_q4_0 *) vx;

    const float d = x[ib].d;

    const int vui = x[ib].qs[iqs];

    v.x = vui & 0xF;
    v.y = vui >> 4;

    v.x = (v.x - 8.0f) * d;
    v.y = (v.y - 8.0f) * d;
}

static __device__ __forceinline__ void dequantize_q4_1(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q4_1 * x = (const block_q4_1 *) vx;

    const float2 dm = __half22float2(x[ib].dm);

    const int vui = x[ib].qs[iqs];

    v.x = vui & 0xF;
    v.y = vui >> 4;

    v.x = (v.x * dm.x) + dm.y;
    v.y = (v.y * dm.x) + dm.y;
}

static __device__ __forceinline__ void dequantize_q5_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q5_0 * x = (const block_q5_0 *) vx;

    const float d = x[ib].d;

    uint32_t qh;
    memcpy(&qh, x[ib].qh, sizeof(qh));

    const int xh_0 = ((qh >> (iqs +  0)) << 4) & 0x10;
    const int xh_1 = ((qh >> (iqs + 12))     ) & 0x10;

    v.x = ((x[ib].qs[iqs] & 0xf) | xh_0);
    v.y = ((x[ib].qs[iqs] >>  4) | xh_1);

    v.x = (v.x - 16.0f) * d;
    v.y = (v.y - 16.0f) * d;
}

static __device__ __forceinline__ void dequantize_q5_1(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q5_1 * x = (const block_q5_1 *) vx;

    const float2 dm = __half22float2(x[ib].dm);

    uint32_t qh;
    memcpy(&qh, x[ib].qh, sizeof(qh));

    const int xh_0 = ((qh >> (iqs +  0)) << 4) & 0x10;
    const int xh_1 = ((qh >> (iqs + 12))     ) & 0x10;

    v.x = ((x[ib].qs[iqs] & 0xf) | xh_0);
    v.y = ((x[ib].qs[iqs] >>  4) | xh_1);

    v.x = (v.x * dm.x) + dm.y;
    v.y = (v.y * dm.x) + dm.y;
}

static __device__ __forceinline__ void dequantize_q6_0(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_q6_0 * x = (const block_q6_0 *) vx;

    const float d = x[ib].d;

    const uint8_t xh_0 = qn_0_get_high_bits_cuda(x[ib].qh, 2, iqs);
    const uint8_t xh_1 = qn_0_get_high_bits_cuda(x[ib].qh, 2, iqs + QK6_0/2);

    const int x0 = ((x[ib].ql[iqs] & 0x0F) | (xh_0 << 4)) - 32;
    const int x1 = ((x[ib].ql[iqs] >>   4) | (xh_1 << 4)) - 32;

    v.x = x0*d;
    v.y = x1*d;
}

static __device__ __forceinline__ uint8_t q7_0_get_high_bits_cuda(const uint8_t * qh, const int i) {
    return ((qh[i / 8]             >> (i % 8)) & 1u) |
          (((qh[QK7_0/8 + i / 8]   >> (i % 8)) & 1u) << 1) |
          (((qh[QK7_0/4 + i / 8]   >> (i % 8)) & 1u) << 2);
}

static __device__ __forceinline__ void dequantize_q7_0(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_q7_0 * x = (const block_q7_0 *) vx;

    const float d = x[ib].d;

    const uint8_t xh_0 = q7_0_get_high_bits_cuda(x[ib].qh, iqs);
    const uint8_t xh_1 = q7_0_get_high_bits_cuda(x[ib].qh, iqs + QK7_0/2);

    const int x0 = ((x[ib].ql[iqs] & 0x0F) | (xh_0 << 4)) - 64;
    const int x1 = ((x[ib].ql[iqs] >>   4) | (xh_1 << 4)) - 64;

    v.x = x0*d;
    v.y = x1*d;
}

static __device__ __forceinline__ void dequantize_q7_1(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_q7_1 * x = (const block_q7_1 *) vx;

    const float2 dm = __half22float2(x[ib].dm);

    const uint8_t xh_0 = q7_0_get_high_bits_cuda(x[ib].qh, iqs);
    const uint8_t xh_1 = q7_0_get_high_bits_cuda(x[ib].qh, iqs + QK7_1/2);

    const int x0 = (x[ib].ql[iqs] & 0x0F) | (xh_0 << 4);
    const int x1 = (x[ib].ql[iqs] >>   4) | (xh_1 << 4);

    v.x = x0*dm.x + dm.y;
    v.y = x1*dm.x + dm.y;
}

static __device__ __forceinline__ void dequantize_q9_0(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_q9_0 * x = (const block_q9_0 *) vx;

    const float d = x[ib].d;

    const uint8_t xh_0 = qn_0_get_high_bits_cuda(x[ib].qh, 5, iqs);
    const uint8_t xh_1 = qn_0_get_high_bits_cuda(x[ib].qh, 5, iqs + QK9_0/2);

    const int x0 = ((x[ib].ql[iqs] & 0x0F) | (xh_0 << 4)) - 256;
    const int x1 = ((x[ib].ql[iqs] >>   4) | (xh_1 << 4)) - 256;

    v.x = x0*d;
    v.y = x1*d;
}

static __device__ __forceinline__ uint8_t get_mxfp6_6bit_cuda(const uint8_t * qs, const int i) {
    const int bit = 6*i;
    const int byte = bit >> 3;
    const int shift = bit & 7;
    uint32_t v = qs[byte] | ((uint32_t) qs[byte + 1] << 8);
    if (shift > 4) {
        v |= (uint32_t) qs[byte + 2] << 16;
    }
    return (v >> shift) & 0x3F;
}

static __device__ __forceinline__ void dequantize_mxfp6(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_mxfp6 * x = (const block_mxfp6 *) vx;

    const float d = ggml_cuda_e8m0_to_fp32(x[ib].e) * 0.125f;

    const int i0 = iqs;
    const int i1 = iqs + QK_MXFP6/2;

    v.x = d * kvalues_mxfp6[get_mxfp6_6bit_cuda(x[ib].qs, i0)];
    v.y = d * kvalues_mxfp6[get_mxfp6_6bit_cuda(x[ib].qs, i1)];
}

static __device__ __forceinline__ uint8_t q7_K_get_high_bits_dq_cuda(const uint8_t * qh, const int i) {
    const uint8_t m = (uint8_t) (1u << (i & 7));
    const int ib = i >> 3;
    return ((qh[ib + 0*(QK_K/8)] & m) ? 1 : 0) |
           ((qh[ib + 1*(QK_K/8)] & m) ? 2 : 0) |
           ((qh[ib + 2*(QK_K/8)] & m) ? 4 : 0);
}

static __device__ __forceinline__ void dequantize_q1_K(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_q1_K * x = (const block_q1_K *) vx;

    const block_q1_K & xb = x[ib];
    const float dall = __low2half(xb.dm);
    const float dmin = __high2half(xb.dm);

    const int i0 = iqs;
    const int i1 = iqs + QK_K/2;

    const int q0 = (xb.qs[(i0/128)*16 + (i0 & 15)] >> ((i0 >> 4) & 7)) & 1;
    const int q1 = (xb.qs[(i1/128)*16 + (i1 & 15)] >> ((i1 >> 4) & 7)) & 1;

    const uint8_t sc0 = xb.scales[i0/16];
    const uint8_t sc1 = xb.scales[i1/16];

    v.x = dall * (sc0 & 0xF) * q0 - dmin * (sc0 >> 4);
    v.y = dall * (sc1 & 0xF) * q1 - dmin * (sc1 >> 4);
}

static __device__ __forceinline__ void dequantize_q7_K(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_q7_K * x = (const block_q7_K *) vx;

    const block_q7_K & xb = x[ib];
    const float d = xb.d;

    const int i0 = iqs;
    const int i1 = iqs + QK_K/2;

    const uint8_t low0  = (i0 & 1) ? (xb.ql[i0 >> 1] >> 4) : (xb.ql[i0 >> 1] & 0x0F);
    const uint8_t high0 = q7_K_get_high_bits_dq_cuda(xb.qh, i0);
    const int q0 = ((int) (low0 | (high0 << 4))) - 64;

    const uint8_t low1  = (i1 & 1) ? (xb.ql[i1 >> 1] >> 4) : (xb.ql[i1 >> 1] & 0x0F);
    const uint8_t high1 = q7_K_get_high_bits_dq_cuda(xb.qh, i1);
    const int q1 = ((int) (low1 | (high1 << 4))) - 64;

    v.x = d * xb.scales[i0/16] * q0;
    v.y = d * xb.scales[i1/16] * q1;
}

static __device__ __forceinline__ void dequantize_q8_K(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_q8_K * x = (const block_q8_K *) vx;

    const block_q8_K & xb = x[ib];
    const float d = xb.d;

    const int i0 = iqs;
    const int i1 = iqs + QK_K/2;

    v.x = d * xb.qs[i0];
    v.y = d * xb.qs[i1];
}

static __device__ __forceinline__ uint8_t q9_K_get_high_bits_dq_cuda(const uint8_t * qh, const int i) {
    const uint8_t m = (uint8_t) (1u << (i & 7));
    const int ib = i >> 3;
    return ((qh[ib + 0*(QK_K/8)] & m) ?  1 : 0) |
           ((qh[ib + 1*(QK_K/8)] & m) ?  2 : 0) |
           ((qh[ib + 2*(QK_K/8)] & m) ?  4 : 0) |
           ((qh[ib + 3*(QK_K/8)] & m) ?  8 : 0) |
           ((qh[ib + 4*(QK_K/8)] & m) ? 16 : 0);
}

static __device__ __forceinline__ void dequantize_q9_K(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_q9_K * x = (const block_q9_K *) vx;

    const block_q9_K & xb = x[ib];
    const float d = xb.d;

    const int i0 = iqs;
    const int i1 = iqs + QK_K/2;

    const uint8_t low0  = (i0 & 1) ? (xb.ql[i0 >> 1] >> 4) : (xb.ql[i0 >> 1] & 0x0F);
    const uint8_t high0 = q9_K_get_high_bits_dq_cuda(xb.qh, i0);
    const int q0 = ((int) (low0 | (high0 << 4))) - 256;

    const uint8_t low1  = (i1 & 1) ? (xb.ql[i1 >> 1] >> 4) : (xb.ql[i1 >> 1] & 0x0F);
    const uint8_t high1 = q9_K_get_high_bits_dq_cuda(xb.qh, i1);
    const int q1 = ((int) (low1 | (high1 << 4))) - 256;

    v.x = d * xb.scales[i0/16] * q0;
    v.y = d * xb.scales[i1/16] * q1;
}

static __device__ __forceinline__ void dequantize_q8_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q8_0 * x = (const block_q8_0 *) vx;

    const float d = x[ib].d;

    v.x = x[ib].qs[iqs + 0];
    v.y = x[ib].qs[iqs + 1];

    v.x *= d;
    v.y *= d;
}
