// FortInfer CUDA kernels.
//
// This file is compiled to PTX (no host code, no CUDA runtime) and the PTX is
// embedded into src/fortinfer_cuda_ptx.f90 by tools/embed_ptx.f90.  The Fortran
// side loads it through the CUDA *driver* API (nvcuda.dll / libcuda.so) at run
// time, so the FortInfer binary has no link-time CUDA dependency.
//
// Memory layouts are identical to the CPU path:
//   weights      : GGML rows, row j = output j, row_bytes bytes each
//   KV cache     : (head_dim, n_kv_heads, max_seq) per layer, fp16 by default
//                  (fp32 with --kv-f32; the CPU path always keeps fp32)
//   attention    : split-K partials (head_dim + 2, chunks, n_heads, tokens)
//
// Regenerate:  nvcc -ptx -arch=compute_61 -O3 gpu/kernels.cu -o build/kernels.ptx
//              then run tools/embed_ptx (build.ps1 -Ptx does both).

typedef unsigned char u8;
typedef signed char   i8;

enum { T_F32 = 0, T_F16 = 1, T_Q4_0 = 2, T_Q4_1 = 3, T_Q5_0 = 6, T_Q5_1 = 7,
       T_Q8_0 = 8, T_Q2_K = 10, T_Q3_K = 11, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_BF16 = 30 };

__device__ __forceinline__ float h2f(unsigned short h) {
    float f;
    asm("{ .reg .b16 t; mov.b16 t, %1; cvt.f32.f16 %0, t; }" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ unsigned short f2h(float f) {
    unsigned short h;
    asm("{ .reg .b16 t; cvt.rn.f16.f32 t, %1; mov.b16 %0, t; }" : "=h"(h) : "f"(f));
    return h;
}

// KV-cache element access: float, or fp16 stored as unsigned short
__device__ __forceinline__ float ldkv(const float* p) { return *p; }
__device__ __forceinline__ float ldkv(const unsigned short* p) { return h2f(*p); }
__device__ __forceinline__ void stkv(float* p, float v) { *p = v; }
__device__ __forceinline__ void stkv(unsigned short* p, float v) { *p = f2h(v); }

__device__ __forceinline__ unsigned short rd16(const u8* p) {
    return (unsigned short)(p[0] | (p[1] << 8));
}

// 6-bit scale / min pair j of a K-quant super-block (12 packed bytes at q).
__device__ __forceinline__ void scale_min_k4(int j, const u8* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Element i of a GGML row of the given type.
__device__ __forceinline__ float dq(const u8* row, int type, int i) {
    switch (type) {
    case T_F32:
        return reinterpret_cast<const float*>(row)[i];
    case T_F16:
        return h2f(rd16(row + 2 * i));
    case T_BF16:
        return __uint_as_float(((unsigned)rd16(row + 2 * i)) << 16);
    case T_Q8_0: {
        const u8* b = row + (i / 32) * 34;
        return h2f(rd16(b)) * (float)(i8)b[2 + i % 32];
    }
    case T_Q4_0: {
        const u8* b = row + (i / 32) * 18;
        int j = i % 32;
        int q = j < 16 ? (b[2 + j] & 15) : (b[2 + j - 16] >> 4);
        return h2f(rd16(b)) * (float)(q - 8);
    }
    case T_Q4_1: {
        const u8* b = row + (i / 32) * 20;
        int j = i % 32;
        int q = j < 16 ? (b[4 + j] & 15) : (b[4 + j - 16] >> 4);
        return h2f(rd16(b)) * (float)q + h2f(rd16(b + 2));
    }
    case T_Q5_0:
    case T_Q5_1: {
        const int one = (type == T_Q5_1);
        const u8* b = row + (i / 32) * (one ? 24 : 22);
        const u8* qh8 = b + (one ? 4 : 2);
        const u8* qs  = qh8 + 4;
        unsigned qh = qh8[0] | (qh8[1] << 8) | (qh8[2] << 16) | ((unsigned)qh8[3] << 24);
        int j = i % 32, q;
        if (j < 16) q = (qs[j] & 15) | (((qh >> j) << 4) & 0x10);
        else        q = (qs[j - 16] >> 4) | ((qh >> (j - 4)) & 0x10);
        float d = h2f(rd16(b));
        return one ? d * (float)q + h2f(rd16(b + 2)) : d * (float)(q - 16);
    }
    case T_Q2_K:
    case T_Q3_K: {
        // element k of a super-block: half n, 2-bit plane j (shift 2j), part p, byte l
        const int three = (type == T_Q3_K);
        const u8* b = row + (i / 256) * (three ? 110 : 84);
        int k = i % 256, n = k / 128, r = k % 128, j = r / 32, p = (r % 32) / 16, l = r % 16;
        int is = n * 8 + 2 * j + p;
        int q = (b[(three ? 32 : 16) + n * 32 + p * 16 + l] >> (2 * j)) & 3;
        if (!three) {
            int sc = b[is];
            return h2f(rd16(b + 80)) * (float)(sc & 15) * (float)q - h2f(rd16(b + 82)) * (float)(sc >> 4);
        }
        const u8* s = b + 96;
        int sc = (is < 8 ? (s[is] & 15) : (s[is - 8] >> 4)) | (((s[8 + is % 4] >> (2 * (is / 4))) & 3) << 4);
        if (!(b[p * 16 + l] & (1 << (n * 4 + j)))) q -= 4;
        return h2f(rd16(b + 108)) * (float)(sc - 32) * (float)q;
    }
    case T_Q4_K:
    case T_Q5_K: {
        const int five = (type == T_Q5_K);
        const u8* b = row + (i / 256) * (five ? 176 : 144);
        int k = i % 256, c = k / 64, w = k % 64, hi = w >= 32, l = w % 32;
        int sc, mn;
        scale_min_k4(2 * c + hi, b + 4, sc, mn);
        const u8* qs = b + (five ? 48 : 16);
        int q = qs[32 * c + l];
        q = hi ? (q >> 4) : (q & 15);
        if (five) q += ((b[16 + l] >> (2 * c + hi)) & 1) << 4;
        return h2f(rd16(b)) * (float)sc * (float)q - h2f(rd16(b + 2)) * (float)mn;
    }
    case T_Q6_K: {
        const u8* b = row + (i / 256) * 210;
        int k = i % 256, n = k / 128, r = k % 128, quarter = r / 32, l = r % 32;
        const u8* ql = b + n * 64;
        const u8* qh = b + 128 + n * 32;
        const i8* sc = reinterpret_cast<const i8*>(b + 192 + n * 8);
        int q;
        switch (quarter) {
        case 0:  q = (ql[l] & 15)      | (((qh[l] >> 0) & 3) << 4); break;
        case 1:  q = (ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4); break;
        case 2:  q = (ql[l] >> 4)      | (((qh[l] >> 4) & 3) << 4); break;
        default: q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4); break;
        }
        return h2f(rd16(b + 208)) * (float)sc[l / 16 + 2 * quarter] * (float)(q - 32);
    }
    }
    return 0.0f;
}

__device__ __forceinline__ unsigned ld32_u16(const u8* p) {    // 2-byte aligned 32-bit load
    const unsigned short* s = reinterpret_cast<const unsigned short*>(p);
    return (unsigned)s[0] | ((unsigned)s[1] << 16);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

// Block-wide reduction; result valid in every thread.  op: 0 = sum, 1 = max.
__device__ float block_reduce(float v, int op) {
    __shared__ float sh[32];
    __shared__ float result;
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) {
        float other = __shfl_down_sync(0xffffffffu, v, o);
        v = op ? fmaxf(v, other) : v + other;
    }
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    if (wid == 0) {
        int nw = (blockDim.x + 31) >> 5;
        v = lane < nw ? sh[lane] : (op ? -3.402823e38f : 0.0f);
        for (int o = 16; o > 0; o >>= 1) {
            float other = __shfl_down_sync(0xffffffffu, v, o);
            v = op ? fmaxf(v, other) : v + other;
        }
        if (lane == 0) result = v;
    }
    __syncthreads();
    return result;
}

// y = W x : one warp per output row.  Launch: block 256, grid ceil(n_out / 8).
extern "C" __global__ void fi_matvec(const u8* W, long long row_bytes, int type, int n_in, int n_out,
                                     const float* x, float* y) {
    int row  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= n_out) return;
    const u8* r = W + (long long)row * row_bytes;
    float acc = 0.0f;
    for (int i = lane; i < n_in; i += 32) acc += dq(r, type, i) * x[i];
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// Q4_K specialised mat-vec: one warp per row; per 256-element super-block each
// lane loads 4 packed bytes (one aligned 32-bit read) = 8 weights.
// Lane l: chunk c = l/8 (64 weights), bytes qs[32c + 4(l%8) .. +3].
extern "C" __global__ void fi_matvec_q4k(const u8* W, long long row_bytes, int n_in, int n_out,
                                         const float* x, float* y) {
    int row  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= n_out) return;
    const u8* r = W + (long long)row * row_bytes;
    int c = lane >> 3, l0 = (lane & 7) * 4;
    float acc = 0.0f;
    for (int b = 0; b < n_in / 256; ++b) {
        const u8* blk = r + b * 144;
        float d = h2f(rd16(blk)), dmin = h2f(rd16(blk + 2));
        int sc0, m0, sc1, m1;
        scale_min_k4(2 * c,     blk + 4, sc0, m0);
        scale_min_k4(2 * c + 1, blk + 4, sc1, m1);
        unsigned q4 = *reinterpret_cast<const unsigned*>(blk + 16 + 32 * c + l0);
        const float* xl = x + b * 256 + 64 * c + l0;
        const float* xh = xl + 32;
        float sl = 0.0f, sh = 0.0f, xsl = 0.0f, xsh = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned byte = (q4 >> (8 * k)) & 0xFFu;
            sl += (float)(byte & 15u) * xl[k];
            sh += (float)(byte >> 4)  * xh[k];
            xsl += xl[k];
            xsh += xh[k];
        }
        acc += d * ((float)sc0 * sl + (float)sc1 * sh) - dmin * ((float)m0 * xsl + (float)m1 * xsh);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// Q8_0 specialised mat-vec: one warp per row, 4 blocks (128 weights) per step;
// lane l: block 4s + l/8, weights 4(l%8) .. +3 (two 16-bit loads: blocks are 34 B).
extern "C" __global__ void fi_matvec_q8_0(const u8* W, long long row_bytes, int n_in, int n_out,
                                          const float* x, float* y) {
    int row  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= n_out) return;
    const u8* r = W + (long long)row * row_bytes;
    int nb = n_in / 32, o = (lane & 7) * 4;
    float acc = 0.0f;
    for (int b = lane >> 3; b < nb; b += 4) {
        const u8* blk = r + b * 34;
        const unsigned short* qs = reinterpret_cast<const unsigned short*>(blk + 2 + o);
        unsigned lo = qs[0], hi = qs[1];
        float4 xv = *reinterpret_cast<const float4*>(x + b * 32 + o);
        float s = (float)(i8)(lo & 255) * xv.x + (float)(i8)(lo >> 8) * xv.y
                + (float)(i8)(hi & 255) * xv.z + (float)(i8)(hi >> 8) * xv.w;
        acc += h2f(rd16(blk)) * s;
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// F16 mat-vec: one warp per row, 8 halves (one 16-byte load) per lane per step.
// Needs n_in % 8 == 0 (row starts 16-byte aligned).
extern "C" __global__ void fi_matvec_f16(const u8* W, long long row_bytes, int n_in, int n_out,
                                         const float* x, float* y) {
    int row  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= n_out) return;
    const u8* r = W + (long long)row * row_bytes;
    float acc = 0.0f;
    for (int i = 8 * lane; i < n_in; i += 256) {
        uint4 h = *reinterpret_cast<const uint4*>(r + 2 * i);
        float4 xa = *reinterpret_cast<const float4*>(x + i);
        float4 xb = *reinterpret_cast<const float4*>(x + i + 4);
        acc += h2f(h.x & 0xFFFFu) * xa.x + h2f(h.x >> 16) * xa.y + h2f(h.y & 0xFFFFu) * xa.z + h2f(h.y >> 16) * xa.w
             + h2f(h.z & 0xFFFFu) * xb.x + h2f(h.z >> 16) * xb.y + h2f(h.w & 0xFFFFu) * xb.z + h2f(h.w >> 16) * xb.w;
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// Q2_K (84 B: scales[16], qs[64], d, dmin) and Q3_K (110 B: hmask[32], qs[64],
// scales[12], d) mat-vec: one warp per row, one super-block per step.  Lane L
// takes qs bytes 2L, 2L+1 (half n = L/16, part p, offset l): with the 4 bit
// planes j these are weights n*128 + 32j + 16p + l (+1), sub-block n*8 + 2j + p.
template <bool THREE>
__device__ __forceinline__ void matvec_q23k(const u8* W, long long row_bytes, int n_in, int n_out,
                                            const float* x, float* y) {
    const int BB = THREE ? 110 : 84, QS = THREE ? 32 : 16;
    int row  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= n_out) return;
    const u8* r = W + (long long)row * row_bytes;
    int n = lane >> 4, m = (2 * lane) & 31, p = m >> 4, l = m & 15;
    float acc = 0.0f;
    for (int b = 0; b < n_in / 256; ++b) {
        const u8* blk = r + (long long)b * BB;
        unsigned q = rd16(blk + QS + 2 * lane);
        unsigned hm = THREE ? rd16(blk + m) : 0u;
        const float* xp = x + b * 256 + n * 128 + 16 * p + l;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xv = *reinterpret_cast<const float2*>(xp + 32 * j);
            int q0 = (q >> (2 * j)) & 3, q1 = (q >> (8 + 2 * j)) & 3;
            int is = n * 8 + 2 * j + p;
            if (THREE) {
                const u8* s = blk + 96;
                int sc = (is < 8 ? (s[is] & 15) : (s[is - 8] >> 4)) | (((s[8 + (is & 3)] >> (2 * (is >> 2))) & 3) << 4);
                int bit = n * 4 + j;
                q0 -= ((hm >> bit) & 1) ? 0 : 4;
                q1 -= ((hm >> (8 + bit)) & 1) ? 0 : 4;
                acc += h2f(rd16(blk + 108)) * (float)(sc - 32) * ((float)q0 * xv.x + (float)q1 * xv.y);
            } else {
                int sc = blk[is];
                acc += h2f(rd16(blk + 80)) * (float)(sc & 15) * ((float)q0 * xv.x + (float)q1 * xv.y)
                     - h2f(rd16(blk + 82)) * (float)(sc >> 4) * (xv.x + xv.y);
            }
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}
extern "C" __global__ void fi_matvec_q2k(const u8* W, long long row_bytes, int n_in, int n_out,
                                         const float* x, float* y) {
    matvec_q23k<false>(W, row_bytes, n_in, n_out, x, y);
}
extern "C" __global__ void fi_matvec_q3k(const u8* W, long long row_bytes, int n_in, int n_out,
                                         const float* x, float* y) {
    matvec_q23k<true>(W, row_bytes, n_in, n_out, x, y);
}

// 4 bits of a Q5_0/Q5_1 qh word -> the fifth bit (0x10) of 4 packed bytes
__device__ __forceinline__ unsigned qh_bits4(unsigned x) {
    x &= 0xFu;
    return ((x & 1u) << 4) | ((x & 2u) << 11) | ((x & 4u) << 18) | ((x & 8u) << 25);
}

// Mat-vec for the 32-weight block types Q4_0 (40), Q4_1 (41), Q5_0 (50), Q5_1 (51):
// one warp per row, 4 lanes per block (8 blocks per warp step); lane o = l%4 reads
// qs bytes 4o..4o+3 with one 32-bit load = weights 4o..4o+3 (low nibbles) and
// 16+4o..16+4o+3 (high nibbles), and x with two float4 loads.
template <int KIND>
__device__ __forceinline__ void matvec_q32(const u8* W, long long row_bytes, int n_in, int n_out,
                                           const float* x, float* y) {
    const int BB = KIND == 40 ? 18 : KIND == 41 ? 20 : KIND == 50 ? 22 : 24;
    const int OQH = KIND == 50 ? 2 : 4, OQS = KIND == 40 ? 2 : KIND == 41 ? 4 : KIND == 50 ? 6 : 8;
    int row  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= n_out) return;
    const u8* r = W + (long long)row * row_bytes;
    int nb = n_in / 32, o = lane & 3;
    float acc = 0.0f;
    for (int b = lane >> 2; b < nb; b += 8) {
        const u8* bp = r + (long long)b * BB;
        unsigned q = ld32_u16(bp + OQS + 4 * o);
        unsigned lo = q & 0x0F0F0F0Fu, hi = (q >> 4) & 0x0F0F0F0Fu;
        if (KIND == 50 || KIND == 51) {
            unsigned qh = ld32_u16(bp + OQH);
            lo |= qh_bits4(qh >> (4 * o));
            hi |= qh_bits4(qh >> (16 + 4 * o));
        }
        float4 xa = *reinterpret_cast<const float4*>(x + b * 32 + 4 * o);
        float4 xb = *reinterpret_cast<const float4*>(x + b * 32 + 16 + 4 * o);
        float s = (float)(lo & 255) * xa.x + (float)((lo >> 8) & 255) * xa.y +
                  (float)((lo >> 16) & 255) * xa.z + (float)(lo >> 24) * xa.w +
                  (float)(hi & 255) * xb.x + (float)((hi >> 8) & 255) * xb.y +
                  (float)((hi >> 16) & 255) * xb.z + (float)(hi >> 24) * xb.w;
        float d = h2f(rd16(bp));
        if (KIND == 40 || KIND == 50) {
            const float off = KIND == 40 ? 8.0f : 16.0f;
            acc += d * (s - off * (xa.x + xa.y + xa.z + xa.w + xb.x + xb.y + xb.z + xb.w));
        } else {
            float m = h2f(rd16(bp + 2));
            acc += d * s + m * (xa.x + xa.y + xa.z + xa.w + xb.x + xb.y + xb.z + xb.w);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}
#define MV32_KERNEL(NAME, KIND)                                                              \
extern "C" __global__ void NAME(const u8* W, long long row_bytes, int n_in, int n_out,       \
                                const float* x, float* y) {                                  \
    matvec_q32<KIND>(W, row_bytes, n_in, n_out, x, y);                                       \
}
MV32_KERNEL(fi_matvec_q4_0, 40)
MV32_KERNEL(fi_matvec_q4_1, 41)
MV32_KERNEL(fi_matvec_q5_0, 50)
MV32_KERNEL(fi_matvec_q5_1, 51)

// Q5_K specialised mat-vec: Q4_K lane mapping plus the fifth bit from qh.
extern "C" __global__ void fi_matvec_q5k(const u8* W, long long row_bytes, int n_in, int n_out,
                                         const float* x, float* y) {
    int row  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= n_out) return;
    const u8* r = W + (long long)row * row_bytes;
    int c = lane >> 3, l0 = (lane & 7) * 4;
    float acc = 0.0f;
    for (int b = 0; b < n_in / 256; ++b) {
        const u8* blk = r + b * 176;
        float d = h2f(rd16(blk)), dmin = h2f(rd16(blk + 2));
        int sc0, m0, sc1, m1;
        scale_min_k4(2 * c,     blk + 4, sc0, m0);
        scale_min_k4(2 * c + 1, blk + 4, sc1, m1);
        unsigned q4 = *reinterpret_cast<const unsigned*>(blk + 48 + 32 * c + l0);
        unsigned qh = *reinterpret_cast<const unsigned*>(blk + 16 + l0);
        const float* xl = x + b * 256 + 64 * c + l0;
        const float* xh = xl + 32;
        float sl = 0.0f, sh = 0.0f, xsl = 0.0f, xsh = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned byte = (q4 >> (8 * k)) & 0xFFu, h = (qh >> (8 * k)) & 0xFFu;
            sl += (float)((byte & 15u) | (((h >> (2 * c)) & 1u) << 4)) * xl[k];
            sh += (float)((byte >> 4)  | (((h >> (2 * c + 1)) & 1u) << 4)) * xh[k];
            xsl += xl[k];
            xsh += xh[k];
        }
        acc += d * ((float)sc0 * sl + (float)sc1 * sh) - dmin * ((float)m0 * xsl + (float)m1 * xsh);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// Q6_K specialised mat-vec: one warp per row; per super-block lane l handles
// half n = l/16 and two positions j = 2(l%16), 2(l%16)+1 -> 8 weights.
extern "C" __global__ void fi_matvec_q6k(const u8* W, long long row_bytes, int n_in, int n_out,
                                         const float* x, float* y) {
    int row  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= n_out) return;
    const u8* r = W + (long long)row * row_bytes;
    int n = lane >> 4, j0 = (lane & 15) * 2;
    float acc = 0.0f;
    for (int b = 0; b < n_in / 256; ++b) {
        const u8* blk = r + b * 210;
        const u8* ql = blk + n * 64;
        const u8* qh = blk + 128 + n * 32;
        const i8* sc = reinterpret_cast<const i8*>(blk + 192 + n * 8);
        const float* xb = x + b * 256 + n * 128;
        int is = j0 / 16;
        float s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            int l = j0 + k;
            int a = ql[l], c2 = ql[l + 32], h = qh[l];
            s1 += (float)(((a & 15)  | (((h >> 0) & 3) << 4)) - 32) * xb[l];
            s2 += (float)(((c2 & 15) | (((h >> 2) & 3) << 4)) - 32) * xb[l + 32];
            s3 += (float)(((a >> 4)  | (((h >> 4) & 3) << 4)) - 32) * xb[l + 64];
            s4 += (float)(((c2 >> 4) | (((h >> 6) & 3) << 4)) - 32) * xb[l + 96];
        }
        acc += h2f(rd16(blk + 208)) * ((float)sc[is] * s1 + (float)sc[is + 2] * s2 +
                                       (float)sc[is + 4] * s3 + (float)sc[is + 6] * s4);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// ---------------------------------------------------------------------------
// Decode mat-vec on int8 activations (fi_quantize_q8 output, one token):
// x is read as 1 byte per weight instead of 4, and the dot products are __dp4a.
// A warp covers 4 super-blocks per step, 8 lanes each, so it has 4x more weight
// bytes in flight than the FP32 kernels above (one super-block per step).
// R rows per warp share each lane's activation loads.
//   Launch: block 256 (8 warps), grid ceil(n_out / (8 R)).  n_in % 256 == 0.

// Q4_K (144 B: d, dmin, scales[12], qs[128]) and Q5_K (176 B: d, dmin,
// scales[12], qh[32], qs[128]); both have 16-byte aligned rows.  Lane
// (g = lane/8, chunk c = (lane%8)/2, half h = lane%2) loads qs bytes
// 32c+16h .. +15 with one 16-byte load: the low nibbles are inputs
// 64c+16h .. +15 (sub-block 2c), the high nibbles inputs 64c+32+16h .. +15
// (sub-block 2c+1); Q5_K adds bits 2c / 2c+1 of qh bytes 16h .. +15 as bit 4.
// The min term uses the int sum of the int8 x it multiplies.
template <int R, bool FIVE>
__device__ __forceinline__ void mvq_q45k(const u8* W, long long row_bytes, int n_in, int n_out,
                                         const i8* Xq, const float2* Xd, float* y) {
    const int BB = FIVE ? 176 : 144, QS = FIVE ? 48 : 16;
    int lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * R;
    if (row0 >= n_out) return;
    int g = lane >> 3, c = (lane >> 1) & 3, h = lane & 1, nsb = n_in >> 8;
    const unsigned M4 = 0x0F0F0F0Fu, M1 = 0x01010101u;
    const int ONES = 0x01010101;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
#pragma unroll 2
    for (int b = g; b < nsb; b += 4) {
        const i8* xp = Xq + (long long)b * 256 + 64 * c + 16 * h;
        int4 xl = *reinterpret_cast<const int4*>(xp);
        int4 xh = *reinterpret_cast<const int4*>(xp + 32);
        float fl = Xd[b * 8 + 2 * c].x, fh = Xd[b * 8 + 2 * c + 1].x;
        int sxl = __dp4a(ONES, xl.x, __dp4a(ONES, xl.y, __dp4a(ONES, xl.z, __dp4a(ONES, xl.w, 0))));
        int sxh = __dp4a(ONES, xh.x, __dp4a(ONES, xh.y, __dp4a(ONES, xh.z, __dp4a(ONES, xh.w, 0))));
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const u8* blk = W + (long long)min(row0 + r, n_out - 1) * row_bytes + (long long)b * BB;
            uint4 q = *reinterpret_cast<const uint4*>(blk + QS + 32 * c + 16 * h);
            unsigned dd = *reinterpret_cast<const unsigned*>(blk);
            int sc0, m0, sc1, m1;
            scale_min_k4(2 * c,     blk + 4, sc0, m0);
            scale_min_k4(2 * c + 1, blk + 4, sc1, m1);
            unsigned l0 = q.x & M4, l1 = q.y & M4, l2 = q.z & M4, l3 = q.w & M4;
            unsigned h0 = (q.x >> 4) & M4, h1 = (q.y >> 4) & M4, h2 = (q.z >> 4) & M4, h3 = (q.w >> 4) & M4;
            if (FIVE) {
                uint4 qh = *reinterpret_cast<const uint4*>(blk + 16 + 16 * h);
                l0 |= ((qh.x >> (2 * c)) & M1) << 4;  h0 |= ((qh.x >> (2 * c + 1)) & M1) << 4;
                l1 |= ((qh.y >> (2 * c)) & M1) << 4;  h1 |= ((qh.y >> (2 * c + 1)) & M1) << 4;
                l2 |= ((qh.z >> (2 * c)) & M1) << 4;  h2 |= ((qh.z >> (2 * c + 1)) & M1) << 4;
                l3 |= ((qh.w >> (2 * c)) & M1) << 4;  h3 |= ((qh.w >> (2 * c + 1)) & M1) << 4;
            }
            int sl = 0, sh = 0;
            sl = __dp4a((int)l0, xl.x, sl); sh = __dp4a((int)h0, xh.x, sh);
            sl = __dp4a((int)l1, xl.y, sl); sh = __dp4a((int)h1, xh.y, sh);
            sl = __dp4a((int)l2, xl.z, sl); sh = __dp4a((int)h2, xh.z, sh);
            sl = __dp4a((int)l3, xl.w, sl); sh = __dp4a((int)h3, xh.w, sh);
            float d = h2f(dd & 0xFFFFu), dmin = h2f(dd >> 16);
            acc[r] += fl * (d * (float)(sc0 * sl) - dmin * (float)(m0 * sxl))
                    + fh * (d * (float)(sc1 * sh) - dmin * (float)(m1 * sxh));
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = warp_sum(acc[r]);
        if (lane == 0 && row0 + r < n_out) y[row0 + r] = v;
    }
}

// Q6_K (210 B: ql[128], qh[64], scales[16], d; 2-byte aligned blocks).  Lane
// (g = lane/8, half n = (lane%8)/4, l0 = 8 (lane%4)) owns positions l0 .. l0+7
// of the four quarters of half n: 32 weights, one scale per quarter.
template <int R>
__device__ __forceinline__ void mvq_q6k(const u8* W, long long row_bytes, int n_in, int n_out,
                                        const i8* Xq, const float2* Xd, float* y) {
    int lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * R;
    if (row0 >= n_out) return;
    int g = lane >> 3, n = (lane >> 2) & 1, l0 = (lane & 3) * 8, nsb = n_in >> 8;
    const unsigned M4 = 0x0F0F0F0Fu, M2 = 0x03030303u, B32 = 0x20202020u;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
#pragma unroll 2
    for (int b = g; b < nsb; b += 4) {
        const i8* xp = Xq + (long long)b * 256 + n * 128 + l0;
        int2 x[4];
        float dx[4];
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
            x[qq]  = *reinterpret_cast<const int2*>(xp + 32 * qq);
            dx[qq] = Xd[b * 8 + n * 4 + qq].x;
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const u8* blk = W + (long long)min(row0 + r, n_out - 1) * row_bytes + (long long)b * 210;
            const u8* ql = blk + n * 64 + l0;
            const u8* qh = blk + 128 + n * 32 + l0;
            const i8* sc = reinterpret_cast<const i8*>(blk + 192 + n * 8 + (l0 >> 4));
            unsigned A0 = ld32_u16(ql), A1 = ld32_u16(ql + 4);
            unsigned C0 = ld32_u16(ql + 32), C1 = ld32_u16(ql + 36);
            unsigned H0 = ld32_u16(qh), H1 = ld32_u16(qh + 4);
            int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            s0 = __dp4a((int)__vsub4((A0 & M4) | ((H0 & M2) << 4), B32), x[0].x, s0);
            s0 = __dp4a((int)__vsub4((A1 & M4) | ((H1 & M2) << 4), B32), x[0].y, s0);
            s1 = __dp4a((int)__vsub4((C0 & M4) | (((H0 >> 2) & M2) << 4), B32), x[1].x, s1);
            s1 = __dp4a((int)__vsub4((C1 & M4) | (((H1 >> 2) & M2) << 4), B32), x[1].y, s1);
            s2 = __dp4a((int)__vsub4(((A0 >> 4) & M4) | (((H0 >> 4) & M2) << 4), B32), x[2].x, s2);
            s2 = __dp4a((int)__vsub4(((A1 >> 4) & M4) | (((H1 >> 4) & M2) << 4), B32), x[2].y, s2);
            s3 = __dp4a((int)__vsub4(((C0 >> 4) & M4) | (((H0 >> 6) & M2) << 4), B32), x[3].x, s3);
            s3 = __dp4a((int)__vsub4(((C1 >> 4) & M4) | (((H1 >> 6) & M2) << 4), B32), x[3].y, s3);
            float d = h2f(rd16(blk + 208));
            acc[r] += d * (dx[0] * (float)(sc[0] * s0) + dx[1] * (float)(sc[2] * s1) +
                           dx[2] * (float)(sc[4] * s2) + dx[3] * (float)(sc[6] * s3));
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = warp_sum(acc[r]);
        if (lane == 0 && row0 + r < n_out) y[row0 + r] = v;
    }
}

// Q8_0 stays on the FP32 kernel: an int8 x path was ~5 % faster on
// Qwen3-0.6B but moved its greedy output away from llama.cpp's (which the FP32
// path matches), while Q4_K / Q6_K on int8 x match llama.cpp token for token.

#define MVQ_R 1   // rows per warp; 2 measured no faster on Typhoon 4B Q4_K_M
extern "C" __global__ void __launch_bounds__(256)
fi_mvq_q4k(const u8* W, long long row_bytes, int n_in, int n_out, const i8* Xq, const float2* Xd, float* y) {
    mvq_q45k<MVQ_R, false>(W, row_bytes, n_in, n_out, Xq, Xd, y);
}
extern "C" __global__ void __launch_bounds__(256)
fi_mvq_q5k(const u8* W, long long row_bytes, int n_in, int n_out, const i8* Xq, const float2* Xd, float* y) {
    mvq_q45k<MVQ_R, true>(W, row_bytes, n_in, n_out, Xq, Xd, y);
}extern "C" __global__ void __launch_bounds__(256)
fi_mvq_q6k(const u8* W, long long row_bytes, int n_in, int n_out, const i8* Xq, const float2* Xd, float* y) {
    mvq_q6k<MVQ_R>(W, row_bytes, n_in, n_out, Xq, Xd, y);
}

// Y(:, k) = W X(:, k) for a tile of up to 16 tokens per blockIdx.y; each
// dequantized weight is reused for all tokens of the tile.
//   X(n_in, ntok), Y(n_out, ntok).  Launch: grid (ceil(n_out/8), ceil(ntok/16)), block 256.
#define MM_TILE 16
extern "C" __global__ void fi_matmul(const u8* W, long long row_bytes, int type, int n_in, int n_out,
                                     const float* X, float* Y, int ntok) {
    int row  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= n_out) return;
    int t0 = blockIdx.y * MM_TILE;
    int nt = min(MM_TILE, ntok - t0);
    const u8* r = W + (long long)row * row_bytes;
    const float* xt = X + (long long)t0 * n_in;
    float acc[MM_TILE];
#pragma unroll
    for (int k = 0; k < MM_TILE; ++k) acc[k] = 0.0f;
    for (int i = lane; i < n_in; i += 32) {
        float w = dq(r, type, i);
#pragma unroll
        for (int k = 0; k < MM_TILE; ++k)
            if (k < nt) acc[k] += w * xt[(long long)k * n_in + i];
    }
#pragma unroll
    for (int k = 0; k < MM_TILE; ++k) {
        float v = warp_sum(acc[k]);
        if (lane == 0 && k < nt) Y[(long long)(t0 + k) * n_out + row] = v;
    }
}

// ---------------------------------------------------------------------------
// K-quant mat-mul for prefill.  Block = 8 warps x MMK_RPW rows = 32 output
// rows, one tile of MMK_T tokens per blockIdx.y.  For every 256-weight
// super-block the block stages X(256, MMK_T) in shared memory (zero-padded
// past ntok), then each warp dequantizes 8 weights per lane per row into
// registers (same lane mapping as the mat-vec kernels) and applies them to all
// MMK_T tokens.  Weights are read once per token tile, X once per block.
//   Launch: grid (ceil(n_out/32), ceil(ntok/16)), block 256.  n_in % 256 == 0.
#define MMK_T   16
#define MMK_RPW 4

__device__ __forceinline__ void mmk_stage_x(float (*xs)[256], const float* X, int n_in,
                                            int t0, int nt, int b) {
    for (int idx = threadIdx.x; idx < MMK_T * 256; idx += blockDim.x) {
        int t = idx >> 8, i = idx & 255;
        xs[t][i] = t < nt ? X[(long long)(t0 + t) * n_in + b * 256 + i] : 0.0f;
    }
}

__device__ __forceinline__ void mmk_store(float (*acc)[MMK_T], float* Y, int row0, int n_out,
                                          int t0, int nt, int lane) {
#pragma unroll
    for (int r = 0; r < MMK_RPW; ++r)
#pragma unroll
        for (int t = 0; t < MMK_T; ++t) {
            float v = warp_sum(acc[r][t]);
            if (lane == 0 && t < nt && row0 + r < n_out) Y[(long long)(t0 + t) * n_out + row0 + r] = v;
        }
}

extern "C" __global__ void fi_matmul_q4k(const u8* W, long long row_bytes, int n_in, int n_out,
                                         const float* X, float* Y, int ntok) {
    __shared__ __align__(16) float xs[MMK_T][256];
    int lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * MMK_RPW;
    int t0 = blockIdx.y * MMK_T, nt = min(MMK_T, ntok - t0);
    int c = lane >> 3, l0 = (lane & 7) * 4;
    float acc[MMK_RPW][MMK_T];
#pragma unroll
    for (int r = 0; r < MMK_RPW; ++r)
#pragma unroll
        for (int t = 0; t < MMK_T; ++t) acc[r][t] = 0.0f;

    for (int b = 0; b < n_in / 256; ++b) {
        __syncthreads();
        mmk_stage_x(xs, X, n_in, t0, nt, b);
        __syncthreads();
        float wl[MMK_RPW][4], wh[MMK_RPW][4];
#pragma unroll
        for (int r = 0; r < MMK_RPW; ++r) {
            int row = min(row0 + r, n_out - 1);          // clamped rows are computed, never stored
            const u8* blk = W + (long long)row * row_bytes + b * 144;
            float d = h2f(rd16(blk)), dmin = h2f(rd16(blk + 2));
            int sc0, m0, sc1, m1;
            scale_min_k4(2 * c,     blk + 4, sc0, m0);
            scale_min_k4(2 * c + 1, blk + 4, sc1, m1);
            float dl = d * (float)sc0, ml = dmin * (float)m0;
            float dh = d * (float)sc1, mh = dmin * (float)m1;
            unsigned q4 = *reinterpret_cast<const unsigned*>(blk + 16 + 32 * c + l0);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                unsigned byte = (q4 >> (8 * k)) & 0xFFu;
                wl[r][k] = dl * (float)(byte & 15u) - ml;
                wh[r][k] = dh * (float)(byte >> 4)  - mh;
            }
        }
#pragma unroll
        for (int t = 0; t < MMK_T; ++t) {
            float4 xl = *reinterpret_cast<const float4*>(&xs[t][64 * c + l0]);
            float4 xh = *reinterpret_cast<const float4*>(&xs[t][64 * c + 32 + l0]);
#pragma unroll
            for (int r = 0; r < MMK_RPW; ++r)
                acc[r][t] += wl[r][0] * xl.x + wl[r][1] * xl.y + wl[r][2] * xl.z + wl[r][3] * xl.w
                           + wh[r][0] * xh.x + wh[r][1] * xh.y + wh[r][2] * xh.z + wh[r][3] * xh.w;
        }
    }
    mmk_store(acc, Y, row0, n_out, t0, nt, lane);
}

extern "C" __global__ void fi_matmul_q6k(const u8* W, long long row_bytes, int n_in, int n_out,
                                         const float* X, float* Y, int ntok) {
    __shared__ __align__(16) float xs[MMK_T][256];
    int lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * MMK_RPW;
    int t0 = blockIdx.y * MMK_T, nt = min(MMK_T, ntok - t0);
    int n = lane >> 4, j0 = (lane & 15) * 2, is = j0 / 16;
    float acc[MMK_RPW][MMK_T];
#pragma unroll
    for (int r = 0; r < MMK_RPW; ++r)
#pragma unroll
        for (int t = 0; t < MMK_T; ++t) acc[r][t] = 0.0f;

    for (int b = 0; b < n_in / 256; ++b) {
        __syncthreads();
        mmk_stage_x(xs, X, n_in, t0, nt, b);
        __syncthreads();
        float w1[MMK_RPW][2], w2[MMK_RPW][2], w3[MMK_RPW][2], w4[MMK_RPW][2];
#pragma unroll
        for (int r = 0; r < MMK_RPW; ++r) {
            int row = min(row0 + r, n_out - 1);
            const u8* blk = W + (long long)row * row_bytes + b * 210;
            const u8* ql = blk + n * 64;
            const u8* qh = blk + 128 + n * 32;
            const i8* sc = reinterpret_cast<const i8*>(blk + 192 + n * 8);
            float d = h2f(rd16(blk + 208));
            float d1 = d * (float)sc[is],     d2 = d * (float)sc[is + 2];
            float d3 = d * (float)sc[is + 4], d4 = d * (float)sc[is + 6];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                int l = j0 + k;
                int a = ql[l], c2 = ql[l + 32], h = qh[l];
                w1[r][k] = d1 * (float)(((a & 15)  | (((h >> 0) & 3) << 4)) - 32);
                w2[r][k] = d2 * (float)(((c2 & 15) | (((h >> 2) & 3) << 4)) - 32);
                w3[r][k] = d3 * (float)(((a >> 4)  | (((h >> 4) & 3) << 4)) - 32);
                w4[r][k] = d4 * (float)(((c2 >> 4) | (((h >> 6) & 3) << 4)) - 32);
            }
        }
        int base = n * 128 + j0;
#pragma unroll
        for (int t = 0; t < MMK_T; ++t) {
            float2 x1 = *reinterpret_cast<const float2*>(&xs[t][base]);
            float2 x2 = *reinterpret_cast<const float2*>(&xs[t][base + 32]);
            float2 x3 = *reinterpret_cast<const float2*>(&xs[t][base + 64]);
            float2 x4 = *reinterpret_cast<const float2*>(&xs[t][base + 96]);
#pragma unroll
            for (int r = 0; r < MMK_RPW; ++r)
                acc[r][t] += w1[r][0] * x1.x + w1[r][1] * x1.y + w2[r][0] * x2.x + w2[r][1] * x2.y
                           + w3[r][0] * x3.x + w3[r][1] * x3.y + w4[r][0] * x4.x + w4[r][1] * x4.y;
        }
    }
    mmk_store(acc, Y, row0, n_out, t0, nt, lane);
}

// ---------------------------------------------------------------------------
// Integer (dp4a) mat-mul for prefill, llama.cpp "MMQ" style.
//
// 1. fi_quantize_q8 turns every 32-value block of X into int8 + (scale d, sum s)
//      Xq : int8  [ntok][n_in]        Xd : float2 [ntok][n_in/32] = (d, sum x)
// 2. fi_mmq_q4k / fi_mmq_q6k: block = 8 warps x 4 rows, 16 tokens per blockIdx.y.
//    A warp sweeps 8 super-blocks (2048 inputs) per step; lane = (super-block
//    sbl = lane/4, quarter c = lane%4) owns 64 weights of one row, i.e. 16
//    __dp4a per row per token, and one float rescale per 32 weights.
//    Xq/Xd of the step are staged in shared memory (padded against bank conflicts).
//   Launch: grid (ceil(n_out/32), ceil(ntok/16)), block 256.  n_in % 256 == 0.

// One warp per 32-value block.  Launch: grid ceil(ntok*n_in/32 / 8), block 256.
extern "C" __global__ void fi_quantize_q8(const float* X, i8* Xq, float2* Xd, int n_in, int ntok) {
    long long blk = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (blk >= (long long)ntok * (n_in / 32)) return;
    float v = X[blk * 32 + lane];
    float amax = fabsf(v), sum = v;
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    float d = amax / 127.0f;
    Xq[blk * 32 + lane] = (i8)(d > 0.0f ? __float2int_rn(v / d) : 0);
    if (lane == 0) Xd[blk] = make_float2(d, sum);
}


#define MQ_T    16
#define MQ_RPW  4
#define MQ_PAD(i) ((i) + ((i) >> 4) * 4)       // int index -> padded shared index

// Stage ints [g*512, g*512+512) of Xq and blocks [g*64, g*64+64) of Xd.
__device__ __forceinline__ void mq_stage(int (*xq)[640], float2 (*xd)[64], const i8* Xq,
                                         const float2* Xd, int n_in, int t0, int nt, int g) {
    const int nint = n_in / 4, nblk = n_in / 32;
    for (int idx = threadIdx.x; idx < MQ_T * 512; idx += blockDim.x) {
        int t = idx >> 9, i = idx & 511, gi = g * 512 + i;
        xq[t][MQ_PAD(i)] = (t < nt && gi < nint)
            ? reinterpret_cast<const int*>(Xq)[(long long)(t0 + t) * nint + gi] : 0;
    }
    for (int idx = threadIdx.x; idx < MQ_T * 64; idx += blockDim.x) {
        int t = idx >> 6, j = idx & 63, gj = g * 64 + j;
        xd[t][j] = (t < nt && gj < nblk) ? Xd[(long long)(t0 + t) * nblk + gj] : make_float2(0.0f, 0.0f);
    }
}

__device__ __forceinline__ void mq_store(float (*acc)[MQ_T], float* Y, int row0, int n_out,
                                         int t0, int nt, int lane) {
#pragma unroll
    for (int r = 0; r < MQ_RPW; ++r)
#pragma unroll
        for (int t = 0; t < MQ_T; ++t) {
            float v = warp_sum(acc[r][t]);
            if (lane == 0 && t < nt && row0 + r < n_out) Y[(long long)(t0 + t) * n_out + row0 + r] = v;
        }
}

// Q4_K / Q5_K (FIVE) / Q8_0 (EIGHT) share the lane mapping: lane (sbl, c) owns
// inputs 64c .. 64c+63 of super-block sbl as two 32-blocks "lo" and "hi", each
// held as 8 ints of signed/unsigned bytes ready for __dp4a.  Q8_0 is treated
// as a virtual 256-super-block of 8 consecutive Q8_0 blocks.
template <int KIND>   // 4 = Q4_K, 5 = Q5_K, 8 = Q8_0
__device__ __forceinline__ void mmq_generic(const u8* W, long long row_bytes, int n_in, int n_out,
                                            const i8* Xq, const float2* Xd, float* Y, int ntok) {
    __shared__ __align__(16) int    xq[MQ_T][640];
    __shared__ __align__(16) float2 xd[MQ_T][64];
    int lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * MQ_RPW;
    int t0 = blockIdx.y * MQ_T, nt = min(MQ_T, ntok - t0);
    int sbl = lane >> 2, c = lane & 3, nsb = n_in / 256;
    float acc[MQ_RPW][MQ_T];
#pragma unroll
    for (int r = 0; r < MQ_RPW; ++r)
#pragma unroll
        for (int t = 0; t < MQ_T; ++t) acc[r][t] = 0.0f;

    for (int g = 0; g < (nsb + 7) / 8; ++g) {
        __syncthreads();
        mq_stage(xq, xd, Xq, Xd, n_in, t0, nt, g);
        __syncthreads();
        int b = min(g * 8 + sbl, nsb - 1);
        float on = g * 8 + sbl < nsb ? 1.0f : 0.0f;
        int wl[MQ_RPW][8], wh[MQ_RPW][8];
        float dl[MQ_RPW], dh[MQ_RPW], ml[MQ_RPW], mh[MQ_RPW];
#pragma unroll
        for (int r = 0; r < MQ_RPW; ++r) {
            int row = min(row0 + r, n_out - 1);
            const u8* rp = W + (long long)row * row_bytes;
            if (KIND == 8) {
                const u8* b0 = rp + (long long)(b * 8 + 2 * c) * 34;     // blocks 2c, 2c+1
                const u8* b1 = b0 + 34;
                dl[r] = on * h2f(rd16(b0)); dh[r] = on * h2f(rd16(b1));
                ml[r] = 0.0f; mh[r] = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) { wl[r][k] = (int)ld32_u16(b0 + 2 + 4 * k); wh[r][k] = (int)ld32_u16(b1 + 2 + 4 * k); }
            } else {
                const int BB = KIND == 5 ? 176 : 144, QS = KIND == 5 ? 48 : 16;
                const u8* blk = rp + (long long)b * BB;
                float d = h2f(rd16(blk)), dmin = h2f(rd16(blk + 2));
                int sc0, m0, sc1, m1;
                scale_min_k4(2 * c,     blk + 4, sc0, m0);
                scale_min_k4(2 * c + 1, blk + 4, sc1, m1);
                dl[r] = on * d * (float)sc0;    ml[r] = on * dmin * (float)m0;
                dh[r] = on * d * (float)sc1;    mh[r] = on * dmin * (float)m1;
                const unsigned M4 = 0x0F0F0F0Fu, M1 = 0x01010101u;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    unsigned q = *reinterpret_cast<const unsigned*>(blk + QS + 32 * c + 4 * k);
                    unsigned lo = q & M4, hi = (q >> 4) & M4;
                    if (KIND == 5) {
                        unsigned h = *reinterpret_cast<const unsigned*>(blk + 16 + 4 * k);
                        lo |= ((h >> (2 * c)) & M1) << 4;
                        hi |= ((h >> (2 * c + 1)) & M1) << 4;
                    }
                    wl[r][k] = (int)lo; wh[r][k] = (int)hi;
                }
            }
        }
        int il = sbl * 64 + 16 * c;                 // first int of the "lo" 32-block in the step
        int jb = sbl * 8 + 2 * c;                   // its 32-block index in the step
#pragma unroll
        for (int t = 0; t < MQ_T; ++t) {
            int4 xl0 = *reinterpret_cast<const int4*>(&xq[t][MQ_PAD(il)]);
            int4 xl1 = *reinterpret_cast<const int4*>(&xq[t][MQ_PAD(il + 4)]);
            int4 xh0 = *reinterpret_cast<const int4*>(&xq[t][MQ_PAD(il + 8)]);
            int4 xh1 = *reinterpret_cast<const int4*>(&xq[t][MQ_PAD(il + 12)]);
            float2 f0 = xd[t][jb], f1 = xd[t][jb + 1];
#pragma unroll
            for (int r = 0; r < MQ_RPW; ++r) {
                int sl = 0, sh = 0;
                sl = __dp4a(wl[r][0], xl0.x, sl); sh = __dp4a(wh[r][0], xh0.x, sh);
                sl = __dp4a(wl[r][1], xl0.y, sl); sh = __dp4a(wh[r][1], xh0.y, sh);
                sl = __dp4a(wl[r][2], xl0.z, sl); sh = __dp4a(wh[r][2], xh0.z, sh);
                sl = __dp4a(wl[r][3], xl0.w, sl); sh = __dp4a(wh[r][3], xh0.w, sh);
                sl = __dp4a(wl[r][4], xl1.x, sl); sh = __dp4a(wh[r][4], xh1.x, sh);
                sl = __dp4a(wl[r][5], xl1.y, sl); sh = __dp4a(wh[r][5], xh1.y, sh);
                sl = __dp4a(wl[r][6], xl1.z, sl); sh = __dp4a(wh[r][6], xh1.z, sh);
                sl = __dp4a(wl[r][7], xl1.w, sl); sh = __dp4a(wh[r][7], xh1.w, sh);
                acc[r][t] += dl[r] * f0.x * (float)sl + dh[r] * f1.x * (float)sh
                           - ml[r] * f0.y - mh[r] * f1.y;
            }
        }
    }
    mq_store(acc, Y, row0, n_out, t0, nt, lane);
}

extern "C" __global__ void __launch_bounds__(256)
fi_mmq_q4k(const u8* W, long long row_bytes, int n_in, int n_out,
           const i8* Xq, const float2* Xd, float* Y, int ntok) {
    mmq_generic<4>(W, row_bytes, n_in, n_out, Xq, Xd, Y, ntok);
}
extern "C" __global__ void __launch_bounds__(256)
fi_mmq_q5k(const u8* W, long long row_bytes, int n_in, int n_out,
           const i8* Xq, const float2* Xd, float* Y, int ntok) {
    mmq_generic<5>(W, row_bytes, n_in, n_out, Xq, Xd, Y, ntok);
}
extern "C" __global__ void __launch_bounds__(256)
fi_mmq_q8_0(const u8* W, long long row_bytes, int n_in, int n_out,
            const i8* Xq, const float2* Xd, float* Y, int ntok) {
    mmq_generic<8>(W, row_bytes, n_in, n_out, Xq, Xd, Y, ntok);
}

// Q6_K: lane = (super-block sbl = lane/4, half n = (lane/2)%2, h = lane%2) owns
// positions l = 16h..16h+15 of the four quarters of half n (64 weights, 4 scales).

extern "C" __global__ void __launch_bounds__(256)
fi_mmq_q6k(const u8* W, long long row_bytes, int n_in, int n_out,
           const i8* Xq, const float2* Xd, float* Y, int ntok) {
    __shared__ __align__(16) int    xq[MQ_T][640];
    __shared__ __align__(16) float2 xd[MQ_T][64];
    int lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * MQ_RPW;
    int t0 = blockIdx.y * MQ_T, nt = min(MQ_T, ntok - t0);
    int sbl = lane >> 2, n = (lane >> 1) & 1, h = lane & 1, nsb = n_in / 256;
    float acc[MQ_RPW][MQ_T];
#pragma unroll
    for (int r = 0; r < MQ_RPW; ++r)
#pragma unroll
        for (int t = 0; t < MQ_T; ++t) acc[r][t] = 0.0f;

    for (int g = 0; g < (nsb + 7) / 8; ++g) {
        __syncthreads();
        mq_stage(xq, xd, Xq, Xd, n_in, t0, nt, g);
        __syncthreads();
        int b = g * 8 + sbl;
        float on = b < nsb ? 1.0f : 0.0f;
        int q[MQ_RPW][4][4];                       // [row][quarter][int] signed bytes q-32
        float ds[MQ_RPW][4];
#pragma unroll
        for (int r = 0; r < MQ_RPW; ++r) {
            int row = min(row0 + r, n_out - 1);
            const u8* blk = W + (long long)row * row_bytes + (long long)min(b, nsb - 1) * 210;
            const u8* ql = blk + n * 64 + 16 * h;
            const u8* qh = blk + 128 + n * 32 + 16 * h;
            const i8* sc = reinterpret_cast<const i8*>(blk + 192 + n * 8 + h);
            float d = on * h2f(rd16(blk + 208));
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                unsigned A = ld32_u16(ql + 4 * k), C = ld32_u16(ql + 32 + 4 * k), H = ld32_u16(qh + 4 * k);
                const unsigned M4 = 0x0F0F0F0Fu, M2 = 0x03030303u;
                q[r][0][k] = (int)__vsub4((A & M4)        | ((H & M2) << 4),        0x20202020u);
                q[r][1][k] = (int)__vsub4((C & M4)        | (((H >> 2) & M2) << 4), 0x20202020u);
                q[r][2][k] = (int)__vsub4(((A >> 4) & M4) | (((H >> 4) & M2) << 4), 0x20202020u);
                q[r][3][k] = (int)__vsub4(((C >> 4) & M4) | (((H >> 6) & M2) << 4), 0x20202020u);
            }
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) ds[r][qq] = d * (float)sc[2 * qq];
        }
        int i0 = sbl * 64 + 32 * n + 4 * h;        // int index of quarter 0; quarter qq adds 8*qq
        int j0 = sbl * 8 + 4 * n;                  // 32-block of quarter 0
#pragma unroll
        for (int t = 0; t < MQ_T; ++t) {
            int4 x[4];
            float dx[4];
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) {
                x[qq]  = *reinterpret_cast<const int4*>(&xq[t][MQ_PAD(i0 + 8 * qq)]);
                dx[qq] = xd[t][j0 + qq].x;
            }
#pragma unroll
            for (int r = 0; r < MQ_RPW; ++r) {
                float a = 0.0f;
#pragma unroll
                for (int qq = 0; qq < 4; ++qq) {
                    int s = 0;
                    s = __dp4a(q[r][qq][0], x[qq].x, s);
                    s = __dp4a(q[r][qq][1], x[qq].y, s);
                    s = __dp4a(q[r][qq][2], x[qq].z, s);
                    s = __dp4a(q[r][qq][3], x[qq].w, s);
                    a += ds[r][qq] * dx[qq] * (float)s;
                }
                acc[r][t] += a;
            }
        }
    }
    mq_store(acc, Y, row0, n_out, t0, nt, lane);
}

// ---------------------------------------------------------------------------
// Tensor-core (int8 mma.sync m16n8k16) mat-mul for prefill, sm_80+.
//
// Same int8 activations as the dp4a path (fi_quantize_q8).  Block = 4 warps,
// tile = 64 output rows x TOK tokens (TOK = 64, Q2_K 32 to fit shared memory);
// per 256-input super-block the block decodes W into shared memory as int8 +
// per-16 scale (+ per-32 min for Q4_K/Q5_K/Q4_1/Q5_1) and stages Xq/Xd; warp w
// owns rows 16w..16w+15 and all TOK tokens (TOK/8 n8 tiles).  Types with one
// scale per 32 inputs chain the two k16 mma of a 32-input slice in int32 and
// rescale once by scale(row) * dx(token); Q2_K/Q3_K/Q6_K (per-16 scales)
// rescale every k16 slice.  The min terms are subtracted once per 32 inputs.
//   Launch: grid (ceil(n_out/64), ceil(ntok/TOK)), block 128.  n_in % 256 == 0
//   (Q8_0 and Q4_0..Q5_1: n_in % 32 == 0).
// In the compute_61 PTX the body is empty; the host only launches it on sm_80+.
#define TC_ROWS 64
#define TC_TOK(KIND) ((KIND) == 2 ? 32 : 64)      // tokens per block
#define TC_LD   68                                   // ints per row: 256 B + 16 B pad

__device__ __forceinline__ void mma_s8_16816(int& c0, int& c1, int& c2, int& c3, int a0, int a1, int b0) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};"
                 : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                 : "r"(a0), "r"(a1), "r"(b0), "r"(0), "r"(0), "r"(0), "r"(0));
#else
    c0 = c1 = c2 = c3 = 0;
#endif
}

// c += A * B (int32 accumulate)
__device__ __forceinline__ void mma_s8_16816_acc(int& c0, int& c1, int& c2, int& c3, int a0, int a1, int b0) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                 : "r"(a0), "r"(a1), "r"(b0));
#endif
}


// KIND: 2 = Q2_K, 3 = Q3_K, 4 = Q4_K, 5 = Q5_K, 6 = Q6_K, 8 = Q8_0, 40 = Q4_0, 41 = Q4_1,
// 50 = Q5_0, 51 = Q5_1
template <int KIND>
__device__ __forceinline__ void tc_generic(const u8* W, long long row_bytes, int n_in, int n_out,
                                           const i8* Xq, const float2* Xd, float* Y, int ntok) {
#if __CUDA_ARCH__ >= 800
    constexpr int TOK = TC_TOK(KIND), NJ = TOK / 8;
    constexpr bool PER32 = !(KIND == 2 || KIND == 3 || KIND == 6);
    constexpr bool HASMIN = KIND == 4 || KIND == 5 || KIND == 41 || KIND == 51;
    constexpr bool B32 = KIND == 8 || KIND >= 40;       // 32-weight blocks: n_in % 32 suffices
    constexpr int ROWS = TC_ROWS, NT = 128;
    __shared__ __align__(16) int    ws[TC_ROWS][TC_LD];
    __shared__ float                wd[TC_ROWS][16];    // scale per 16 inputs
    __shared__ float                wm[TC_ROWS][8];     // min per 32 inputs (K-quants with mins)
    __shared__ __align__(16) int    xs[TOK][TC_LD];
    __shared__ float2               xd[TOK][8];         // (dx, sum x) per 32 inputs
    __shared__ float                wm16[KIND == 2 ? TC_ROWS : 1][16];   // Q2_K: min per 16 inputs
    __shared__ int                  xs16[KIND == 2 ? TOK : 1][16];       // Q2_K: sum of int8 x per 16
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, tq = lane & 3;
    const int row0 = blockIdx.x * ROWS, t0 = blockIdx.y * TOK;
    // B32 types: the last 256-input step may be partial (e.g. n_in = 640); its
    // missing 32-blocks are zero in both W and X, so they add nothing.
    const int nint = n_in / 4, nblk = n_in / 32;
    const int nt = min(TOK, ntok - t0), nsb = B32 ? (nblk + 7) / 8 : n_in / 256;
    const int dr = tid >> 1, dh = tid & 1;            // decoder: row, half of the super-block
    const u8* wrow = W + (long long)min(row0 + dr, n_out - 1) * row_bytes;
    float acc[NJ][4];
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[j][e] = 0.0f;

    // X of the next super-block is prefetched into registers while the current
    // one is decoded and multiplied (hides the global-load latency).
    constexpr int XPT = TOK * 64 / NT, DPT = TOK * 8 / NT > 0 ? TOK * 8 / NT : 1;
    int xr[XPT];
    float2 dq[DPT];
    const int* Xi = reinterpret_cast<const int*>(Xq);
    auto load_x = [&](int bb) {
#pragma unroll
        for (int k = 0; k < XPT; ++k) {
            int idx = tid + NT * k, t = idx >> 6, i = idx & 63;
            xr[k] = (t < nt && bb * 64 + i < nint) ? Xi[(long long)(t0 + t) * nint + bb * 64 + i] : 0;
        }
#pragma unroll
        for (int k = 0; k < DPT; ++k) {
            int idx = tid + NT * k, t = idx >> 3, j = idx & 7;
            dq[k] = (idx < TOK * 8 && t < nt && bb * 8 + j < nblk) ? Xd[(long long)(t0 + t) * nblk + bb * 8 + j]
                                                  : make_float2(0.0f, 0.0f);
        }
    };
    load_x(0);

    for (int b = 0; b < nsb; ++b) {
        __syncthreads();
        // ---- stage X: TOK tokens x 64 ints, and (dx, sum) of 8 blocks
#pragma unroll
        for (int k = 0; k < XPT; ++k) {
            int idx = tid + NT * k;
            xs[idx >> 6][idx & 63] = xr[k];
        }
#pragma unroll
        for (int k = 0; k < DPT; ++k) {
            int idx = tid + NT * k;
            if (idx < TOK * 8) xd[idx >> 3][idx & 7] = dq[k];
        }
        if (b + 1 < nsb) load_x(b + 1);
        if (KIND == 2) {                                 // per-16 sums of the int8 activations
            __syncthreads();
            for (int idx = tid; idx < TOK * 16; idx += blockDim.x) {
                int t = idx >> 4, k = idx & 15, s = 0;
#pragma unroll
                for (int u = 0; u < 4; ++u) s = __dp4a(xs[t][4 * k + u], 0x01010101, s);
                xs16[t][k] = s;
            }
        }
        // ---- decode W: thread (dr, dh) writes 128 inputs of row dr
        if (KIND == 2 || KIND == 3) {
            // half n = dh: inputs n*128 + 32j + 16p + 4u.. come from bit plane j of
            // qs bytes n*32 + 16p + 4u..; sub-block (16 inputs) is = 8n + 2j + p
            const int n = dh;
            const u8* blk = wrow + (long long)b * (KIND == 3 ? 110 : 84);
            const u8* qs = blk + (KIND == 3 ? 32 : 16) + n * 32;
            const unsigned M2 = 0x03030303u;
#pragma unroll
            for (int p = 0; p < 2; ++p)
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    unsigned Q = ld32_u16(qs + 16 * p + 4 * u);
                    unsigned H = KIND == 3 ? ld32_u16(blk + 16 * p + 4 * u) : 0u;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        unsigned v = (Q >> (2 * j)) & M2;
                        if (KIND == 3) v = __vsub4(v | (((H >> (4 * n + j)) & 0x01010101u) << 2), 0x04040404u);
                        ws[dr][32 * n + 8 * j + 4 * p + u] = (int)v;
                    }
                }
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    int is = 8 * n + 2 * j + p;
                    if (KIND == 2) {
                        int sc = blk[is];
                        wd[dr][is] = h2f(rd16(blk + 80)) * (float)(sc & 15);
                        wm16[dr][is] = h2f(rd16(blk + 82)) * (float)(sc >> 4);
                    } else {
                        const u8* s = blk + 96;
                        int sc = (is < 8 ? (s[is] & 15) : (s[is - 8] >> 4)) |
                                 (((s[8 + (is & 3)] >> (2 * (is >> 2))) & 3) << 4);
                        wd[dr][is] = h2f(rd16(blk + 108)) * (float)(sc - 32);
                    }
                }
            if (dh == 0) {
#pragma unroll
                for (int q = 0; q < 8; ++q) wm[dr][q] = 0.0f;
            }
        } else if (KIND == 8) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                int blk = 4 * dh + q;
                bool in = b * 8 + blk < nblk;
                const u8* bp = wrow + (long long)(in ? b * 8 + blk : 0) * 34;
                float d = in ? h2f(rd16(bp)) : 0.0f;
                wd[dr][2 * blk] = d; wd[dr][2 * blk + 1] = d; wm[dr][blk] = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) ws[dr][blk * 8 + k] = in ? (int)ld32_u16(bp + 2 + 4 * k) : 0;
            }
        } else if (KIND == 40 || KIND == 41 || KIND == 50 || KIND == 51) {
            // 32-weight blocks: d (f16) [, m (f16)] [, qh (u32)], qs[16]; low nibbles are
            // weights 0..15, high nibbles 16..31.  _0 types: w = d (q - 8|16) (signed int8);
            // _1 types: w = d q + m, so wm = -m (the K-quant min path subtracts wm * sum x).
            const int BB = KIND == 40 ? 18 : KIND == 41 ? 20 : KIND == 50 ? 22 : 24;
            const int OQH = KIND == 50 ? 2 : 4, OQS = KIND == 40 ? 2 : KIND == 41 ? 4 : KIND == 50 ? 6 : 8;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                int blk = 4 * dh + q;
                bool in = b * 8 + blk < nblk;
                const u8* bp = wrow + (long long)(in ? b * 8 + blk : 0) * BB;
                float d = in ? h2f(rd16(bp)) : 0.0f;
                wd[dr][2 * blk] = d; wd[dr][2 * blk + 1] = d;
                wm[dr][blk] = (in && (KIND == 41 || KIND == 51)) ? -h2f(rd16(bp + 2)) : 0.0f;
                unsigned qh = (KIND == 50 || KIND == 51) ? ld32_u16(bp + OQH) : 0u;
                const unsigned M4 = 0x0F0F0F0Fu;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    unsigned Q = ld32_u16(bp + OQS + 4 * k);
                    unsigned lo = Q & M4, hi = (Q >> 4) & M4;
                    if (KIND == 50 || KIND == 51) {
                        lo |= qh_bits4(qh >> (4 * k));
                        hi |= qh_bits4(qh >> (16 + 4 * k));
                    }
                    if (KIND == 40) { lo = __vsub4(lo, 0x08080808u); hi = __vsub4(hi, 0x08080808u); }
                    if (KIND == 50) { lo = __vsub4(lo, 0x10101010u); hi = __vsub4(hi, 0x10101010u); }
                    ws[dr][blk * 8 + k] = in ? (int)lo : 0;
                    ws[dr][blk * 8 + 4 + k] = in ? (int)hi : 0;
                }
            }
        } else if (KIND == 6) {
            const u8* blk = wrow + (long long)b * 210;
            const int n = dh;
            const u8* ql = blk + n * 64;
            const u8* qh = blk + 128 + n * 32;
            const i8* sc = reinterpret_cast<const i8*>(blk + 192 + n * 8);
            float d = h2f(rd16(blk + 208));
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                unsigned A = ld32_u16(ql + 4 * k), C = ld32_u16(ql + 32 + 4 * k), H = ld32_u16(qh + 4 * k);
                const unsigned M4 = 0x0F0F0F0Fu, M2 = 0x03030303u;
                ws[dr][32 * n +  0 + k] = (int)__vsub4((A & M4)        | ((H & M2) << 4),        0x20202020u);
                ws[dr][32 * n +  8 + k] = (int)__vsub4((C & M4)        | (((H >> 2) & M2) << 4), 0x20202020u);
                ws[dr][32 * n + 16 + k] = (int)__vsub4(((A >> 4) & M4) | (((H >> 4) & M2) << 4), 0x20202020u);
                ws[dr][32 * n + 24 + k] = (int)__vsub4(((C >> 4) & M4) | (((H >> 6) & M2) << 4), 0x20202020u);
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                wd[dr][8 * n + 2 * q]     = d * (float)sc[2 * q];
                wd[dr][8 * n + 2 * q + 1] = d * (float)sc[2 * q + 1];
                wm[dr][4 * n + q] = 0.0f;
            }
        } else {
            const int BB = KIND == 5 ? 176 : 144, QS = KIND == 5 ? 48 : 16;
            const u8* blk = wrow + (long long)b * BB;
            float d = h2f(rd16(blk)), dmin = h2f(rd16(blk + 2));
#pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
                int c = 2 * dh + cc;                    // 64-input chunk: sub-blocks 2c, 2c+1
                int sc0, m0, sc1, m1;
                scale_min_k4(2 * c,     blk + 4, sc0, m0);
                scale_min_k4(2 * c + 1, blk + 4, sc1, m1);
                wd[dr][4 * c] = wd[dr][4 * c + 1] = d * (float)sc0;
                wd[dr][4 * c + 2] = wd[dr][4 * c + 3] = d * (float)sc1;
                wm[dr][2 * c] = dmin * (float)m0;
                wm[dr][2 * c + 1] = dmin * (float)m1;
                const unsigned M4 = 0x0F0F0F0Fu, M1 = 0x01010101u;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    unsigned q = *reinterpret_cast<const unsigned*>(blk + QS + 32 * c + 4 * k);
                    unsigned lo = q & M4, hi = (q >> 4) & M4;
                    if (KIND == 5) {
                        unsigned h = *reinterpret_cast<const unsigned*>(blk + 16 + 4 * k);
                        lo |= ((h >> (2 * c)) & M1) << 4;
                        hi |= ((h >> (2 * c + 1)) & M1) << 4;
                    }
                    ws[dr][16 * c + k] = (int)lo;
                    ws[dr][16 * c + 8 + k] = (int)hi;
                }
            }
        }
        __syncthreads();

        const int ra = 16 * warp + g, rb = ra + 8;
        if (PER32) {
            // ---- 8 slices of 32 inputs: two chained k16 mma, one rescale
#pragma unroll 2
            for (int kp = 0; kp < 8; ++kp) {
                const int a0 = ws[ra][kp * 8 + tq], a1 = ws[rb][kp * 8 + tq];
                const int a2 = ws[ra][kp * 8 + 4 + tq], a3 = ws[rb][kp * 8 + 4 + tq];
                const float sa = wd[ra][2 * kp], sb = wd[rb][2 * kp];
                const float ma = HASMIN ? wm[ra][kp] : 0.0f, mb = HASMIN ? wm[rb][kp] : 0.0f;
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    const int tA = 8 * j + 2 * tq;
                    int c0, c1, c2, c3;
                    mma_s8_16816(c0, c1, c2, c3, a0, a1, xs[8 * j + g][kp * 8 + tq]);
                    mma_s8_16816_acc(c0, c1, c2, c3, a2, a3, xs[8 * j + g][kp * 8 + 4 + tq]);
                    const float2 xa = xd[tA][kp], xb = xd[tA + 1][kp];
                    acc[j][0] += sa * xa.x * (float)c0;
                    acc[j][1] += sa * xb.x * (float)c1;
                    acc[j][2] += sb * xa.x * (float)c2;
                    acc[j][3] += sb * xb.x * (float)c3;
                    if (HASMIN) {
                        acc[j][0] -= ma * xa.y; acc[j][1] -= ma * xb.y;
                        acc[j][2] -= mb * xa.y; acc[j][3] -= mb * xb.y;
                    }
                }
            }
        } else {
        // ---- 16 k-slices of 16 inputs (per-16 scales)
#pragma unroll 4
        for (int kb = 0; kb < 16; ++kb) {
            int a0 = ws[ra][kb * 4 + tq], a1 = ws[rb][kb * 4 + tq];
            float sa = wd[ra][kb], sb = wd[rb][kb];
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                int tA = 8 * j + 2 * tq;
                int c0, c1, c2, c3;
                mma_s8_16816(c0, c1, c2, c3, a0, a1, xs[8 * j + g][kb * 4 + tq]);
                float dxa = xd[tA][kb >> 1].x, dxb = xd[tA + 1][kb >> 1].x;
                acc[j][0] += sa * dxa * (float)c0;
                acc[j][1] += sa * dxb * (float)c1;
                acc[j][2] += sb * dxa * (float)c2;
                acc[j][3] += sb * dxb * (float)c3;
            }
            if (KIND == 2) {                             // - dmin * m * sum(x) per 16 inputs
                float ma = wm16[ra][kb], mb = wm16[rb][kb];
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    int tA = 8 * j + 2 * tq;
                    float sxa = xd[tA][kb >> 1].x * (float)xs16[tA][kb];
                    float sxb = xd[tA + 1][kb >> 1].x * (float)xs16[tA + 1][kb];
                    acc[j][0] -= ma * sxa; acc[j][1] -= ma * sxb;
                    acc[j][2] -= mb * sxa; acc[j][3] -= mb * sxb;
                }
            }
        }
        }
    }
    // ---- store: c0/c1 -> row ra, tokens tA/tA+1; c2/c3 -> row rb
    const int ra = row0 + 16 * warp + g, rb = ra + 8;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        int tA = 8 * j + 2 * tq;
        if (tA < nt) {
            if (ra < n_out) Y[(long long)(t0 + tA) * n_out + ra] = acc[j][0];
            if (rb < n_out) Y[(long long)(t0 + tA) * n_out + rb] = acc[j][2];
        }
        if (tA + 1 < nt) {
            if (ra < n_out) Y[(long long)(t0 + tA + 1) * n_out + ra] = acc[j][1];
            if (rb < n_out) Y[(long long)(t0 + tA + 1) * n_out + rb] = acc[j][3];
        }
    }
#endif
}

#define TC_KERNEL(NAME, KIND)                                                              extern "C" __global__ void __launch_bounds__(128)                                         NAME(const u8* W, long long row_bytes, int n_in, int n_out,                                    const i8* Xq, const float2* Xd, float* Y, int ntok) {                                     tc_generic<KIND>(W, row_bytes, n_in, n_out, Xq, Xd, Y, ntok);                          }
TC_KERNEL(fi_tc_q2k, 2)
TC_KERNEL(fi_tc_q3k, 3)
TC_KERNEL(fi_tc_q4k, 4)
TC_KERNEL(fi_tc_q5k, 5)
TC_KERNEL(fi_tc_q6k, 6)
TC_KERNEL(fi_tc_q8_0, 8)
TC_KERNEL(fi_tc_q4_0, 40)
TC_KERNEL(fi_tc_q4_1, 41)
TC_KERNEL(fi_tc_q5_0, 50)
TC_KERNEL(fi_tc_q5_1, 51)

// out = w * x / rms(x), one block per token column.  Launch: grid ntok, block 1024.
extern "C" __global__ void fi_rmsnorm(float* out, const float* x, const float* w, int n, float eps) {
    out += (long long)blockIdx.x * n;
    x   += (long long)blockIdx.x * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += x[i] * x[i];
    ss = block_reduce(ss, 0);
    float inv = rsqrtf(ss / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = w[i] * (x[i] * inv);
}

// In-place RMSNorm of each head of v(hd, nheads).  Launch: grid nheads, block 128.
extern "C" __global__ void fi_rmsnorm_heads(float* v, const float* w, int hd, float eps) {
    float* h = v + (long long)blockIdx.x * hd;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) ss += h[i] * h[i];
    ss = block_reduce(ss, 0);
    float inv = rsqrtf(ss / (float)hd + eps);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) h[i] = w[i] * (h[i] * inv);
}

// y += x
extern "C" __global__ void fi_add(float* y, const float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}

// y(:, k) += b for every token column k of y(n, ntok)
extern "C" __global__ void fi_add_bias(float* y, const float* b, int n, int ntok) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (long long)n * ntok) y[i] += b[i % n];
}

// g = silu(g) * u
extern "C" __global__ void fi_swiglu(float* g, const float* u, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float a = g[i];
        g[i] = a / (1.0f + expf(-a)) * u[i];
    }
}

// g = gelu(g) * u  (tanh approximation, as ggml_gelu; Gemma's GEGLU)
extern "C" __global__ void fi_geglu(float* g, const float* u, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float a = g[i];
        g[i] = 0.5f * a * (1.0f + tanhf(0.7978845608028654f * a * (1.0f + 0.044715f * a * a))) * u[i];
    }
}

// Rotary embedding of v(hd, nheads, ntok); token k sits at position pos0 + k.
// neox != 0: pairs (i, i + n_rot/2); else (2i, 2i+1).  One thread per (pair, head, token).
template <typename T>
__device__ void rope_body(T* v, int hd, int nheads, int n_rot, int pos0, float theta, int neox,
                          int ntok, const float* ff) {   // ff: rope_freqs divisors or NULL
    int half = n_rot / 2;
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= half * nheads * ntok) return;
    int i = t % half, h = t / half;          // h = global head index across tokens
    int pos = pos0 + h / nheads;
    double ang = (double)pos * pow((double)theta, -2.0 * (double)i / (double)n_rot);
    if (ff) ang /= (double)ff[i];
    float c = (float)cos(ang), s = (float)sin(ang);
    int i0 = neox ? i : 2 * i;
    int i1 = neox ? i + half : 2 * i + 1;
    T* p = v + (long long)h * hd;
    float a = ldkv(p + i0), b = ldkv(p + i1);
    stkv(p + i0, a * c - b * s);
    stkv(p + i1, a * s + b * c);
}
extern "C" __global__ void fi_rope(float* v, int hd, int nheads, int n_rot, int pos0, float theta, int neox,
                                   int ntok, const float* ff) {
    rope_body(v, hd, nheads, n_rot, pos0, theta, neox, ntok, ff);
}
// fp16 KV cache (context shift re-rotates cached keys in place)
extern "C" __global__ void fi_rope_h(unsigned short* v, int hd, int nheads, int n_rot, int pos0, float theta,
                                     int neox, int ntok, const float* ff) {
    rope_body(v, hd, nheads, n_rot, pos0, theta, neox, ntok, ff);
}

// RoPE angles depend only on (position, pair), not on the layer: build the
// cos/sin table cs(2, n_rot/2, ntok) once per forward pass (in double, so it
// matches the CPU), and let every layer's fi_rope_cs read it.  FP64 is slow on
// consumer GPUs; per-layer recomputation cost ~13 % of a long prefill.
extern "C" __global__ void fi_rope_table(float* cs, int n_rot, int pos0, float theta, int ntok, const float* ff) {
    int half = n_rot / 2;
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= half * ntok) return;
    int i = t % half, pos = pos0 + t / half;
    double ang = (double)pos * pow((double)theta, -2.0 * (double)i / (double)n_rot);
    if (ff) ang /= (double)ff[i];
    cs[2 * t] = (float)cos(ang);
    cs[2 * t + 1] = (float)sin(ang);
}
// v(hd, nheads, ntok) rotated with the table: one thread per (pair, head, token)
extern "C" __global__ void fi_rope_cs(float* v, int hd, int nheads, int n_rot, int neox, int ntok,
                                      const float* cs) {
    int half = n_rot / 2;
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= half * nheads * ntok) return;
    int i = t % half, h = t / half;          // h = global head index across tokens
    const float* e = cs + 2 * ((h / nheads) * half + i);
    float c = e[0], s = e[1];
    int i0 = neox ? i : 2 * i;
    int i1 = neox ? i + half : 2 * i + 1;
    float* p = v + (long long)h * hd;
    float a = p[i0], b = p[i1];
    p[i0] = a * c - b * s;
    p[i1] = a * s + b * c;
}

// fp32 -> fp16 copy of n values (new K/V rows into an fp16 cache)
extern "C" __global__ void fi_store_h(const float* src, unsigned short* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f2h(src[i]);
}

// ---- fused per-layer glue (fewer launches per decode step, as llama.cpp fuses) ----
// After the Q/K/V projections, one kernel per layer instead of up to six:
// per-head RMSNorm of Q and K (qn / kn, NULL = none), RoPE from the cs table,
// and for an fp16 cache the fp16 stores of K (kh) and V (vh, NULL = fp32 cache).
// Same arithmetic, in the same order, as fi_rmsnorm_heads + fi_rope_cs + fi_store_h.
//   grid (nh + nkv [+ nkv when vh], ntok), block 128; hd <= 512.
extern "C" __global__ void fi_qkv_post(float* q, float* k, const float* v, const float* qn, const float* kn,
                                       int hd, int nh, int nkv, int n_rot, int neox, const float* cs, float eps,
                                       unsigned short* kh, unsigned short* vh) {
    __shared__ float sh[512];
    int hx = blockIdx.x, tok = blockIdx.y;
    if (hx >= nh + nkv) {                           // V head: fp16 store only
        long long o = ((long long)tok * nkv + (hx - nh - nkv)) * hd;
        for (int i = threadIdx.x; i < hd; i += blockDim.x) vh[o + i] = f2h(v[o + i]);
        return;
    }
    bool isq = hx < nh;
    long long o = isq ? ((long long)tok * nh + hx) * hd : ((long long)tok * nkv + (hx - nh)) * hd;
    float* p = (isq ? q : k) + o;
    const float* w = isq ? qn : kn;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) sh[i] = p[i];
    if (w) {
        float ss = 0.0f;
        for (int i = threadIdx.x; i < hd; i += blockDim.x) ss += sh[i] * sh[i];
        ss = block_reduce(ss, 0);
        float inv = rsqrtf(ss / (float)hd + eps);
        for (int i = threadIdx.x; i < hd; i += blockDim.x) sh[i] = w[i] * (sh[i] * inv);
    }
    __syncthreads();
    int half = n_rot / 2;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const float* e = cs + 2 * (tok * half + i);
        float c = e[0], sn = e[1];
        int i0 = neox ? i : 2 * i, i1 = neox ? i + half : 2 * i + 1;
        float a = sh[i0], b = sh[i1];
        sh[i0] = a * c - b * sn;
        sh[i1] = a * sn + b * c;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        p[i] = sh[i];
        if (!isq && kh) kh[o + i] = f2h(sh[i]);
    }
}

// Residual add fused with the next RMSNorm:  [r = pw * r / rms(r)]  (post-norm
// models, pw != NULL);  x += r;  out = w * x / rms(x)  (w == NULL: add only).
// One block per token column.  Launch: grid ntok, block 1024.
extern "C" __global__ void fi_add_rmsnorm(float* x, const float* r, const float* pw, const float* w,
                                          float* out, int n, float eps) {
    x += (long long)blockIdx.x * n;
    r += (long long)blockIdx.x * n;
    out += (long long)blockIdx.x * n;
    float inv2 = 1.0f;
    if (pw) {
        float ss = 0.0f;
        for (int i = threadIdx.x; i < n; i += blockDim.x) ss += r[i] * r[i];
        ss = block_reduce(ss, 0);
        inv2 = rsqrtf(ss / (float)n + eps);
    }
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float a = x[i] + (pw ? pw[i] * (r[i] * inv2) : r[i]);
        x[i] = a;
        ss += a * a;
    }
    if (!w) return;
    ss = block_reduce(ss, 0);
    float inv = rsqrtf(ss / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = w[i] * (x[i] * inv);
}

// Causal GQA attention, flash-decoding style (split-K + online softmax).
// Query token k sees cache positions 0 .. n_pos0 + k - 1, cut into chunks of
// ATT_CHUNK positions that run as independent blocks, so a long context is
// spread over many SMs instead of nh blocks walking it serially.
//   q(hd, nh, ntok), kc/vc(hd, nkv, max_seq), out(hd, nh, ntok)
//   part(hd + 2, nchunk_max, nh, ntok): per chunk (max score m, sum l, acc[hd]),
//   acc = sum_t exp(s_t - m) v_t (unnormalised)
#define ATT_CHUNK 256

// Launch: grid (nchunks, nh / gb, ntok), block 256; head_dim <= 256.
// GQA: one block serves gb (<= ATT_GMAX) query heads that share a KV head, so
// each K/V row of the chunk is read once for all of them.
// Scores: one warp per position (lanes stride head_dim, K reads coalesced).
// Values: blockDim/hd groups sum strided positions, then reduce in shared.
#define ATT_GMAX 8
template <typename T>
__device__ void attn_part(const float* q, const T* kc, const T* vc, float* part,
                          int hd, int nh, int nkv, int n_pos0, int nchunk_max, int gb, int chunk,
                          int win, float cap) {
    __shared__ float qs[ATT_GMAX][256];
    __shared__ float sc[ATT_GMAX][ATT_CHUNK];
    __shared__ float red[256];
    __shared__ float mxs[ATT_GMAX], sums[ATT_GMAX];
    int c = blockIdx.x, h0 = blockIdx.y * gb, k = blockIdx.z;
    int n_pos = n_pos0 + k;
    int t0 = c * chunk;                             // chunk <= ATT_CHUNK (decode uses smaller)
    if (t0 >= n_pos) return;                        // beyond this token's causal window
    int nt = min(chunk, n_pos - t0);
    int lo = win > 0 ? n_pos - win : 0;             // sliding window: first visible position
    if (t0 + nt <= lo) {                            // chunk entirely outside the window: empty partial
        for (int j = 0; j < gb; ++j) {
            float* P = part + (((long long)k * nh + h0 + j) * nchunk_max + c) * (hd + 2);
            for (int d = threadIdx.x; d < hd + 2; d += blockDim.x) P[d] = d == 0 ? -3.402823e38f : 0.0f;
        }
        return;
    }
    int g = h0 / (nh / nkv);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarp = blockDim.x >> 5;
    float scale = rsqrtf((float)hd);
    for (int j = 0; j < gb; ++j)
        for (int d = threadIdx.x; d < hd; d += blockDim.x) qs[j][d] = q[((long long)k * nh + h0 + j) * hd + d];
    __syncthreads();

    for (int i = warp; i < nt; i += nwarp) {
        if (t0 + i < lo) {                          // masked by the sliding window
            if (lane == 0) for (int j = 0; j < gb; ++j) sc[j][i] = -3.402823e38f;
            continue;
        }
        const T* kp = kc + ((long long)(t0 + i) * nkv + g) * hd;
        float s[ATT_GMAX];                          // fixed-bound unrolled loops keep s[] in registers
#pragma unroll
        for (int j = 0; j < ATT_GMAX; ++j) s[j] = 0.0f;
        for (int d = lane; d < hd; d += 32) {
            float kv = ldkv(kp + d);
#pragma unroll
            for (int j = 0; j < ATT_GMAX; ++j) if (j < gb) s[j] += qs[j][d] * kv;
        }
#pragma unroll
        for (int j = 0; j < ATT_GMAX; ++j) if (j < gb) {
            float r = warp_sum(s[j]) * scale;
            if (cap > 0.0f) r = cap * tanhf(r / cap);   // Gemma 2 attention softcap
            if (lane == 0) sc[j][i] = r;
        }
    }
    __syncthreads();
    for (int j = 0; j < gb; ++j) {                  // per-head softmax numerators
        float mx = -3.402823e38f;
        for (int i = threadIdx.x; i < nt; i += blockDim.x) mx = fmaxf(mx, sc[j][i]);
        mx = block_reduce(mx, 1);
        float sum = 0.0f;
        for (int i = threadIdx.x; i < nt; i += blockDim.x) {
            float e = sc[j][i] > -3.0e38f ? expf(sc[j][i] - mx) : 0.0f;
            sc[j][i] = e;
            sum += e;
        }
        sum = block_reduce(sum, 0);                 // also orders the sc[] writes
        if (threadIdx.x == 0) { mxs[j] = mx; sums[j] = sum; }
    }

    int ngrp = blockDim.x / hd, grp = threadIdx.x / hd, d = threadIdx.x % hd;
    float acc[ATT_GMAX];
#pragma unroll
    for (int j = 0; j < ATT_GMAX; ++j) acc[j] = 0.0f;
    if (grp < ngrp)
        for (int i = grp; i < nt; i += ngrp) {
            float v = ldkv(vc + ((long long)(t0 + i) * nkv + g) * hd + d);
#pragma unroll
            for (int j = 0; j < ATT_GMAX; ++j) if (j < gb) acc[j] += sc[j][i] * v;
        }
#pragma unroll
    for (int j = 0; j < ATT_GMAX; ++j) if (j < gb) {
        __syncthreads();
        if (grp < ngrp) red[threadIdx.x] = acc[j];
        __syncthreads();
        float* P = part + (((long long)k * nh + h0 + j) * nchunk_max + c) * (hd + 2);
        if (grp == 0) {
            float a = acc[j];
            for (int p = 1; p < ngrp; ++p) a += red[p * hd + d];
            P[2 + d] = a;
        }
        if (threadIdx.x == 0) { P[0] = mxs[j]; P[1] = sums[j]; }
    }
}
extern "C" __global__ void fi_attn_part(const float* q, const float* kc, const float* vc, float* part,
                                        int hd, int nh, int nkv, int n_pos0, int nchunk_max, int gb, int chunk,
                                        int win, float cap) {
    attn_part(q, kc, vc, part, hd, nh, nkv, n_pos0, nchunk_max, gb, chunk, win, cap);
}
extern "C" __global__ void fi_attn_part_h(const float* q, const unsigned short* kc, const unsigned short* vc,
                                          float* part, int hd, int nh, int nkv, int n_pos0, int nchunk_max,
                                          int gb, int chunk, int win, float cap) {
    attn_part(q, kc, vc, part, hd, nh, nkv, n_pos0, nchunk_max, gb, chunk, win, cap);
}

// Decode attention for head_dim 64 / 128 / 256 (flash-attn "vec" style, as in
// llama.cpp): lane owns D = HD/32 consecutive dims, loaded as one vector; each
// of the 4 warps walks every 4th position of the chunk with its own online
// softmax (no block-wide reductions per position), and the warps merge once
// at the end.  Same grid and partial format as fi_attn_part; block 128.
template <int D> __device__ __forceinline__ void ld_row(const float* p, float* r) {
    if (D == 2) { float2 a = *reinterpret_cast<const float2*>(p); r[0] = a.x; r[1] = a.y; }
    else {
#pragma unroll
        for (int e = 0; e < D; e += 4) {
            float4 a = *reinterpret_cast<const float4*>(p + e);
            r[e] = a.x; r[e + 1] = a.y; r[e + 2] = a.z; r[e + 3] = a.w;
        }
    }
}
template <int D> __device__ __forceinline__ void ld_row(const unsigned short* p, float* r) {
    unsigned w[D / 2];
    if (D == 2) w[0] = *reinterpret_cast<const unsigned*>(p);
    else if (D == 4) { uint2 a = *reinterpret_cast<const uint2*>(p); w[0] = a.x; w[1] = a.y; }
    else {
#pragma unroll
        for (int e = 0; e < D / 8; ++e) {
            uint4 a = *reinterpret_cast<const uint4*>(p + 8 * e);
            w[4 * e] = a.x; w[4 * e + 1] = a.y; w[4 * e + 2] = a.z; w[4 * e + 3] = a.w;
        }
    }
#pragma unroll
    for (int e = 0; e < D / 2; ++e) { r[2 * e] = h2f(w[e] & 0xFFFFu); r[2 * e + 1] = h2f(w[e] >> 16); }
}

#define AD_WARPS 4
template <int HD, typename T>
__device__ void attn_dec(const float* q, const T* kc, const T* vc, float* part,
                         int nh, int nkv, int n_pos, int nchunk_max, int gb, int chunk, int win, float cap,
                         float* smem) {
    constexpr int D = HD / 32;
    float (*sm_m)[ATT_GMAX] = reinterpret_cast<float (*)[ATT_GMAX]>(smem);
    float (*sm_l)[ATT_GMAX] = reinterpret_cast<float (*)[ATT_GMAX]>(smem + AD_WARPS * ATT_GMAX);
    float (*sm_a)[ATT_GMAX][HD] = reinterpret_cast<float (*)[ATT_GMAX][HD]>(smem + 2 * AD_WARPS * ATT_GMAX);
    int c = blockIdx.x, h0 = blockIdx.y * gb;
    int t0 = c * chunk;
    if (t0 >= n_pos) return;
    int nt = min(chunk, n_pos - t0);
    int lo = win > 0 ? n_pos - win : 0;
    if (t0 + nt <= lo) {                            // chunk entirely outside the window: empty partial
        for (int j = 0; j < gb; ++j) {
            float* P = part + ((long long)(h0 + j) * nchunk_max + c) * (HD + 2);
            for (int d = threadIdx.x; d < HD + 2; d += blockDim.x) P[d] = d == 0 ? -3.402823e38f : 0.0f;
        }
        return;
    }
    int g = h0 / (nh / nkv);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float scale = rsqrtf((float)HD);
    float qr[ATT_GMAX][D], acc[ATT_GMAX][D], m[ATT_GMAX], l[ATT_GMAX];
#pragma unroll
    for (int j = 0; j < ATT_GMAX; ++j) {
        m[j] = -3.402823e38f; l[j] = 0.0f;
#pragma unroll
        for (int e = 0; e < D; ++e) { acc[j][e] = 0.0f; qr[j][e] = 0.0f; }
        if (j < gb) {
            ld_row<D>(q + (long long)(h0 + j) * HD + lane * D, qr[j]);
#pragma unroll
            for (int e = 0; e < D; ++e) qr[j][e] *= scale;
        }
    }
    for (int i = max(warp, ((lo - t0 + AD_WARPS - 1 - warp) / AD_WARPS) * AD_WARPS + warp); i < nt; i += AD_WARPS) {
        long long off = ((long long)(t0 + i) * nkv + g) * HD + lane * D;
        float kr[D], vr[D];
        ld_row<D>(kc + off, kr);
        ld_row<D>(vc + off, vr);
#pragma unroll
        for (int j = 0; j < ATT_GMAX; ++j) if (j < gb) {
            float s = 0.0f;
#pragma unroll
            for (int e = 0; e < D; ++e) s += qr[j][e] * kr[e];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (cap > 0.0f) s = cap * tanhf(s / cap);
            float mn = fmaxf(m[j], s);
            float alpha = __expf(m[j] - mn), p = __expf(s - mn);
            m[j] = mn;
            l[j] = l[j] * alpha + p;
#pragma unroll
            for (int e = 0; e < D; ++e) acc[j][e] = acc[j][e] * alpha + p * vr[e];
        }
    }
#pragma unroll
    for (int j = 0; j < ATT_GMAX; ++j) if (j < gb) {
#pragma unroll
        for (int e = 0; e < D; ++e) sm_a[warp][j][lane * D + e] = acc[j][e];
        if (lane == 0) { sm_m[warp][j] = m[j]; sm_l[warp][j] = l[j]; }
    }
    __syncthreads();
    for (int j = 0; j < gb; ++j) {
        float M = -3.402823e38f;
#pragma unroll
        for (int w = 0; w < AD_WARPS; ++w) M = fmaxf(M, sm_m[w][j]);
        float wt[AD_WARPS], L = 0.0f;
#pragma unroll
        for (int w = 0; w < AD_WARPS; ++w) {
            wt[w] = sm_l[w][j] > 0.0f ? __expf(sm_m[w][j] - M) : 0.0f;
            L += wt[w] * sm_l[w][j];
        }
        float* P = part + ((long long)(h0 + j) * nchunk_max + c) * (HD + 2);
        for (int d = threadIdx.x; d < HD; d += blockDim.x) {
            float a = 0.0f;
#pragma unroll
            for (int w = 0; w < AD_WARPS; ++w) a += wt[w] * sm_a[w][j][d];
            P[2 + d] = a;
        }
        if (threadIdx.x == 0) { P[0] = M; P[1] = L; }
    }
}
template <typename T>
__device__ void attn_dec_any(const float* q, const T* kc, const T* vc, float* part, int hd, int nh, int nkv,
                             int n_pos, int nchunk_max, int gb, int chunk, int win, float cap) {
    __shared__ __align__(16) float smem[2 * AD_WARPS * ATT_GMAX + AD_WARPS * ATT_GMAX * 256];
    if (hd == 64)       attn_dec<64>(q, kc, vc, part, nh, nkv, n_pos, nchunk_max, gb, chunk, win, cap, smem);
    else if (hd == 128) attn_dec<128>(q, kc, vc, part, nh, nkv, n_pos, nchunk_max, gb, chunk, win, cap, smem);
    else                attn_dec<256>(q, kc, vc, part, nh, nkv, n_pos, nchunk_max, gb, chunk, win, cap, smem);
}
// Same arguments as fi_attn_part (ntok = 1); hd must be 64, 128 or 256.
extern "C" __global__ void __launch_bounds__(128)
fi_attn_dec(const float* q, const float* kc, const float* vc, float* part, int hd, int nh, int nkv,
            int n_pos0, int nchunk_max, int gb, int chunk, int win, float cap) {
    attn_dec_any(q, kc, vc, part, hd, nh, nkv, n_pos0, nchunk_max, gb, chunk, win, cap);
}
extern "C" __global__ void __launch_bounds__(128)
fi_attn_dec_h(const float* q, const unsigned short* kc, const unsigned short* vc, float* part, int hd, int nh,
              int nkv, int n_pos0, int nchunk_max, int gb, int chunk, int win, float cap) {
    attn_dec_any(q, kc, vc, part, hd, nh, nkv, n_pos0, nchunk_max, gb, chunk, win, cap);
}

// Prefill variant of fi_attn_part: a block takes R query rows = TQ tokens x gb
// heads of one KV group and one ATT_CHUNK of positions, and walks it in tiles
// of TK positions held in shared memory, so each K/V row is read once per
// TQ tokens instead of once per token.  Online softmax across the tiles; the
// output is the same per-chunk partial (m, l, acc) as fi_attn_part.
//   R = min(32, 4096/hd), TK = min(32, 2048/hd), TQ = R / gb
// Launch: grid (nchunks, nh / gb, ceil(ntok / TQ)), block 256; head_dim <= 256.
template <typename T>
__device__ void attn_part_tile(const float* q, const T* kc, const T* vc, float* part,
                               int hd, int nh, int nkv, int n_pos0, int nchunk_max, int gb, int ntok,
                               int win, float cap) {
    __shared__ float qs[4096];                      // R x hd
    __shared__ float ks[2080];                      // TK x (hd + 1), padded against bank conflicts
    __shared__ float vs[2048];                      // TK x hd
    __shared__ float ps[1024];                      // R x TK probabilities of the tile
    __shared__ float rm[32], rl[32], ra[32];        // running max / sum, rescale factor per row
    const int R  = min(32, 4096 / hd), TK = min(32, 2048 / hd);
    const int TQ = R / gb, rows = TQ * gb;
    int c = blockIdx.x, h0 = blockIdx.y * gb, k0 = blockIdx.z * TQ;
    int t0 = c * ATT_CHUNK;
    int kmax = min(ntok, k0 + TQ) - 1;              // last token of the tile
    if (t0 >= n_pos0 + kmax) return;                // chunk outside every row's window
    int t_end = min(t0 + ATT_CHUNK, n_pos0 + kmax);
    int g = h0 / (nh / nkv);
    float scale = rsqrtf((float)hd);
    int tid = threadIdx.x;

    for (int e = tid; e < rows * hd; e += blockDim.x) {
        int r = e / hd, d = e % hd, kk = k0 + r / gb;
        qs[e] = kk < ntok ? q[((long long)kk * nh + h0 + r % gb) * hd + d] * scale : 0.0f;
    }
    if (tid < rows) { rm[tid] = -3.402823e38f; rl[tid] = 0.0f; }
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    for (int ta = t0; ta < t_end; ta += TK) {
        int nk = min(TK, t_end - ta);
        __syncthreads();                            // previous tile fully consumed
        for (int e = tid; e < nk * hd; e += blockDim.x) {
            int j = e / hd, d = e % hd;
            long long src = ((long long)(ta + j) * nkv + g) * hd + d;
            ks[j * (hd + 1) + d] = ldkv(kc + src);
            vs[e] = ldkv(vc + src);
        }
        __syncthreads();
        for (int e = tid; e < rows * TK; e += blockDim.x) {   // scores, causal mask
            int r = e / TK, j = e % TK, kk = k0 + r / gb;
            float s = -3.402823e38f;
            if (j < nk && kk < ntok && ta + j < n_pos0 + kk && (win <= 0 || ta + j >= n_pos0 + kk - win)) {
                s = 0.0f;
                const float* qr = qs + r * hd;
                const float* kr = ks + j * (hd + 1);
                for (int d = 0; d < hd; ++d) s += qr[d] * kr[d];
                if (cap > 0.0f) s = cap * tanhf(s / cap);
            }
            ps[e] = s;
        }
        __syncthreads();
        if (tid < rows) {                           // online softmax update per row
            float mo = rm[tid], mn = mo;
            for (int j = 0; j < nk; ++j) mn = fmaxf(mn, ps[tid * TK + j]);
            float sum = 0.0f;
            for (int j = 0; j < TK; ++j) {
                float s = ps[tid * TK + j];
                float p = (j < nk && s > -3.0e38f) ? expf(s - mn) : 0.0f;
                ps[tid * TK + j] = p;
                sum += p;
            }
            float a = mo > -3.0e38f ? expf(mo - mn) : 0.0f;
            ra[tid] = a;
            rl[tid] = rl[tid] * a + sum;
            rm[tid] = mn;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            int e = tid + i * 256;
            if (e < rows * hd) {
                int r = e / hd, d = e % hd;
                float a = acc[i] * ra[r];
                for (int j = 0; j < nk; ++j) a += ps[r * TK + j] * vs[j * hd + d];
                acc[i] = a;
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int e = tid + i * 256;
        if (e < rows * hd) {
            int r = e / hd, d = e % hd, kk = k0 + r / gb;
            if (kk < ntok && t0 < n_pos0 + kk) {
                float* P = part + (((long long)kk * nh + h0 + r % gb) * nchunk_max + c) * (hd + 2);
                P[2 + d] = acc[i];
                if (d == 0) { P[0] = rm[r]; P[1] = rl[r]; }
            }
        }
    }
}
extern "C" __global__ void fi_attn_part_tile(const float* q, const float* kc, const float* vc, float* part,
                                             int hd, int nh, int nkv, int n_pos0, int nchunk_max, int gb,
                                             int ntok, int win, float cap) {
    attn_part_tile(q, kc, vc, part, hd, nh, nkv, n_pos0, nchunk_max, gb, ntok, win, cap);
}
extern "C" __global__ void fi_attn_part_tile_h(const float* q, const unsigned short* kc,
                                               const unsigned short* vc, float* part, int hd, int nh, int nkv,
                                               int n_pos0, int nchunk_max, int gb, int ntok, int win,
                                               float cap) {
    attn_part_tile(q, kc, vc, part, hd, nh, nkv, n_pos0, nchunk_max, gb, ntok, win, cap);
}

// ---- tensor-core flash attention for prefill (fp16 KV cache, sm_80+) ----
// mma.sync m16n8k16 f16 x f16 -> f32.  Fragment layout (g = lane/4, tq = lane%4):
//   A (16x16, row): a0 = A[g][2tq..+1], a1 = A[g+8][2tq..+1], a2 = A[g][2tq+8..+9], a3 = A[g+8][2tq+8..+9]
//   B (16x8, col):  b0 = B[2tq..+1][g], b1 = B[2tq+8..+9][g]
//   C (16x8):       c0,c1 = C[g][2tq..+1], c2,c3 = C[g+8][2tq..+1]
__device__ __forceinline__ void mma_f16_16816(float* c, const unsigned* a, unsigned b0, unsigned b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    return (unsigned)f2h(lo) | ((unsigned)f2h(hi) << 16);
}
__device__ __forceinline__ unsigned pack_u16(unsigned short lo, unsigned short hi) {
    return (unsigned)lo | ((unsigned)hi << 16);
}

#define FA_BR 64           // query rows per block: 4 warps x 16
#define FA_BC 64           // cache positions per K/V tile
#define FA_NEG (-1.0e30f)  // masked score

// Block: rows = (64 / gb) tokens x gb heads of one KV group, one ATT_CHUNK of
// positions; writes the same (m, l, acc) partials as fi_attn_part.  S = Q K^T
// stays in registers and its C fragments are reused directly as the A
// fragments of P V (FlashAttention-2 style).  Launch: grid (nchunks, nh / gb,
// ceil(ntok / (64 / gb))), block 128.
template <int HD, int BC = FA_BC>
__device__ void fa_tc(const float* q, const unsigned short* kc, const unsigned short* vc, float* part,
                      int nh, int nkv, int n_pos0, int nchunk_max, int gb, int ntok, int win, float cap) {
#if __CUDA_ARCH__ >= 800
    constexpr int LD = HD + 8;                      // padded shared row (halves): conflict-free fragments
    __shared__ __align__(16) unsigned short ks[BC * LD];
    __shared__ __align__(16) unsigned short vs[BC * LD];
    const int tqk = FA_BR / gb;                     // tokens per block
    int c = blockIdx.x, h0 = blockIdx.y * gb, k0 = blockIdx.z * tqk;
    int t0 = c * ATT_CHUNK;
    int kmax = min(ntok, k0 + tqk) - 1;
    if (t0 >= n_pos0 + kmax) return;
    int t_end = min(t0 + ATT_CHUNK, n_pos0 + kmax);
    int g = h0 / (nh / nkv);
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gq = lane >> 2, tq = lane & 3;

    // this thread's two rows (gq and gq + 8 of the warp's 16): token, head, causal limit
    int row[2], lim[2];
    for (int i = 0; i < 2; ++i) {
        int r = warp * 16 + gq + 8 * i, kk = k0 + r / gb;
        row[i] = r;
        lim[i] = (r < tqk * gb && kk < ntok) ? n_pos0 + kk : 0;   // 0: invalid row, all masked
    }
    const float scale = rsqrtf((float)HD);
    unsigned qa[HD / 16][4];                        // Q fragments (scaled), fp16
#pragma unroll
    for (int s = 0; s < HD / 16; ++s)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int i = j & 1, col = s * 16 + tq * 2 + (j >> 1) * 8;
            float x0 = 0.0f, x1 = 0.0f;
            if (lim[i] > 0) {
                const float* qr = q + ((long long)(k0 + row[i] / gb) * nh + h0 + row[i] % gb) * HD;
                x0 = qr[col] * scale; x1 = qr[col + 1] * scale;
            }
            qa[s][j] = pack_h2(x0, x1);
        }
    float o[HD / 8][4];
#pragma unroll
    for (int d = 0; d < HD / 8; ++d) o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.0f;
    float m[2] = {FA_NEG, FA_NEG}, l[2] = {0.0f, 0.0f};

    for (int ta = t0; ta < t_end; ta += BC) {
        int nk = min(BC, t_end - ta);
        __syncthreads();
        for (int e = tid; e < BC * HD / 2; e += blockDim.x) {   // 2 halves per 32-bit word
            int j = e / (HD / 2), d2 = e % (HD / 2);
            unsigned kw = 0, vw = 0;
            if (j < nk) {                           // zero-fill past the end (no NaN in P V)
                long long off = ((long long)(ta + j) * nkv + g) * HD;
                kw = ((const unsigned*)(kc + off))[d2];
                vw = ((const unsigned*)(vc + off))[d2];
            }
            ((unsigned*)(ks + j * LD))[d2] = kw;
            ((unsigned*)(vs + j * LD))[d2] = vw;
        }
        __syncthreads();

        float sc[BC / 8][4];                     // S tile, 16 rows x 64 positions per warp
#pragma unroll
        for (int n = 0; n < BC / 8; ++n) {
            sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.0f;
            const unsigned short* kr = ks + (n * 8 + gq) * LD + tq * 2;
#pragma unroll
            for (int s = 0; s < HD / 16; ++s)
                mma_f16_16816(sc[n], qa[s], *(const unsigned*)(kr + s * 16), *(const unsigned*)(kr + s * 16 + 8));
        }
        float mx[2] = {FA_NEG, FA_NEG};
#pragma unroll
        for (int n = 0; n < BC / 8; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int i = j >> 1, t = ta + n * 8 + tq * 2 + (j & 1);
                if (cap > 0.0f) sc[n][j] = cap * tanhf(sc[n][j] / cap);
                if (t >= lim[i] || (win > 0 && t < lim[i] - win))
                    sc[n][j] = FA_NEG;              // causal mask (also covers t >= t_end), sliding window
                mx[i] = fmaxf(mx[i], sc[n][j]);
            }
        float alpha[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {               // the 4 lanes of a quad share a row
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
            float mn = fmaxf(m[i], mx[i]);
            alpha[i] = expf(m[i] - mn);             // m = FA_NEG -> exp(0) = 1, acc still 0
            m[i] = mn;
            l[i] *= alpha[i];
        }
#pragma unroll
        for (int n = 0; n < BC / 8; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int i = j >> 1;
                float p = sc[n][j] <= 0.5f * FA_NEG ? 0.0f : expf(sc[n][j] - m[i]);
                sc[n][j] = p;
                l[i] += p;                          // per-lane partial; quad-reduced at the end
            }
#pragma unroll
        for (int d = 0; d < HD / 8; ++d) {
            o[d][0] *= alpha[0]; o[d][1] *= alpha[0];
            o[d][2] *= alpha[1]; o[d][3] *= alpha[1];
        }
#pragma unroll
        for (int s = 0; s < BC / 16; ++s) {      // O += P V over 16 positions per step
            unsigned pa[4] = {pack_h2(sc[2 * s][0], sc[2 * s][1]), pack_h2(sc[2 * s][2], sc[2 * s][3]),
                              pack_h2(sc[2 * s + 1][0], sc[2 * s + 1][1]),
                              pack_h2(sc[2 * s + 1][2], sc[2 * s + 1][3])};
            const unsigned short* v0 = vs + (s * 16 + tq * 2) * LD + gq;
#pragma unroll
            for (int d = 0; d < HD / 8; ++d) {
                unsigned b0 = pack_u16(v0[d * 8], v0[LD + d * 8]);
                unsigned b1 = pack_u16(v0[8 * LD + d * 8], v0[9 * LD + d * 8]);
                mma_f16_16816(o[d], pa, b0, b1);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (lim[i] <= t0) continue;                 // row's window does not reach this chunk
        int kk = k0 + row[i] / gb, h = h0 + row[i] % gb;
        float* P = part + (((long long)kk * nh + h) * nchunk_max + c) * (HD + 2);
        if (tq == 0) { P[0] = m[i]; P[1] = l[i]; }
#pragma unroll
        for (int d = 0; d < HD / 8; ++d) {
            P[2 + d * 8 + tq * 2]     = o[d][2 * i];
            P[2 + d * 8 + tq * 2 + 1] = o[d][2 * i + 1];
        }
    }
#endif
}
extern "C" __global__ void fi_fa_tc64(const float* q, const unsigned short* kc, const unsigned short* vc,
                                      float* part, int nh, int nkv, int n_pos0, int nchunk_max, int gb, int ntok,
                                      int win, float cap) {
    fa_tc<64>(q, kc, vc, part, nh, nkv, n_pos0, nchunk_max, gb, ntok, win, cap);
}
extern "C" __global__ void fi_fa_tc128(const float* q, const unsigned short* kc, const unsigned short* vc,
                                      float* part, int nh, int nkv, int n_pos0, int nchunk_max, int gb, int ntok,
                                      int win, float cap) {
    fa_tc<128>(q, kc, vc, part, nh, nkv, n_pos0, nchunk_max, gb, ntok, win, cap);
}
// head_dim 256 (Gemma 2/3): 32-position K/V tiles keep shared memory at 33 KB
// and the S tile small enough that Q (64 regs) and O (128 regs) stay in registers.
extern "C" __global__ void __launch_bounds__(128)
fi_fa_tc256(const float* q, const unsigned short* kc, const unsigned short* vc,
            float* part, int nh, int nkv, int n_pos0, int nchunk_max, int gb, int ntok,
            int win, float cap) {
    fa_tc<256, 32>(q, kc, vc, part, nh, nkv, n_pos0, nchunk_max, gb, ntok, win, cap);
}

// Merge the chunks of fi_attn_part (chunk positions each).  Launch: grid (nh, ntok), block hd.
extern "C" __global__ void fi_attn_combine(const float* part, float* out, int hd, int nh, int n_pos0,
                                           int nchunk_max, int chunk) {
    int h = blockIdx.x, k = blockIdx.y, d = threadIdx.x;
    if (d >= hd) return;
    int nc = (n_pos0 + k + chunk - 1) / chunk;
    const float* P = part + ((long long)k * nh + h) * nchunk_max * (hd + 2);
    float M = -3.402823e38f;
    for (int c = 0; c < nc; ++c) M = fmaxf(M, P[c * (hd + 2)]);
    float L = 0.0f, acc = 0.0f;
    for (int c = 0; c < nc; ++c) {
        const float* pc = P + c * (hd + 2);
        float w = expf(pc[0] - M);
        L += w * pc[1];
        acc += w * pc[2 + d];
    }
    out[((long long)k * nh + h) * hd + d] = acc / L;
}

// ---------------------------------------------------------------------------
// Tensor-core mat-mul for F16 / BF16 weights (prefill, sm_80+).
// mma.sync m16n8k16 f16/bf16 -> f32.  Block = 4 warps, tile = 64 rows x 64
// tokens, k-step 32.  Activations are converted from FP32 to f16 (bf16 for
// BF16 weights) while staged; the next k-step of W and X is prefetched into
// registers during the mma of the current one.  Shared rows are padded to 40
// halves so fragment loads are conflict-free.
//   Launch: grid (ceil(n_out/64), ceil(ntok/64)), block 128.  n_in % 32 == 0,
//   W rows and X 16-byte aligned.
__device__ __forceinline__ unsigned short f2bf(float f) {          // round to nearest even
    unsigned u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (unsigned short)(u >> 16);
}
__device__ __forceinline__ void mma_bf16_16816(float* c, const unsigned* a, unsigned b0, unsigned b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

template <bool BF>
__device__ __forceinline__ void tch_generic(const u8* W, long long row_bytes, int n_in, int n_out,
                                            const float* X, float* Y, int ntok) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) unsigned short ws[64][40];
    __shared__ __align__(16) unsigned short xs[64][40];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tq = lane & 3;
    const int row0 = blockIdx.x * 64, t0 = blockIdx.y * 64, nt = min(64, ntok - t0);
    const int lr = tid >> 1, lk = 16 * (tid & 1);                   // loader: row, 16 k values
    const u8* wrow = W + (long long)min(row0 + lr, n_out - 1) * row_bytes;
    const bool xv = lr < nt;
    const float* xrow = X + (long long)(t0 + (xv ? lr : 0)) * n_in;
    uint4 w0, w1;
    float4 x0, x1, x2, x3;
    auto load = [&](int k0) {
        const uint4* wp = reinterpret_cast<const uint4*>(wrow + 2LL * (k0 + lk));
        w0 = wp[0]; w1 = wp[1];
        const float4* xp = reinterpret_cast<const float4*>(xrow + k0 + lk);
        x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
    };
    auto pk = [&](float lo, float hi) -> unsigned {
        return BF ? ((unsigned)f2bf(lo) | ((unsigned)f2bf(hi) << 16)) : pack_h2(lo, hi);
    };
    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[j][e] = 0.0f;

    load(0);
    for (int k0 = 0; k0 < n_in; k0 += 32) {
        __syncthreads();
        *reinterpret_cast<uint4*>(&ws[lr][lk]) = w0;
        *reinterpret_cast<uint4*>(&ws[lr][lk + 8]) = w1;
        uint4 h0 = make_uint4(0u, 0u, 0u, 0u), h1 = h0;
        if (xv) {
            h0 = make_uint4(pk(x0.x, x0.y), pk(x0.z, x0.w), pk(x1.x, x1.y), pk(x1.z, x1.w));
            h1 = make_uint4(pk(x2.x, x2.y), pk(x2.z, x2.w), pk(x3.x, x3.y), pk(x3.z, x3.w));
        }
        *reinterpret_cast<uint4*>(&xs[lr][lk]) = h0;
        *reinterpret_cast<uint4*>(&xs[lr][lk + 8]) = h1;
        if (k0 + 32 < n_in) load(k0 + 32);
        __syncthreads();
        const int ra = 16 * warp + g;
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            unsigned a[4];
            a[0] = *reinterpret_cast<const unsigned*>(&ws[ra][kk + 2 * tq]);
            a[1] = *reinterpret_cast<const unsigned*>(&ws[ra + 8][kk + 2 * tq]);
            a[2] = *reinterpret_cast<const unsigned*>(&ws[ra][kk + 8 + 2 * tq]);
            a[3] = *reinterpret_cast<const unsigned*>(&ws[ra + 8][kk + 8 + 2 * tq]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                unsigned b0 = *reinterpret_cast<const unsigned*>(&xs[8 * j + g][kk + 2 * tq]);
                unsigned b1 = *reinterpret_cast<const unsigned*>(&xs[8 * j + g][kk + 8 + 2 * tq]);
                if (BF) mma_bf16_16816(acc[j], a, b0, b1);
                else    mma_f16_16816(acc[j], a, b0, b1);
            }
        }
    }
    const int ra = row0 + 16 * warp + g, rb = ra + 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int tA = 8 * j + 2 * tq;
        if (tA < nt) {
            if (ra < n_out) Y[(long long)(t0 + tA) * n_out + ra] = acc[j][0];
            if (rb < n_out) Y[(long long)(t0 + tA) * n_out + rb] = acc[j][2];
        }
        if (tA + 1 < nt) {
            if (ra < n_out) Y[(long long)(t0 + tA + 1) * n_out + ra] = acc[j][1];
            if (rb < n_out) Y[(long long)(t0 + tA + 1) * n_out + rb] = acc[j][3];
        }
    }
#endif
}

extern "C" __global__ void __launch_bounds__(128)
fi_tc_f16(const u8* W, long long row_bytes, int n_in, int n_out, const float* X, float* Y, int ntok) {
    tch_generic<false>(W, row_bytes, n_in, n_out, X, Y, ntok);
}
extern "C" __global__ void __launch_bounds__(128)
fi_tc_bf16(const u8* W, long long row_bytes, int n_in, int n_out, const float* X, float* Y, int ntok) {
    tch_generic<true>(W, row_bytes, n_in, n_out, X, Y, ntok);
}

// Negative log-likelihood of one target token per column of a logits matrix
// L(vocab, ntok), for forward-only fine-tuning:  out[t] = logsumexp(L[:,t]) -
// L[tgt[t], t]  (tgt < 0: out = 0).  cap > 0 soft-caps the logits first
// (Gemma 2).  Targets come as floats (exact below 2^24).
// Launch: grid ntok, block 256.
extern "C" __global__ void fi_nll(const float* L, int vocab, const float* tgt, float cap, float* out) {
    int t = blockIdx.x;
    int target = (int)tgt[t];
    if (target < 0 || target >= vocab) {           // uniform per block: no barrier skipped unevenly
        if (threadIdx.x == 0) out[t] = 0.0f;
        return;
    }
    const float* l = L + (long long)t * vocab;
    float m = -3.402823e38f;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        float v = l[i];
        if (cap > 0.0f) v = cap * tanhf(v / cap);
        m = fmaxf(m, v);
    }
    m = block_reduce(m, 1);
    float s = 0.0f;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        float v = l[i];
        if (cap > 0.0f) v = cap * tanhf(v / cap);
        s += expf(v - m);
    }
    s = block_reduce(s, 0);
    if (threadIdx.x == 0) {
        float lt = l[target];
        if (cap > 0.0f) lt = cap * tanhf(lt / cap);
        out[t] = m + logf(s) - lt;
    }
}

// ---- Mixture of experts.  The host routes the tokens, sorts the (token, slot)
// pairs by expert and uploads, per expert, the token columns idx (0-based) and
// their router weights w.  fi_moe_gather copies the routed columns of X into a
// contiguous tile Xg (so the expert's slice of the stacked weights runs through
// the ordinary mat-mul kernels); fi_moe_scatter adds w * Yg back into Y.  A
// token picks an expert at most once, so one launch never writes a column twice.
// Launch: grid m (routed columns), block 256.
extern "C" __global__ void fi_moe_gather(const float* X, float* Xg, const int* idx, int n) {
    const float* src = X + (long long)idx[blockIdx.x] * n;
    float* dst = Xg + (long long)blockIdx.x * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

extern "C" __global__ void fi_moe_scatter(float* Y, const float* Yg, const int* idx, const float* w, int n) {
    float* dst = Y + (long long)idx[blockIdx.x] * n;
    const float* src = Yg + (long long)blockIdx.x * n;
    const float a = w[blockIdx.x];
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] += a * src[i];
}
