// FortInfer CUDA kernels.
//
// This file is compiled to PTX (no host code, no CUDA runtime) and the PTX is
// embedded into src/fortinfer_cuda_ptx.f90 by tools/embed_ptx.f90.  The Fortran
// side loads it through the CUDA *driver* API (nvcuda.dll / libcuda.so) at run
// time, so the FortInfer binary has no link-time CUDA dependency.
//
// Memory layouts are identical to the CPU path:
//   weights      : GGML rows, row j = output j, row_bytes bytes each
//   KV cache     : (head_dim, n_kv_heads, max_seq) floats per layer
//   attention    : att(max_seq, n_heads) scratch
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

__device__ __forceinline__ unsigned ld32_u16(const u8* p) {    // 2-byte aligned 32-bit load
    const unsigned short* s = reinterpret_cast<const unsigned short*>(p);
    return (unsigned)s[0] | ((unsigned)s[1] << 16);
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
// tile = 64 output rows x 32 tokens; per 256-input super-block the block
// decodes W into shared memory as int8 + per-16 scale (+ per-32 min for
// Q4_K/Q5_K) and stages Xq/Xd; warp w owns rows 16w..16w+15 and all 32
// tokens (four n8 tiles).  Every 16-input slice is one mma per tile; the int32
// result is rescaled by scale(row, slice) * dx(token, slice/2) into float
// accumulators, and the min terms are subtracted once per 32 inputs.
//   Launch: grid (ceil(n_out/64), ceil(ntok/32)), block 128.  n_in % 256 == 0.
// In the compute_61 PTX the body is empty; the host only launches it on sm_80+.
#define TC_ROWS 64
#define TC_TOK  32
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

template <int KIND>   // 4 = Q4_K, 5 = Q5_K, 6 = Q6_K, 8 = Q8_0
__device__ __forceinline__ void tc_generic(const u8* W, long long row_bytes, int n_in, int n_out,
                                           const i8* Xq, const float2* Xd, float* Y, int ntok) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) int    ws[TC_ROWS][TC_LD];
    __shared__ float                wd[TC_ROWS][16];    // scale per 16 inputs
    __shared__ float                wm[TC_ROWS][8];     // min per 32 inputs (K-quants with mins)
    __shared__ __align__(16) int    xs[TC_TOK][TC_LD];
    __shared__ float2               xd[TC_TOK][8];      // (dx, sum x) per 32 inputs
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, tq = lane & 3;
    const int row0 = blockIdx.x * TC_ROWS, t0 = blockIdx.y * TC_TOK;
    const int nt = min(TC_TOK, ntok - t0), nsb = n_in / 256, nint = n_in / 4, nblk = n_in / 32;
    const int dr = tid >> 1, dh = tid & 1;            // decoder: row, half of the super-block
    const u8* wrow = W + (long long)min(row0 + dr, n_out - 1) * row_bytes;
    float acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[j][e] = 0.0f;

    for (int b = 0; b < nsb; ++b) {
        __syncthreads();
        // ---- stage X: 32 tokens x 64 ints, and (dx, sum) of 8 blocks
        for (int idx = tid; idx < TC_TOK * 64; idx += blockDim.x) {
            int t = idx >> 6, i = idx & 63;
            xs[t][i] = t < nt ? reinterpret_cast<const int*>(Xq)[(long long)(t0 + t) * nint + b * 64 + i] : 0;
        }
        for (int idx = tid; idx < TC_TOK * 8; idx += blockDim.x) {
            int t = idx >> 3, j = idx & 7;
            xd[t][j] = t < nt ? Xd[(long long)(t0 + t) * nblk + b * 8 + j] : make_float2(0.0f, 0.0f);
        }
        // ---- decode W: thread (dr, dh) writes 128 inputs of row dr
        if (KIND == 8) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                int blk = 4 * dh + q;
                const u8* bp = wrow + (long long)(b * 8 + blk) * 34;
                float d = h2f(rd16(bp));
                wd[dr][2 * blk] = d; wd[dr][2 * blk + 1] = d; wm[dr][blk] = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) ws[dr][blk * 8 + k] = (int)ld32_u16(bp + 2 + 4 * k);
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

        // ---- 16 k-slices of 16 inputs
        const int ra = 16 * warp + g, rb = ra + 8;
#pragma unroll 4
        for (int kb = 0; kb < 16; ++kb) {
            int a0 = ws[ra][kb * 4 + tq], a1 = ws[rb][kb * 4 + tq];
            float sa = wd[ra][kb], sb = wd[rb][kb];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int tA = 8 * j + 2 * tq;
                int c0, c1, c2, c3;
                mma_s8_16816(c0, c1, c2, c3, a0, a1, xs[8 * j + g][kb * 4 + tq]);
                float dxa = xd[tA][kb >> 1].x, dxb = xd[tA + 1][kb >> 1].x;
                acc[j][0] += sa * dxa * (float)c0;
                acc[j][1] += sa * dxb * (float)c1;
                acc[j][2] += sb * dxa * (float)c2;
                acc[j][3] += sb * dxb * (float)c3;
            }
            if (KIND == 4 || KIND == 5) {
                if (kb & 1) {
                    float ma = wm[ra][kb >> 1], mb = wm[rb][kb >> 1];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int tA = 8 * j + 2 * tq;
                        float sxa = xd[tA][kb >> 1].y, sxb = xd[tA + 1][kb >> 1].y;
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
    for (int j = 0; j < 4; ++j) {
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

#define TC_KERNEL(NAME, KIND)                                                              \
extern "C" __global__ void __launch_bounds__(128)                                         \
NAME(const u8* W, long long row_bytes, int n_in, int n_out,                               \
     const i8* Xq, const float2* Xd, float* Y, int ntok) {                                 \
    tc_generic<KIND>(W, row_bytes, n_in, n_out, Xq, Xd, Y, ntok);                          \
}
TC_KERNEL(fi_tc_q4k, 4)
TC_KERNEL(fi_tc_q5k, 5)
TC_KERNEL(fi_tc_q6k, 6)
TC_KERNEL(fi_tc_q8_0, 8)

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

// Rotary embedding of v(hd, nheads, ntok); token k sits at position pos0 + k.
// neox != 0: pairs (i, i + n_rot/2); else (2i, 2i+1).  One thread per (pair, head, token).
extern "C" __global__ void fi_rope(float* v, int hd, int nheads, int n_rot, int pos0, float theta, int neox,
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
    float* p = v + (long long)h * hd;
    float a = p[i0], b = p[i1];
    p[i0] = a * c - b * s;
    p[i1] = a * s + b * c;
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
extern "C" __global__ void fi_attn_part(const float* q, const float* kc, const float* vc, float* part,
                                        int hd, int nh, int nkv, int n_pos0, int nchunk_max, int gb) {
    __shared__ float qs[ATT_GMAX][256];
    __shared__ float sc[ATT_GMAX][ATT_CHUNK];
    __shared__ float red[256];
    __shared__ float mxs[ATT_GMAX], sums[ATT_GMAX];
    int c = blockIdx.x, h0 = blockIdx.y * gb, k = blockIdx.z;
    int n_pos = n_pos0 + k;
    int t0 = c * ATT_CHUNK;
    if (t0 >= n_pos) return;                        // beyond this token's causal window
    int nt = min(ATT_CHUNK, n_pos - t0);
    int g = h0 / (nh / nkv);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarp = blockDim.x >> 5;
    float scale = rsqrtf((float)hd);
    for (int j = 0; j < gb; ++j)
        for (int d = threadIdx.x; d < hd; d += blockDim.x) qs[j][d] = q[((long long)k * nh + h0 + j) * hd + d];
    __syncthreads();

    for (int i = warp; i < nt; i += nwarp) {
        const float* kp = kc + ((long long)(t0 + i) * nkv + g) * hd;
        float s[ATT_GMAX];                          // fixed-bound unrolled loops keep s[] in registers
#pragma unroll
        for (int j = 0; j < ATT_GMAX; ++j) s[j] = 0.0f;
        for (int d = lane; d < hd; d += 32) {
            float kv = kp[d];
#pragma unroll
            for (int j = 0; j < ATT_GMAX; ++j) if (j < gb) s[j] += qs[j][d] * kv;
        }
#pragma unroll
        for (int j = 0; j < ATT_GMAX; ++j) if (j < gb) {
            float r = warp_sum(s[j]);
            if (lane == 0) sc[j][i] = r * scale;
        }
    }
    __syncthreads();
    for (int j = 0; j < gb; ++j) {                  // per-head softmax numerators
        float mx = -3.402823e38f;
        for (int i = threadIdx.x; i < nt; i += blockDim.x) mx = fmaxf(mx, sc[j][i]);
        mx = block_reduce(mx, 1);
        float sum = 0.0f;
        for (int i = threadIdx.x; i < nt; i += blockDim.x) {
            float e = expf(sc[j][i] - mx);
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
            float v = vc[((long long)(t0 + i) * nkv + g) * hd + d];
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

// Merge the chunks of fi_attn_part.  Launch: grid (nh, ntok), block hd.
extern "C" __global__ void fi_attn_combine(const float* part, float* out, int hd, int nh, int n_pos0,
                                           int nchunk_max) {
    int h = blockIdx.x, k = blockIdx.y, d = threadIdx.x;
    if (d >= hd) return;
    int nc = (n_pos0 + k + ATT_CHUNK - 1) / ATT_CHUNK;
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
