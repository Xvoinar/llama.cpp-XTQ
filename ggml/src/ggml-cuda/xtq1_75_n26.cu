// XTQ1_75_N26 -- CUDA backend for the n=26 rate (52 B / 256 weights = 1.6250 bpw, type 145).
//
// Derived from xtq1_75.cu. The kernel MATH is identical to the n=28 path; only the rate
// geometry changes:
//     XTQ_HALFW 28 -> 26      XTQ_WORDS 14 -> 13      XTQ_TILE_BYTES 56 -> 52
//     XTQ_TOTAL_BITS 448 -> 416
//
// The decode uses the rate-generic pair funnel (the shipped `xtq_unpack_tile` geometry),
// which was verified bit-exact against codec.unpack_tile for BOTH n=26 and n=28 in the
// standalone probe (0/102400 mismatches, and the CUDA dequant matched Python to
// max_abs = 0.000e+00 on all 5 probe shapes).
//
// The n=28 mmvq's hand-derived 8-entry `bfe15` ladder + `14*lane` stride is NOT rate-generic
// (it is the reversed n=28 fresh-bit pattern [13,11,9,7,6,4,2,0]); at n=26 the ladder would be
// [12,10,8,7,5,3,2,0]. Instead of a second hand-derived ladder we reuse the proven funnel:
// a lane owns 8 consecutive elements = 4 codeword pairs, and the ring position for element 8*L
// is bit_end(8*L)-16 == 13*L + 401 (mod 416), which is exactly `bit_lo = 13*lane + 401`.

#include "xtq1_75_n26.cuh"

#include "ggml-xtq.h"

#include <cuda_fp16.h>

#define XTQ_TILE       256
#define XTQ_HALFW      26
#define XTQ_WBITS      15
#define XTQ_WORDS      13
#define XTQ_TILE_BYTES 52
#define XTQ_TOTAL_BITS ((XTQ_TILE * XTQ_HALFW) >> 4)   // 416

__device__ __forceinline__ __half xtq_n26_lut_half(uint32_t cw) {
    const uint32_t h = ((cw & 0x7FFFu) * 0x862C1D37u) & 0x8FF28C50u;
    return __hadd(__ushort_as_half((uint16_t) (h & 0xFFFFu)),
                  __ushort_as_half((uint16_t) (h >> 16)));
}

__device__ __forceinline__ __half2 xtq_n26_lut_h2(uint32_t f0, uint32_t f1) {
    const uint32_t h0 = ((f0 & 0x7FFFu) * 0x862C1D37u) & 0x8FF28C50u;
    const uint32_t h1 = ((f1 & 0x7FFFu) * 0x862C1D37u) & 0x8FF28C50u;
    const uint32_t lo = __byte_perm(h0, h1, 0x5410u);
    const uint32_t hi = __byte_perm(h0, h1, 0x7632u);
    return __hadd2(*reinterpret_cast<const __half2 *>(&lo),
                   *reinterpret_cast<const __half2 *>(&hi));
}

__device__ __forceinline__ int xtq_n26_bit_end(int t) { return ((t + 1) * XTQ_HALFW) >> 4; }

// the rate-generic pair funnel: codeword pair of elements (2t, 2t+1)
__device__ __forceinline__ void xtq_n26_pair(const uint32_t * tw, int t,
                                             uint32_t & cw0, uint32_t & cw1) {
    const int e0   = xtq_n26_bit_end(2 * t);
    const int e1   = xtq_n26_bit_end(2 * t + 1);
    const int bit0 = e0 + XTQ_TOTAL_BITS - 16;
    const int bit2 = e1 + XTQ_TOTAL_BITS;
    const int i0   = bit0 / 32;
    const int i1   = (bit2 - 1) / 32;
    const int sh   = (i1 + 1) * 32 - bit2;
    const uint64_t merged = ((uint64_t) tw[i0 % XTQ_WORDS] << 32) | (uint64_t) tw[i1 % XTQ_WORDS];
    const uint32_t funnel = (uint32_t) (merged >> sh);
    const int fresh = e1 - e0;
    cw0 = ((funnel >> fresh) & 0x7FFFu);
    cw1 = (funnel & 0x7FFFu);
}

// 128-point Walsh-Hadamard, 3 barriers, unnormalised (H[i][j] = (-1)^popcount(i&j))
__device__ __forceinline__ void xtq_n26_h128(float * s, float * tmp, const int tid) {
    if (tid < 128) {
        float v = s[tid];
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v, d);
            v = (tid & d) ? (o - v) : (v + o);
        }
        tmp[tid] = v;
    }
    __syncthreads();

    float r = 0.0f;
    if (tid < 128) {
        const int   lane = tid & 31;
        const float a0   = tmp[lane];
        const float a1   = tmp[32 + lane];
        const float a2   = tmp[64 + lane];
        const float a3   = tmp[96 + lane];
        const float p0   = a0 + a1;
        const float m0   = a0 - a1;
        const float p1   = a2 + a3;
        const float m1   = a2 - a3;
        const int   blk  = tid >> 5;
        r = (blk == 0) ? (p0 + p1) : (blk == 1) ? (m0 + m1) : (blk == 2) ? (p0 - p1) : (m0 - m1);
    }
    __syncthreads();

    if (tid < 128) {
        s[tid] = r;
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------
// pre / post rotations (identical contract to n=28: xr = H(cscale*x), y = suh*H(y))
// ---------------------------------------------------------------------------
__global__ void xtq1_75_n26_pre_h128_f16_kernel(const float * __restrict__ x,
                                                const __half * __restrict__ svh,
                                                __half * __restrict__ xr16,
                                                const int64_t d_in, const int64_t n_col) {
    const int64_t c   = blockIdx.y;
    const int64_t blk = blockIdx.x;
    const int     tid = threadIdx.x;
    const int64_t j   = blk * 128 + tid;
    if (j >= d_in) {
        return;
    }
    __shared__ float smem[128];
    __shared__ float htmp[128];
    smem[tid] = __half2float(svh[j]) * x[c * d_in + j];
    xtq_n26_h128(smem, htmp, tid);
    xr16[c * d_in + j] = __float2half(smem[tid] * (1.0f / 16.0f));
}

__global__ void xtq1_75_n26_post_h128_f32_kernel(float * __restrict__ dst,
                                                 const __half * __restrict__ suh,
                                                 const int64_t d_out, const int64_t n_col) {
    const int64_t c   = blockIdx.y;
    const int64_t blk = blockIdx.x;
    const int     tid = threadIdx.x;
    const int64_t o   = blk * 128 + tid;
    if (o >= d_out) {
        return;
    }
    __shared__ float smem[128];
    __shared__ float htmp[128];
    smem[tid] = dst[c * d_out + o];
    xtq_n26_h128(smem, htmp, tid);
    dst[c * d_out + o] = __half2float(suh[o]) * smem[tid];
}

// ---------------------------------------------------------------------------
// dequantise one 16x16 tile chunk to an explicit FP16 buffer (prefill path)
// ---------------------------------------------------------------------------
__global__ void xtq1_75_n26_dequant_chunk_f16_kernel(const __half * __restrict__ w,
                                                     __half * __restrict__ out,
                                                     const int64_t d_in, const int64_t row0) {
    const int64_t tr_rel = blockIdx.x;
    const int64_t tc     = blockIdx.y;
    const int     tid    = threadIdx.x;          // 128 threads == 128 codeword pairs
    const int64_t tr     = row0 / 16 + tr_rel;
    const int64_t n_cb   = d_in / 16;

    __shared__ uint32_t w32[XTQ_WORDS];
    if (tid < XTQ_WORDS) {
        w32[tid] = ((const uint32_t *) (w + (tr * n_cb + tc) * (XTQ_TILE_BYTES / 2)))[tid];
    }
    __syncthreads();

    uint32_t cw0, cw1;
    xtq_n26_pair(w32, tid, cw0, cw1);
    const int t0 = 2 * tid;
    const int t1 = t0 + 1;
    // the deployed dequant multiplies by 4096 while the GEMM alpha is 1/256 and pre does 1/16
    const float v0 = __half2float(xtq_n26_lut_half(cw0)) * 4096.0f;
    const float v1 = __half2float(xtq_n26_lut_half(cw1)) * 4096.0f;
    out[(tr_rel * 16 + (t0 >> 4)) * d_in + tc * 16 + (t0 & 15)] = __float2half(v0);
    out[(tr_rel * 16 + (t1 >> 4)) * d_in + tc * 16 + (t1 & 15)] = __float2half(v1);
}

// ---------------------------------------------------------------------------
// dequantise a whole row block straight into a float buffer (mmvq input path)
// ---------------------------------------------------------------------------
__global__ void xtq1_75_n26_dequant_rows_f32_kernel(const __half * __restrict__ w,
                                                    float * __restrict__ out,
                                                    const int64_t d_in, const int64_t row0,
                                                    const int64_t rows) {
    const int64_t tr_rel = blockIdx.x;
    const int64_t tc     = blockIdx.y;
    const int     tid    = threadIdx.x;
    const int64_t tr     = row0 / 16 + tr_rel;
    const int64_t n_cb   = d_in / 16;

    __shared__ uint32_t w32[XTQ_WORDS];
    if (tid < XTQ_WORDS) {
        w32[tid] = ((const uint32_t *) (w + (tr * n_cb + tc) * (XTQ_TILE_BYTES / 2)))[tid];
    }
    __syncthreads();

    uint32_t cw0, cw1;
    xtq_n26_pair(w32, tid, cw0, cw1);
    const int t0 = 2 * tid;
    const int t1 = t0 + 1;
    out[(tr_rel * 16 + (t0 >> 4)) * d_in + tc * 16 + (t0 & 15)] = __half2float(xtq_n26_lut_half(cw0));
    out[(tr_rel * 16 + (t1 >> 4)) * d_in + tc * 16 + (t1 & 15)] = __half2float(xtq_n26_lut_half(cw1));
}

// ---------------------------------------------------------------------------
// mmvq (n_col <= 8): one warp per 16-row tile, lane (r,h) owns 8 consecutive elements
// ---------------------------------------------------------------------------
template <int BATCH, int K_SPLIT>
__launch_bounds__(256 * K_SPLIT)
__global__ void xtq1_75_n26_mmvq_kernel(const __half * __restrict__ w,
                                        const __half * __restrict__ xr16,
                                        const __half * __restrict__ suh,
                                        float * __restrict__ dst,
                                        const int64_t d_in, const int64_t d_out) {
    const int     tid    = threadIdx.x;
    const int     w_id   = tid >> 5;
    const int     lane   = tid & 31;
    const int64_t band   = blockIdx.x;
    const int     band_w = w_id & 7;
    const int     ks     = w_id >> 3;
    const int64_t tr     = band * 8 + band_w;
    const int64_t n_cb   = d_in / 16;
    const int64_t n_blk  = n_cb / 8;

    __shared__ uint4 tile_u4[8 * K_SPLIT][7];       // 26 halfwords = 52 B = 3.25 x uint4 -> 7 x uint2
    __shared__ float partial[K_SPLIT][128];
    __shared__ float y128[128];
    __shared__ float htmp[128];

    const int r = lane >> 1;
    const int h = lane & 1;
    const int e_first = r * 16 + h * 8;             // 8 consecutive elements of the tile
    const int pair0   = e_first >> 1;               // == 4*lane

    float acc[BATCH];
    #pragma unroll
    for (int b = 0; b < BATCH; ++b) {
        acc[b] = 0.0f;
    }

    const uint2 * row_u2 = (const uint2 *) ((const char *) w + (size_t) (tr * n_cb) * XTQ_TILE_BYTES);
    uint2 * tb = (uint2 *) tile_u4[w_id];

    uint2 cur[7];
    if (lane < 7 && ks < n_blk) {
        #pragma unroll
        for (int q = 0; q < 7; ++q) {
            cur[q] = row_u2[(int64_t) ks * 7 + q];
        }
    }

    for (int64_t blk = ks; blk < n_blk; blk += K_SPLIT) {
        if (lane < 7) {
            #pragma unroll
            for (int q = 0; q < 7; ++q) {
                tb[q] = cur[q];
            }
        }
        __syncwarp();

        const int64_t nxt = blk + K_SPLIT;
        if (lane < 7 && nxt < n_blk) {
            #pragma unroll
            for (int q = 0; q < 7; ++q) {
                cur[q] = row_u2[nxt * 7 + q];
            }
        }

        const uint32_t * tw = (const uint32_t *) tb;

        // 8 consecutive elements == 4 codeword PAIRS; each pair via the proven funnel.
        // (lane L owns elements 8L..8L+7, i.e. pairs 4L..4L+3, columns h*8 + [0,8))
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int64_t blk_tile = blk * 8 + t;
            const __half2 * xrow = (const __half2 *) (xr16 + blk_tile * 16 + h * 8);
            __half2 hw[4];
            #pragma unroll
            for (int pr = 0; pr < 4; ++pr) {
                uint32_t cw0, cw1;
                xtq_n26_pair(tw + t * XTQ_WORDS, pair0 + pr, cw0, cw1);
                hw[pr] = xtq_n26_lut_h2(cw0, cw1);
            }
            #pragma unroll
            for (int b = 0; b < BATCH; ++b) {
                const __half2 * xb = xrow + (int64_t) b * (d_in >> 1);
                __half2 hacc = __float2half2_rn(0.0f);
                #pragma unroll
                for (int pr = 0; pr < 4; ++pr) {
                    hacc = __hfma2(hw[pr], xb[pr], hacc);
                }
                const float2 hf = __half22float2(hacc);
                acc[b] += hf.x + hf.y;
            }
        }
        __syncwarp();
    }

    #pragma unroll
    for (int b = 0; b < BATCH; ++b) {
        const float pair_sum = acc[b] + __shfl_xor_sync(0xFFFFFFFFu, acc[b], 1);
        if (h == 0) {
            partial[ks][band_w * 16 + r] = pair_sum;
        }
        __syncthreads();
        if (tid < 128) {
            float s = 0.0f;
            #pragma unroll
            for (int k = 0; k < K_SPLIT; ++k) {
                s += partial[k][tid];
            }
            y128[tid] = s;
        }
        __syncthreads();
        xtq_n26_h128(y128, htmp, tid);
        if (tid < 128) {
            const int64_t o = band * 128 + tid;
            dst[(int64_t) b * d_out + o] = __half2float(suh[o]) * y128[tid];
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// host entry point
// ---------------------------------------------------------------------------
void ggml_cuda_mul_mat_xtq1_75_n26(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                   const ggml_tensor * src1, ggml_tensor * dst) {
    const int64_t d_in  = src0->ne[0];
    const int64_t d_out = src0->ne[1];
    const int64_t n_col = src1->ne[1] * src1->ne[2] * src1->ne[3];

    struct ggml_xtq_scales sc;
    GGML_ASSERT(ggml_xtq_lookup(src0->data, &sc));
    GGML_ASSERT(sc.d_in == d_in && sc.d_out == d_out);
    GGML_ASSERT(d_in % 128 == 0 && d_out % 128 == 0);

    cudaStream_t stream = ctx.stream();

    const __half * svh = (const __half *) sc.svh;
    const __half * suh = (const __half *) sc.suh;
    const float  * x   = (const float *) src1->data;
    float        * y   = (float *) dst->data;
    const __half * w   = (const __half *) src0->data;

    const dim3 pre_grid((unsigned) (d_in / 128), (unsigned) n_col, 1);

    if (n_col <= 8) {
        const int64_t d_in_cap = d_in > 17408 ? d_in : 17408;
        ggml_cuda_pool_alloc<__half> xr16_buf(ctx.pool(), (size_t) 8 * (size_t) d_in_cap);
        __half * xr16 = xr16_buf.get();
        xtq1_75_n26_pre_h128_f16_kernel<<<pre_grid, 128, 0, stream>>>(x, svh, xr16, d_in, n_col);

        const dim3 grid((unsigned) (d_out / 128), 1, 1);
        const int k_split = 2;
        const int threads = 256 * k_split;

        #define XTQ_N26_LAUNCH(KS)                                                                       \
            switch (n_col) {                                                                              \
                case 1: xtq1_75_n26_mmvq_kernel<1, KS><<<grid, threads, 0, stream>>>(w, xr16, suh, y, d_in, d_out); break; \
                case 2: xtq1_75_n26_mmvq_kernel<2, KS><<<grid, threads, 0, stream>>>(w, xr16, suh, y, d_in, d_out); break; \
                case 3: xtq1_75_n26_mmvq_kernel<3, KS><<<grid, threads, 0, stream>>>(w, xr16, suh, y, d_in, d_out); break; \
                case 4: xtq1_75_n26_mmvq_kernel<4, KS><<<grid, threads, 0, stream>>>(w, xr16, suh, y, d_in, d_out); break; \
                case 5: xtq1_75_n26_mmvq_kernel<5, KS><<<grid, threads, 0, stream>>>(w, xr16, suh, y, d_in, d_out); break; \
                case 6: xtq1_75_n26_mmvq_kernel<6, KS><<<grid, threads, 0, stream>>>(w, xr16, suh, y, d_in, d_out); break; \
                case 7: xtq1_75_n26_mmvq_kernel<7, KS><<<grid, threads, 0, stream>>>(w, xr16, suh, y, d_in, d_out); break; \
                default: xtq1_75_n26_mmvq_kernel<8, KS><<<grid, threads, 0, stream>>>(w, xr16, suh, y, d_in, d_out); break; \
            }

        if (k_split == 1) {
            XTQ_N26_LAUNCH(1)
        } else if (k_split == 2) {
            XTQ_N26_LAUNCH(2)
        } else {
            XTQ_N26_LAUNCH(4)
        }
        #undef XTQ_N26_LAUNCH
        return;
    }

    CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(), stream));

    const int64_t d_in_cap  = d_in > 17408 ? d_in : 17408;
    const int64_t n_col_cap = (n_col + 511) & ~511LL;

    ggml_cuda_pool_alloc<__half> xr16_buf(ctx.pool(), (size_t) n_col_cap * (size_t) d_in_cap);
    __half * xr16 = xr16_buf.get();
    xtq1_75_n26_pre_h128_f16_kernel<<<pre_grid, 128, 0, stream>>>(x, svh, xr16, d_in, n_col);

    const int64_t chunk_rows = 1024;
    ggml_cuda_pool_alloc<__half> wchunk_buf(ctx.pool(), (size_t) chunk_rows * (size_t) d_in_cap);
    __half * wchunk = wchunk_buf.get();

    const float alpha = 1.0f / 256.0f;
    const float beta  = 0.0f;

    for (int64_t row0 = 0; row0 < d_out; row0 += chunk_rows) {
        const int64_t rows = (row0 + chunk_rows <= d_out) ? chunk_rows : (d_out - row0);
        const dim3 dq_grid((unsigned) (rows / 16), (unsigned) (d_in / 16), 1);
        xtq1_75_n26_dequant_chunk_f16_kernel<<<dq_grid, 128, 0, stream>>>(w, wchunk, d_in, row0);

        CUBLAS_CHECK(cublasGemmEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                (int) rows, (int) n_col, (int) d_in,
                &alpha,
                wchunk, CUDA_R_16F, (int) d_in,
                xr16,   CUDA_R_16F, (int) d_in,
                &beta,
                y + row0, CUDA_R_32F, (int) d_out,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    const dim3 post_grid((unsigned) (d_out / 128), (unsigned) n_col, 1);
    xtq1_75_n26_post_h128_f32_kernel<<<post_grid, 128, 0, stream>>>(y, suh, d_out, n_col);
}

// f32 dequant of the whole matrix (used by the CPU-side / reference paths and by tools)
void ggml_cuda_xtq1_75_n26_dequant_f32(const void * w, float * out, int64_t d_out, int64_t d_in,
                                       cudaStream_t stream) {
    const dim3 g((unsigned) (d_out / 16), (unsigned) (d_in / 16), 1);
    xtq1_75_n26_dequant_rows_f32_kernel<<<g, 128, 0, stream>>>((const __half *) w, out, d_in, 0, d_out);
}
