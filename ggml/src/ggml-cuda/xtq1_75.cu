#include "xtq1_75.cuh"

#include "ggml-xtq.h"

#include <cuda_fp16.h>

#define XTQ_TILE       256
#define XTQ_HALFW      28
#define XTQ_WBITS      15
#define XTQ_WORDS      14
#define XTQ_TILE_BYTES 56
#define XTQ_MULT       0x862C1D37u
#define XTQ_MASK       0x8FF28C50u
#define XTQ_TOTAL_BITS ((XTQ_TILE * XTQ_HALFW) >> 4)

#define XTQ_TILES_BLK  8
#define XTQ_U4_BLK     28

#ifndef XTQ_FOLD_TILES
#define XTQ_FOLD_TILES 1
#endif

#define XTQ_BIT_LO_OFF 434

__device__ __forceinline__ __half xtq1_75_lut_half(uint32_t cw) {
    const uint32_t h = ((cw & 0x7FFFu) * XTQ_MULT) & XTQ_MASK;
    return __hadd(__ushort_as_half((uint16_t) (h & 0xFFFFu)),
                  __ushort_as_half((uint16_t) (h >> 16)));
}

template <int POS>
__device__ __forceinline__ uint32_t xtq_bfe15(uint32_t x) {
    uint32_t out;
    asm("bfe.u32 %0, %1, %2, 15;" : "=r"(out) : "r"(x), "n"(POS));
    return out;
}

__device__ __forceinline__ __half2 xtq1_75_lut_h2(uint32_t f0, uint32_t f1) {
    const uint32_t h0 = ((f0 & 0x7FFFu) * XTQ_MULT) & XTQ_MASK;
    const uint32_t h1 = ((f1 & 0x7FFFu) * XTQ_MULT) & XTQ_MASK;
    const uint32_t lo = __byte_perm(h0, h1, 0x5410u);
    const uint32_t hi = __byte_perm(h0, h1, 0x7632u);
    return __hadd2(*reinterpret_cast<const __half2 *>(&lo),
                   *reinterpret_cast<const __half2 *>(&hi));
}

__device__ __forceinline__ float2 xtq1_75_lut_pair(uint32_t f0, uint32_t f1) {
    return __half22float2(xtq1_75_lut_h2(f0, f1));
}

__device__ __forceinline__ void xtq1_75_h128(float * s, float * tmp, const int tid) {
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

__global__ void xtq1_75_pre_h128_f16_kernel(const float * __restrict__ x,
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
    xtq1_75_h128(smem, htmp, tid);
    xr16[c * d_in + j] = __float2half(smem[tid] * (1.0f / 16.0f));
}

__global__ void xtq1_75_pre_h128_f32_kernel(const float * __restrict__ x,
                                            const __half * __restrict__ svh,
                                            float * __restrict__ xr,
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
    xtq1_75_h128(smem, htmp, tid);
    xr[c * d_in + j] = smem[tid];
}

__global__ void xtq1_75_pre_h128_h2_kernel(const float * __restrict__ x,
                                           const __half * __restrict__ svh,
                                           uint32_t * __restrict__ xr_dup,
                                           float * __restrict__ xr_scale,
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
    __shared__ float wmax[4];

    smem[tid] = __half2float(svh[j]) * x[c * d_in + j];
    xtq1_75_h128(smem, htmp, tid);

    float a = fabsf(smem[tid]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, off));
    }
    if ((tid & 31) == 0) {
        wmax[tid >> 5] = a;
    }
    __syncthreads();

    const float amax = fmaxf(fmaxf(wmax[0], wmax[1]), fmaxf(wmax[2], wmax[3]));
    const float s    = fmaxf(amax * (1.0f / 4096.0f), 1e-12f);
    if (tid == 0) {
        xr_scale[c * (d_in >> 7) + blk] = s;
    }
    if (tid < 64) {
        const __half2 p = __floats2half2_rn(smem[2 * tid] / s, smem[2 * tid + 1] / s);
        xr_dup[c * (d_in >> 1) + blk * 64 + tid] = *reinterpret_cast<const uint32_t *>(&p);
    }
}

template <int BATCH, int K_SPLIT>
__launch_bounds__(256 * K_SPLIT)
__global__ void xtq1_75_mmvq_kernel(const __half * __restrict__ w,
                                    const uint32_t * __restrict__ xr_dup,
                                    const float * __restrict__ xr_scale,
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
    const int64_t n_blk  = n_cb / XTQ_TILES_BLK;

    __shared__ uint4 tile_u4[8 * K_SPLIT][XTQ_U4_BLK];
    __shared__ float partial[K_SPLIT][128];
    __shared__ float y128[128];
    __shared__ float htmp[128];

    float acc[BATCH];
    #pragma unroll
    for (int b = 0; b < BATCH; ++b) {
        acc[b] = 0.0f;
    }

    const int r = lane >> 1;
    const int h = lane & 1;

    const int bit_lo = 14 * lane + XTQ_BIT_LO_OFF;
    const int bit_hi = bit_lo + 28;
    const int idx0   = bit_lo >> 5;
    const int idx1   = (bit_hi - 1) >> 5;
    const int wi0    = idx0 % XTQ_WORDS;
    const int wi1    = idx1 % XTQ_WORDS;
    const int wsh    = ((idx1 + 1) << 5) - bit_hi;

    const uint4 * row_u4 = (const uint4 *) ((const char *) w + (size_t) (tr * n_cb) * XTQ_TILE_BYTES);
    uint4 * tb = tile_u4[w_id];

    uint4 cur;
    if (lane < XTQ_U4_BLK && ks < n_blk) {
        cur = __ldg(row_u4 + (int64_t) ks * XTQ_U4_BLK + lane);
    }

    const int64_t n_blk_in = d_in >> 7;

    for (int64_t blk = ks; blk < n_blk; blk += K_SPLIT) {
        if (lane < XTQ_U4_BLK) {
            tb[lane] = cur;
        }
        __syncwarp();

        const int64_t nxt = blk + K_SPLIT;
        if (lane < XTQ_U4_BLK && nxt < n_blk) {
            cur = __ldg(row_u4 + nxt * XTQ_U4_BLK + lane);
        }

        const uint32_t * tw0 = (const uint32_t *) &tb[0];
        float bs[BATCH];
        #pragma unroll
        for (int b = 0; b < BATCH; ++b) {
            bs[b] = xr_scale[(int64_t) b * n_blk_in + blk];
        }

        __half2 hacc[BATCH];
        #pragma unroll
        for (int b = 0; b < BATCH; ++b) {
            hacc[b] = __float2half2_rn(0.0f);
        }

        #pragma unroll
        for (int t = 0; t < XTQ_TILES_BLK; ++t) {
            const uint32_t * tw  = tw0 + t * XTQ_WORDS;
            const uint32_t  b28  = __funnelshift_r(tw[wi1], tw[wi0], wsh);
            const int64_t   base_col = (blk * XTQ_TILES_BLK + t) * 16 + 8 * h;

            #pragma unroll
            for (int b = 0; b < BATCH; ++b) {
                const uint4 xq = __ldg((const uint4 *) (xr_dup + (int64_t) b * (d_in >> 1) + (base_col >> 1)));
                const __half2 w01 = xtq1_75_lut_h2(xtq_bfe15<13>(b28), xtq_bfe15<11>(b28));
                const __half2 w23 = xtq1_75_lut_h2(xtq_bfe15< 9>(b28), xtq_bfe15< 7>(b28));
                const __half2 w45 = xtq1_75_lut_h2(xtq_bfe15< 6>(b28), xtq_bfe15< 4>(b28));
                const __half2 w67 = xtq1_75_lut_h2(xtq_bfe15< 2>(b28), xtq_bfe15< 0>(b28));
                hacc[b] = __hfma2(w01, *reinterpret_cast<const __half2 *>(&xq.x), hacc[b]);
                hacc[b] = __hfma2(w23, *reinterpret_cast<const __half2 *>(&xq.y), hacc[b]);
                hacc[b] = __hfma2(w45, *reinterpret_cast<const __half2 *>(&xq.z), hacc[b]);
                hacc[b] = __hfma2(w67, *reinterpret_cast<const __half2 *>(&xq.w), hacc[b]);
            }

            #pragma unroll
            for (int b = 0; b < BATCH; ++b) {
                const float2 hf = __half22float2(hacc[b]);
                acc[b] = fmaf(bs[b], hf.x + hf.y, acc[b]);
                hacc[b] = __float2half2_rn(0.0f);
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
        xtq1_75_h128(y128, htmp, tid);
        if (tid < 128) {
            const int64_t o = band * 128 + tid;
            dst[(int64_t) b * d_out + o] = __half2float(suh[o]) * y128[tid];
        }
        __syncthreads();
    }
}

__global__ void xtq1_75_scale_f16_kernel(const float * __restrict__ src,
                                         __half * __restrict__ dst, const int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2half(src[i] * (1.0f / 16.0f));
    }
}

__global__ void xtq1_75_dequant_chunk_f16_kernel(const __half * __restrict__ w,
                                                 __half * __restrict__ out,
                                                 const int64_t d_in, const int64_t row0) {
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

    const int t0 = 2 * tid;
    const int t1 = t0 + 1;
    const int e0 = ((t0 + 1) * XTQ_HALFW) >> 4;
    const int e1 = ((t1 + 1) * XTQ_HALFW) >> 4;
    const int bit0     = e0 + XTQ_TOTAL_BITS - 16;
    const int bit2     = e1 + XTQ_TOTAL_BITS;
    const int idx0_raw = bit0 / 32;
    const int idx1_raw = (bit2 - 1) / 32;
    const int index0   = idx0_raw % XTQ_WORDS;
    const int index1   = idx1_raw % XTQ_WORDS;
    const int shift    = (idx1_raw + 1) * 32 - bit2;

    const uint64_t merged = ((uint64_t) w32[index0] << 32) | (uint64_t) w32[index1];
    const uint32_t funnel = (uint32_t) ((merged >> shift) & 0xFFFFFFFFu);
    const int fresh = e1 - e0;

    const float v0 = __half2float(xtq1_75_lut_half((funnel >> fresh) & 0x7FFFu)) * 4096.0f;
    const float v1 = __half2float(xtq1_75_lut_half(funnel & 0x7FFFu)) * 4096.0f;

    out[(tr_rel * 16 + (t0 >> 4)) * d_in + tc * 16 + (t0 & 15)] = __float2half(v0);
    out[(tr_rel * 16 + (t1 >> 4)) * d_in + tc * 16 + (t1 & 15)] = __float2half(v1);
}

__global__ void xtq1_75_post_h128_f32_kernel(float * __restrict__ dst,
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
    xtq1_75_h128(smem, htmp, tid);
    dst[c * d_out + o] = __half2float(suh[o]) * smem[tid];
}

void ggml_cuda_mul_mat_xtq1_75(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int64_t d_in  = src0->ne[0];
    const int64_t d_out = src0->ne[1];
    const int64_t n_col = src1->ne[1] * src1->ne[2] * src1->ne[3];

    struct ggml_xtq_scales sc;
    GGML_ASSERT(ggml_xtq_lookup(src0->data, &sc));
    GGML_ASSERT(sc.d_in == d_in && sc.d_out == d_out);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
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

        ggml_cuda_pool_alloc<uint32_t> xr_dup_buf(ctx.pool(), (size_t) 8 * (size_t) (d_in_cap >> 1));
        ggml_cuda_pool_alloc<float>    xr_s_buf(ctx.pool(), (size_t) 8 * (size_t) (d_in_cap >> 7) + 1);

        uint32_t * xr_dup = xr_dup_buf.get();
        float    * xr_s   = xr_s_buf.get();

        xtq1_75_pre_h128_h2_kernel<<<pre_grid, 128, 0, stream>>>(x, svh, xr_dup, xr_s, d_in, n_col);

        const dim3 grid((unsigned) (d_out / 128), 1, 1);
        const int k_split = 2;
        const int threads = 256 * k_split;

        #define XTQ_LAUNCH(KS)                                                                                                          \
            switch (n_col) {                                                                                                            \
                case 1: xtq1_75_mmvq_kernel<1, KS><<<grid, threads, 0, stream>>>(w, xr_dup, xr_s, suh, y, d_in, d_out); break;            \
                case 2: xtq1_75_mmvq_kernel<2, KS><<<grid, threads, 0, stream>>>(w, xr_dup, xr_s, suh, y, d_in, d_out); break;            \
                case 3: xtq1_75_mmvq_kernel<3, KS><<<grid, threads, 0, stream>>>(w, xr_dup, xr_s, suh, y, d_in, d_out); break;            \
                case 4: xtq1_75_mmvq_kernel<4, KS><<<grid, threads, 0, stream>>>(w, xr_dup, xr_s, suh, y, d_in, d_out); break;            \
                case 5: xtq1_75_mmvq_kernel<5, KS><<<grid, threads, 0, stream>>>(w, xr_dup, xr_s, suh, y, d_in, d_out); break;            \
                case 6: xtq1_75_mmvq_kernel<6, KS><<<grid, threads, 0, stream>>>(w, xr_dup, xr_s, suh, y, d_in, d_out); break;            \
                case 7: xtq1_75_mmvq_kernel<7, KS><<<grid, threads, 0, stream>>>(w, xr_dup, xr_s, suh, y, d_in, d_out); break;            \
                default: xtq1_75_mmvq_kernel<8, KS><<<grid, threads, 0, stream>>>(w, xr_dup, xr_s, suh, y, d_in, d_out); break;           \
            }

        if (k_split == 1) {
            XTQ_LAUNCH(1)
        } else if (k_split == 2) {
            XTQ_LAUNCH(2)
        } else {
            XTQ_LAUNCH(4)
        }
        #undef XTQ_LAUNCH
        return;
    }

    CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(), stream));

    const int64_t d_in_cap  = d_in > 17408 ? d_in : 17408;
    const int64_t n_col_cap = (n_col + 511) & ~511LL;

    ggml_cuda_pool_alloc<__half> xr16_buf(ctx.pool(), (size_t) n_col_cap * (size_t) d_in_cap);
    __half * xr16 = xr16_buf.get();
    xtq1_75_pre_h128_f16_kernel<<<pre_grid, 128, 0, stream>>>(x, svh, xr16, d_in, n_col);

    const int64_t chunk_rows = 1024;
    ggml_cuda_pool_alloc<__half> wchunk_buf(ctx.pool(), (size_t) chunk_rows * (size_t) d_in_cap);
    __half * wchunk = wchunk_buf.get();

    const float alpha = 1.0f / 256.0f;
    const float beta  = 0.0f;

    for (int64_t row0 = 0; row0 < d_out; row0 += chunk_rows) {
        const int64_t rows = (row0 + chunk_rows <= d_out) ? chunk_rows : (d_out - row0);
        const dim3 dq_grid((unsigned) (rows / 16), (unsigned) (d_in / 16), 1);
        xtq1_75_dequant_chunk_f16_kernel<<<dq_grid, 128, 0, stream>>>(w, wchunk, d_in, row0);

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
    xtq1_75_post_h128_f32_kernel<<<post_grid, 128, 0, stream>>>(y, suh, d_out, n_col);
}
