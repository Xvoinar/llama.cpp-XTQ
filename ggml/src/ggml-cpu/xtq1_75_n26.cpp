// XTQ1_75_N26 -- clean-room n=26 rate (52 B / 256 weights = 1.6250 bpw), type 145.
// Generated from xtq1_75.cpp by changing ONLY the geometry macro: the pair funnel of
// `xtq_unpack_tile` is rate-generic (verified 0/102400 mismatches vs codec.unpack_tile
// for n=26 AND n=28), and the 15-bit SPEC1 codebook is identical at every rate.
// The H128 / svh / suh contract is untouched, so the scale pipeline is shared.
#include "xtq1_75_n26.h"

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "ggml-xtq.h"

#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

#define XTQ_TILE   256
#define XTQ_HALFW  26   // N26: 52 B / 256 weights = 1.6250 bpw
#define XTQ_WBITS  15

static float g_xtq1_75_n26_lut[1 << XTQ_WBITS];
static std::once_flag g_xtq1_75_n26_lut_once;

static inline int xtq_bit_end(int t, int n) {
    return ((t + 1) * n) >> 4;
}

static inline uint32_t xtq_word_u32(const uint16_t * w, int i) {
    return (uint32_t) w[i * 2] | ((uint32_t) w[i * 2 + 1] << 16);
}

static inline float xtq_f16_to_f32(uint16_t u) {
    return ggml_fp16_to_fp32((ggml_fp16_t) u);
}

static inline uint16_t xtq_f32_to_f16(float f) {
    return (uint16_t) ggml_fp32_to_fp16(f);
}

static void xtq_n26_unpack_tile(const uint16_t * words, uint16_t * out) {
    const int wc    = XTQ_HALFW / 2;
    const int total = (XTQ_TILE * XTQ_HALFW) >> 4;

    for (int thread = 0; thread < XTQ_TILE / 2; ++thread) {
        const int e0     = xtq_bit_end(thread * 2, XTQ_HALFW);
        const int e1     = xtq_bit_end(thread * 2 + 1, XTQ_HALFW);
        const int bit0   = e0 + total - 16;
        const int bit2   = e1 + total;
        const int index0 = bit0 / 32;
        const int index1 = (bit2 - 1) / 32;
        const int shift  = (index1 + 1) * 32 - bit2;

        const uint64_t merged = ((uint64_t) xtq_word_u32(words, index0 % wc) << 32)
                              |  (uint64_t) xtq_word_u32(words, index1 % wc);
        const uint32_t funnel = (uint32_t) ((merged >> shift) & 0xFFFFFFFFu);
        const int fresh = e1 - e0;

        out[thread * 2]     = (uint16_t) ((funnel >> fresh) & 0xFFFF);
        out[thread * 2 + 1] = (uint16_t) (funnel & 0xFFFF);
    }
}

static void xtq_h128_unnorm(float * v) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += len << 1) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
}

static void xtq_n26_init_table_once(void) {
    std::call_once(g_xtq1_75_n26_lut_once, []() {
        for (uint32_t cw = 0; cw < (1u << XTQ_WBITS); ++cw) {
            const uint32_t h  = (cw * 0x862C1D37u) & 0x8FF28C50u;
            const float    lo = xtq_f16_to_f32((uint16_t) (h & 0xFFFFu));
            const float    hi = xtq_f16_to_f32((uint16_t) (h >> 16));
            g_xtq1_75_n26_lut[cw] = xtq_f16_to_f32(xtq_f32_to_f16(lo + hi));
        }
    });
}

float ggml_xtq1_75_n26_lut(uint16_t cw) {
    xtq_n26_init_table_once();
    return g_xtq1_75_n26_lut[cw & ((1u << XTQ_WBITS) - 1)];
}

void ggml_compute_forward_mul_mat_xtq1_75_n26(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    const int64_t d_in  = src0->ne[0];
    const int64_t d_out = src0->ne[1];
    const int64_t n_col = src1->ne[1] * src1->ne[2] * src1->ne[3];

    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(d_in % 256 == 0);
    GGML_ASSERT(d_out % 128 == 0);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16);

    struct ggml_xtq_scales sc;
    if (!ggml_xtq_lookup(src0->data, &sc)) {
        GGML_ABORT("XTQ1_75 weight has no registered scales");
    }
    GGML_ASSERT(sc.d_in == d_in && sc.d_out == d_out);

    xtq_n26_init_table_once();

    const int ith = params->ith;
    const int nth = params->nth;

    float * xr_all = (float *) params->wdata;
    std::vector<float> xr_local;
    if (xr_all == NULL || (int64_t) params->wsize < d_in * n_col * (int64_t) sizeof(float)) {
        xr_local.resize((size_t) (d_in * n_col));
        xr_all = xr_local.data();
    }

    const int n_cb = (int) (d_in / 16);

    for (int64_t c = ith; c < n_col; c += nth) {
        float * xr = xr_all + (size_t) c * d_in;
        for (int64_t j = 0; j < d_in; ++j) {
            float v;
            if (src1->type == GGML_TYPE_F32) {
                v = ((const float *) src1->data)[(size_t) c * d_in + j];
            } else {
                v = xtq_f16_to_f32(((const uint16_t *) src1->data)[(size_t) c * d_in + j]);
            }
            xr[j] = xtq_f16_to_f32(sc.svh[j]) * v;
        }
        for (int64_t b = 0; b < d_in; b += 128) {
            xtq_h128_unnorm(xr + b);
        }
    }
    if (nth > 1) {
        ggml_barrier(params->threadpool);
    }

    const int64_t n_band = d_out / 128;
    uint16_t tile[XTQ_TILE];
    float y128[128];

    for (int64_t band = ith; band < n_band; band += nth) {
        const int64_t tr0 = band * 8;
        for (int64_t c = 0; c < n_col; ++c) {
            const float * xr = xr_all + (size_t) c * d_in;
            for (int r = 0; r < 128; ++r) {
                y128[r] = 0.0f;
            }
            for (int trl = 0; trl < 8; ++trl) {
                const int64_t tr = tr0 + trl;
                const block_xtq1_75 * row = (const block_xtq1_75 *) src0->data + tr * n_cb;
                float * acc = y128 + trl * 16;
                for (int tc = 0; tc < n_cb; ++tc) {
                    xtq_n26_unpack_tile((const uint16_t *) &row[tc], tile);
                    const float * xc = xr + tc * 16;
                    for (int r = 0; r < 16; ++r) {
                        float s = 0.0f;
                        const uint16_t * crow = tile + r * 16;
                        for (int k = 0; k < 16; ++k) {
                            s += g_xtq1_75_n26_lut[crow[k] & 0x7FFF] * xc[k];
                        }
                        acc[r] += s;
                    }
                }
            }
            xtq_h128_unnorm(y128);
            for (int r = 0; r < 128; ++r) {
                const int64_t o = band * 128 + r;
                ((float *) dst->data)[(size_t) c * d_out + o] = xtq_f16_to_f32(sc.suh[o]) * y128[r];
            }
        }
    }
}
