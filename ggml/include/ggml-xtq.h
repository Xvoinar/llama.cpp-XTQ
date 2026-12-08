#pragma once

#include "ggml.h"

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_xtq_scales {
    const uint16_t * suh;
    const uint16_t * svh;
    int64_t d_out;
    int64_t d_in;
};

GGML_API void ggml_xtq_register(const void * weight_data, const void * suh_data, const void * svh_data, int64_t d_out, int64_t d_in);

GGML_API bool ggml_xtq_lookup(const void * weight_data, struct ggml_xtq_scales * out);

GGML_API void ggml_xtq_unregister(const void * weight_data);

GGML_API int64_t ggml_xtq_count(void);

#ifdef __cplusplus
}
#endif
