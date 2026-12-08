#pragma once

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

void ggml_compute_forward_mul_mat_xtq1_75_n26(const struct ggml_compute_params * params, struct ggml_tensor * dst);

float ggml_xtq1_75_n26_lut(uint16_t cw);

#ifdef __cplusplus
}
#endif
