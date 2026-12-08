#include "ggml-xtq.h"

#include <mutex>
#include <unordered_map>

namespace {

std::mutex g_xtq_mutex;
std::unordered_map<const void *, ggml_xtq_scales> g_xtq_table;

}

void ggml_xtq_register(const void * weight_data, const void * suh_data, const void * svh_data, int64_t d_out, int64_t d_in) {
    if (weight_data == nullptr || suh_data == nullptr || svh_data == nullptr) {
        return;
    }

    ggml_xtq_scales scales;
    scales.suh   = (const uint16_t *) suh_data;
    scales.svh   = (const uint16_t *) svh_data;
    scales.d_out = d_out;
    scales.d_in  = d_in;

    std::lock_guard<std::mutex> lock(g_xtq_mutex);
    g_xtq_table[weight_data] = scales;
}

bool ggml_xtq_lookup(const void * weight_data, struct ggml_xtq_scales * out) {
    if (weight_data == nullptr || out == nullptr) {
        return false;
    }

    std::lock_guard<std::mutex> lock(g_xtq_mutex);
    const auto it = g_xtq_table.find(weight_data);
    if (it == g_xtq_table.end()) {
        return false;
    }

    *out = it->second;
    return true;
}

void ggml_xtq_unregister(const void * weight_data) {
    if (weight_data == nullptr) {
        return;
    }

    std::lock_guard<std::mutex> lock(g_xtq_mutex);
    g_xtq_table.erase(weight_data);
}

int64_t ggml_xtq_count(void) {
    std::lock_guard<std::mutex> lock(g_xtq_mutex);
    return (int64_t) g_xtq_table.size();
}
