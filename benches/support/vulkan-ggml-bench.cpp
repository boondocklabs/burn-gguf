// Matched GGUF Q8_0 projection timings through llama.cpp's Vulkan backend.
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
static void check(bool ok, const char *where) {
    if (!ok) { std::fprintf(stderr, "%s failed\n", where); std::exit(1); }
}
int main(int argc, char **argv) {
    check(argc == 2, "usage: vulkan-ggml-bench MODEL.gguf");
    auto *be = ggml_backend_init_by_name("Vulkan0", nullptr);
    check(be != nullptr, "Vulkan0 backend");
    auto *g = gguf_init_from_file(argv[1], {.no_alloc = true, .ctx = nullptr});
    check(g != nullptr, "GGUF open");
    std::ifstream file(argv[1], std::ios::binary);
    for (const auto &name : {"blk.0.attn_q.weight", "token_embd.weight"}) {
        auto idx = gguf_find_tensor(g, name);
        check(idx >= 0, "GGUF tensor");
        const auto cols = gguf_get_tensor_ne(g, idx)[0];
        const auto rows = gguf_get_tensor_ne(g, idx)[1];
        for (int batch : {1, 32}) {
            auto *ctx = ggml_init({.mem_size = 1024 * 1024, .mem_buffer = nullptr, .no_alloc = true});
            auto *w = ggml_new_tensor_2d(ctx, gguf_get_tensor_type(g, idx), cols, rows);
            auto *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, batch);
            auto *y = ggml_mul_mat(ctx, w, x);
            auto *graph = ggml_new_graph_custom(ctx, 16, false);
            ggml_build_forward_expand(graph, y);
            auto *buffer = ggml_backend_alloc_ctx_tensors(ctx, be);
            check(buffer != nullptr, "Vulkan allocation");
            std::vector<char> raw(ggml_nbytes(w));
            file.seekg(gguf_get_data_offset(g) + gguf_get_tensor_offset(g, idx));
            check(bool(file.read(raw.data(), raw.size())), "GGUF tensor read");
            ggml_backend_tensor_set(w, raw.data(), 0, raw.size());
            std::vector<float> input(cols * batch, 0.125f);
            ggml_backend_tensor_set(x, input.data(), 0, input.size() * sizeof(float));
            std::vector<float> output(ggml_nelements(y));
            std::vector<double> times, readback_times;
            for (int iter = 0; iter < 21; ++iter) {
                auto start = Clock::now();
                check(ggml_backend_graph_compute(be, graph) == GGML_STATUS_SUCCESS, "Vulkan graph");
                ggml_backend_synchronize(be);
                auto synced = Clock::now();
                ggml_backend_tensor_get(y, output.data(), 0, output.size() * sizeof(float));
                if (iter > 0) {
                    times.push_back(std::chrono::duration<double, std::milli>(synced - start).count());
                    readback_times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
                }
            }
            std::sort(times.begin(), times.end());
            std::sort(readback_times.begin(), readback_times.end());
            std::printf("kernel=%s batch=%d gpu_sync_ms=%.4f with_readback_ms=%.4f\n", name, batch, times[10], readback_times[10]);
            ggml_backend_buffer_free(buffer);
            ggml_free(ctx);
        }
    }
    gguf_free(g);
    ggml_backend_free(be);
}
