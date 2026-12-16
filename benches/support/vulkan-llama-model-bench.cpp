// Exact-token llama.cpp reference for benches/vulkan-bench.rs.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

using Clock = std::chrono::steady_clock;
static void check(bool ok, const char *where) {
    if (!ok) { std::fprintf(stderr, "%s failed\n", where); std::exit(1); }
}
static double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
int main(int argc, char **argv) {
    check(argc >= 2 && argc <= 4, "usage: vulkan-llama-model-bench MODEL.gguf [CONTEXT] [ROUNDS]");
    ggml_backend_load_all();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 99;
    auto *model = llama_model_load_from_file(argv[1], model_params);
    check(model != nullptr, "model load");
    auto context_params = llama_context_default_params();
    context_params.n_ctx = argc >= 3 ? std::atoi(argv[2]) : 256;
    context_params.n_batch = 256;
    context_params.n_ubatch = 256;
    context_params.type_k = GGML_TYPE_F16;
    context_params.type_v = GGML_TYPE_F16;
    context_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto *ctx = llama_init_from_model(model, context_params);
    check(ctx != nullptr, "context init");
    std::vector<llama_token> prompt(32, 17);
    llama_token token = 17;
    const int rounds = argc == 4 ? std::atoi(argv[3]) : 4;
    check(rounds > 0, "positive rounds");
    for (int round = 0; round < rounds; ++round) {
        llama_memory_clear(llama_get_memory(ctx), false);
        auto start = Clock::now();
        check(llama_decode(ctx, llama_batch_get_one(prompt.data(), prompt.size())) == 0, "prefill");
        check(llama_get_logits_ith(ctx, -1) != nullptr, "prefill logits");
        const double pp = ms(start);
        start = Clock::now();
        for (int step = 0; step < 128; ++step) {
            check(llama_decode(ctx, llama_batch_get_one(&token, 1)) == 0, "decode");
            check(llama_get_logits_ith(ctx, -1) != nullptr, "decode logits");
        }
        const double tg = ms(start);
        std::printf("round=%d pp32_ms=%.3f tg128_ms=%.3f tg_tok_s=%.1f\n", round, pp, tg, 128000.0 / tg);
        std::fflush(stdout);
    }
    llama_free(ctx);
    llama_model_free(model);
}
