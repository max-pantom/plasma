// CPU-only reference. Write all first-step logits, then the greedy IDs.
#include <llama.h>
#include <algorithm>
#include <cstdio>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    llama_backend_init();
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    auto model = llama_model_load_from_file(argv[1], params);
    if (!model) return 1;
    auto vocab = llama_model_get_vocab(model);
    auto count = llama_vocab_n_tokens(vocab);
    auto options = llama_context_default_params();
    options.n_ctx = 512;
    auto ctx = llama_init_from_model(model, options);
    auto file = std::fopen(argv[2], "wb");
    if (!ctx || !file) return 1;
    std::vector<llama_token> input{785, 6722, 315, 9625, 374};
    for (int step = 0; step < 32; ++step) {
        if (llama_decode(ctx, llama_batch_get_one(input.data(), input.size()))) return 1;
        auto logits = llama_get_logits_ith(ctx, -1);
        if (!logits) return 1;
        if (!step) {
            std::fwrite(&count, sizeof count, 1, file);
            std::fwrite(logits, sizeof(float), count, file);
        }
        llama_token id = std::max_element(logits, logits + count) - logits;
        if (llama_vocab_is_eog(vocab, id)) break;
        std::fwrite(&id, sizeof id, 1, file);
        input.assign(1, id);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return std::fclose(file) != 0;
}
