// Reference greedy runner on Homebrew libllama. Not part of the engine.
//   ref_llama MODEL f32|cpu|metal REQUESTS LOGITS_DIR one JSON line per request on stdout
//       f32 = CPU backend with an F32 KV cache (llama.cpp defaults to F16); used on the F32 file
//   ref_llama MODEL tokenize TEXTFILE                 ids of the whole file (specials parsed)
// Request line: name n_gen ignore_eos id id ...
// The timing fields use the harness definitions: t = ms since the generate call, per new token.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "llama.h"
#include "ggml-backend.h"

#define TOP 16

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static void quiet(enum ggml_log_level level, const char *text, void *ud) {
    (void)ud;
    if (level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: see source\n"); return 2; }
    llama_log_set(quiet, NULL);
    ggml_backend_load_all();
    llama_backend_init();
    int tok_mode = !strcmp(argv[2], "tokenize");
    int metal = !strcmp(argv[2], "metal");
    int f32 = !strcmp(argv[2], "f32");

    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = metal ? 999 : 0;
    mp.vocab_only = tok_mode;
    ggml_backend_dev_t none[1] = { NULL };
    if (!metal) mp.devices = none;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    int nv = llama_vocab_n_tokens(vocab);

    if (tok_mode) {
        FILE *f = fopen(argv[3], "rb");
        if (!f) return 1;
        static char text[1 << 20];
        int n = (int)fread(text, 1, sizeof text, f);
        fclose(f);
        static llama_token ids[1 << 18];
        int k = llama_tokenize(vocab, text, n, ids, 1 << 18, false, true);
        for (int i = 0; i < k; i++) printf("%d ", ids[i]);
        printf("\n");
        return 0;
    }
    if (argc < 5) return 2;

    FILE *req = fopen(argv[3], "r");
    if (!req) return 1;
    static char line[1 << 18];
    while (fgets(line, sizeof line, req)) {
        static llama_token ids[1 << 15];
        char name[128];
        int n_gen = 0, ignore_eos = 0, np = 0;
        char *s = strtok(line, " \n");
        if (!s) continue;
        snprintf(name, sizeof name, "%s", s);
        n_gen = atoi(strtok(NULL, " \n"));
        ignore_eos = atoi(strtok(NULL, " \n"));
        while ((s = strtok(NULL, " \n"))) ids[np++] = atoi(s);

        double t0 = now_ms();
        struct llama_context_params cp = llama_context_default_params();
        cp.n_ctx = np + n_gen + 8;
        cp.n_batch = 512;
        cp.n_ubatch = 512;
        cp.n_threads = 4;
        cp.n_threads_batch = 4;
        cp.offload_kqv = metal;
        cp.op_offload = metal;
        if (f32) cp.type_k = cp.type_v = GGML_TYPE_F32;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED; // with it on, CPU llama.cpp once gave a wrong key
        struct llama_context *ctx = llama_init_from_model(model, cp);
        if (!ctx) return 1;
        t0 = now_ms(); // context creation is load, not generation

        for (int i = 0; i < np; i += 512) {
            int n = np - i < 512 ? np - i : 512;
            if (llama_decode(ctx, llama_batch_get_one(ids + i, n))) return 1;
        }
        static int gen[1 << 14];
        static double at[1 << 14];
        static int top_id[1 << 14][TOP];
        static float top_v[1 << 14][TOP];
        int ng = 0;
        const char *finish = "length";
        for (int step = 0; step < n_gen; step++) {
            const float *lg = llama_get_logits_ith(ctx, -1);
            int best[TOP];
            float bv[TOP];
            for (int k = 0; k < TOP; k++) { best[k] = -1; bv[k] = -INFINITY; }
            for (int t = 0; t < nv; t++) {
                if (lg[t] <= bv[TOP - 1]) continue;
                int k = TOP - 1;
                while (k > 0 && lg[t] > bv[k - 1]) { bv[k] = bv[k - 1]; best[k] = best[k - 1]; k--; }
                bv[k] = lg[t];
                best[k] = t;
            }
            at[ng] = now_ms() - t0;
            if (step == 0) {
                char path[1024];
                snprintf(path, sizeof path, "%s/%s.f32", argv[4], name);
                FILE *o = fopen(path, "wb");
                if (!o) return 1;
                fwrite(lg, sizeof(float), nv, o);
                fclose(o);
            }
            for (int k = 0; k < TOP; k++) { top_id[ng][k] = best[k]; top_v[ng][k] = bv[k]; }
            gen[ng++] = best[0];
            if (!ignore_eos && llama_vocab_is_eog(vocab, best[0])) { finish = "stop"; break; }
            llama_token next = best[0];
            if (step + 1 < n_gen && llama_decode(ctx, llama_batch_get_one(&next, 1))) return 1;
        }
        printf("{\"name\":\"%s\",\"promptTokens\":%d,\"finishReason\":\"%s\",\"ids\":[", name, np, finish);
        for (int i = 0; i < ng; i++) printf("%s%d", i ? "," : "", gen[i]);
        printf("],\"t\":[");
        for (int i = 0; i < ng; i++) printf("%s%.3f", i ? "," : "", at[i]);
        printf("],\"top\":[");
        for (int i = 0; i < ng; i++) {
            printf("%s[", i ? "," : "");
            for (int k = 0; k < TOP; k++) printf("%s[%d,%.5f]", k ? "," : "", top_id[i][k], top_v[i][k]);
            printf("]");
        }
        printf("]}\n");
        fflush(stdout);
        llama_free(ctx);
    }
    llama_model_free(model);
    return 0;
}
