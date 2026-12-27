// Small libllama driver. Tokenization takes newline-delimited hex UTF-8.
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ggml-backend.h"
#include "llama.h"

enum { BLOCK = 256, WARMUP = 127, CONTEXT = 1024, MAX_CHAT = 96 };

static void require(bool ok, const char *message) {
    if (!ok) {
        fprintf(stderr, "%s\n", message);
        exit(1);
    }
}

static void quiet(enum ggml_log_level level, const char *message, void *unused) {
    (void)unused;
    if (level >= GGML_LOG_LEVEL_WARN) fputs(message, stderr);
}

static void tokenize(const struct llama_vocab *vocab) {
    char *line = NULL;
    size_t capacity = 0;
    ssize_t size;
    while ((size = getline(&line, &capacity, stdin)) >= 0) {
        require(size > 1 && line[size - 1] == '\n' && size % 2 == 1, "bad hex text");
        int bytes = (int)(size / 2);
        for (int i = 0; i < bytes; i++) {
            char pair[] = {line[2*i], line[2*i+1], 0};
            line[i] = (char)strtoul(pair, NULL, 16);
        }
        llama_token *ids = malloc((size_t)bytes * sizeof(*ids));
        require(ids != NULL, "token allocation failed");
        int count = llama_tokenize(vocab, line, bytes, ids, bytes, false, true);
        require(count > 0, "tokenization failed");
        for (int i = 0; i < count; i++) printf("%s%d", i ? " " : "", ids[i]);
        putchar('\n');
        free(ids);
    }
    free(line);
}

static void prefill(struct llama_context *ctx, llama_token *ids, int count, bool text) {
    struct llama_batch batch = llama_batch_init(count, 0, 1);
    batch.n_tokens = count;
    for (int i = 0; i < count; i++) {
        batch.token[i] = ids[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = text ? i >= WARMUP && i < count - 1 : i == count - 1;
    }
    require(llama_decode(ctx, batch) == 0, "prefill failed");
    llama_batch_free(batch);
}

static int argmax(const float *logits, int count) {
    int best = 0;
    for (int i = 1; i < count; ++i) {
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}

static void chat(struct llama_context *ctx, const struct llama_vocab *vocab, int nv) {
    llama_token out[MAX_CHAT];
    int count = 0;
    bool stopped = false;
    while (count < MAX_CHAT) {
        int next = argmax(llama_get_logits_ith(ctx, -1), nv);
        if (llama_vocab_is_eog(vocab, next)) {
            stopped = true;
            break;
        }
        out[count++] = next;
        if (count < MAX_CHAT) {
            require(llama_decode(ctx, llama_batch_get_one(&next, 1)) == 0, "chat decode failed");
        }
    }
    char answer[32768];
    int bytes = llama_detokenize(vocab, out, count, answer, sizeof(answer), true, false);
    require(bytes >= 0, "detokenization failed");
    printf("%s ", stopped ? "stop" : "length");
    for (int i = 0; i < bytes; i++) printf("%02x", (unsigned char)answer[i]);
    printf(" ");
    for (int i = 0; i < count; i++) printf("%s%d", i ? "," : "", out[i]);
    putchar('\n');
}

int main(int argc, char **argv) {
    require(argc == 3 || (argc >= 6 && (argc - 3) % 3 == 0),
            "usage: eval MODEL tok | eval MODEL cpu|metal [REQUESTS LOGITS ANSWERS]...");
    bool tok = strcmp(argv[2], "tok") == 0;
    bool metal = strcmp(argv[2], "metal") == 0;
    require(tok ? argc == 3 : argc >= 6 && (metal || strcmp(argv[2], "cpu") == 0), "bad mode");
    llama_log_set(quiet, NULL);
    ggml_backend_load_all();
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t no_devices[] = {NULL};
    if (!metal) mp.devices = no_devices;
    mp.n_gpu_layers = metal ? 999 : 0;
    mp.vocab_only = tok;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    require(model != NULL, "model load failed");
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    int nv = llama_vocab_n_tokens(vocab);
    require(nv == 151936, "unexpected vocabulary size");
    if (tok) {
        tokenize(vocab);
    } else {
        struct llama_context_params cp = llama_context_default_params();
        cp.n_ctx = CONTEXT;
        cp.n_batch = cp.n_ubatch = BLOCK;
        cp.n_threads = cp.n_threads_batch = 4;
        cp.offload_kqv = cp.op_offload = metal;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.type_k = cp.type_v = GGML_TYPE_F32;
        struct llama_context *ctx = llama_init_from_model(model, cp);
        require(ctx != NULL, "context creation failed");
        for (int file = 3; file < argc; file += 3) {
            FILE *requests = fopen(argv[file], "r");
            FILE *output = fopen(argv[file+1], "wb");
            require(requests && output && freopen(argv[file+2], "w", stdout),
                    "could not open input or output");
            char type;
            int count;
            while (fscanf(requests, " %c%d", &type, &count) == 2) {
                require(count > 0 && count <= BLOCK && strchr("TMC", type), "bad request");
                require(type != 'T' || count == BLOCK, "bad block length");
                llama_token ids[BLOCK];
                for (int i = 0; i < count; i++) {
                    require(fscanf(requests, "%d", &ids[i]) == 1, "missing request token");
                }
                llama_memory_clear(llama_get_memory(ctx), true);
                prefill(ctx, ids, count, type == 'T');
                if (type == 'C') {
                    chat(ctx, vocab, nv);
                } else if (type == 'M') {
                    const float *logits = llama_get_logits_ith(ctx, -1);
                    int choices;
                    require(fscanf(requests, "%d", &choices) == 1 && choices >= 2 && choices <= 5,
                            "bad choice count");
                    int best = -1;
                    float score = -1.0f/0.0f;
                    for (int i = 0; i < choices; i++) {
                        int id;
                        require(fscanf(requests, "%d", &id) == 1 && id >= 0 && id < nv, "bad choice token");
                        if (logits[id] > score) {
                            best = i;
                            score = logits[id];
                        }
                    }
                    printf("%d\n", best);
                } else {
                    for (int i = WARMUP; i < count - 1; i++) {
                        const float *logits = llama_get_logits_ith(ctx, i);
                        require(logits && fwrite(logits, sizeof(float), nv, output) == (size_t)nv,
                                "failed to write logits");
                    }
                }
            }
            require(feof(requests) && fclose(output) == 0, "incomplete request or output");
            fclose(requests);
            require(fflush(stdout) == 0, "answer output failed");
        }
        llama_free(ctx);
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
