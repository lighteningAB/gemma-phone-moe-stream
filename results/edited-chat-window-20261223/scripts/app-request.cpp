// The requests the chat app sends, through moeflash_generate with every field as MoeFlashClient.chatRequest, ChatActivity's
// Send button and the JNI layer set them: messages, 512 tokens, temperature 0.7, seed -1 (random), cachePrompt true, no stop
// strings, no grammar, no thinking. The words are drawn at random, so each step is judged by its scores: is the first choice the one
// of a fresh read of the same tokens, and how far below the fresh read's best is it?
// app-request MODEL POOL_MIB THREADS cpu|staged new|follow-up TEXT_FILE      exit 3 = a gap of 0.5 or more
#include "moeflash-core.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
typedef std::vector<std::pair<std::string, std::string>> chat;
int main(int, char ** v) {
    moeflash_load_args la;
    la.path = v[1]; la.pool_mib = atoi(v[2]); la.threads = atoi(v[3]);
    const std::string route = v[4], what = v[5];
    if (route == "staged") { la.gpu = MOE_HYBRID_GPU_AUTO; la.stage_path = "host"; la.test_zone_c = 40; la.test_min_tokens = 1000; } // the app's threshold is about 1,200
    auto e = moeflash_load(la);
    std::stringstream ss; ss << std::ifstream(v[6]).rdbuf();
    const std::string text = ss.str();
    const int nv = llama_vocab_n_tokens(e->vocab);
    int bad = 0;
    auto send = [&](const std::string & name, const chat & msgs, bool judge, int max_tokens = 512) {
        moeflash_gen_args a;
        a.messages = msgs; a.max_tokens = max_tokens; a.temperature = 0.7f; a.seed = -1; a.cache_prompt = true; a.thinking = false;
        std::string reply; std::vector<llama_token> first, ids;
        moeflash_sink k;
        k.on_token = [&](const std::string & s) { reply += s; return true; };
        k.on_id = [&](llama_token id) {
            const float * l = llama_get_logits_ith(moeflash_ctx(e.get()), -1); // the scores this word was drawn from
            first.push_back((llama_token) (std::max_element(l, l + nv) - l)); ids.push_back(id);
        };
        double o[MOEFLASH_GEN_N];
        moeflash_generate(e.get(), a, k, o);
        printf("%s: prompt %.0f tokens, read %.0f (%s) in %.1f s; reply: %s\n", name.c_str(), o[0], o[1], o[10] > 0 ? "staged" : "cpu", o[2] / 1000, reply.substr(0, 400).c_str());
        if (judge) {
            const std::vector<llama_token> all = e->cached; // prompt + reply without its last token
            const size_t np = (size_t) o[0]; // the fresh read needs its own memory: nothing is sent after a judged request without a new long chat
            llama_context * ctx = moeflash_ctx(e.get());
            llama_memory_clear(llama_get_memory(ctx), true); e->cached.clear();
            float gap = 0; int off = 0;
            const size_t nb = llama_n_batch(ctx);
            for (size_t i = 0; i < all.size(); i += nb) {
                common_batch b(ctx);
                const size_t end = std::min(all.size(), i + nb);
                for (size_t j = i; j < end; j++) { b.add(all[j], (llama_pos) j, 0, j + 1 >= np); }
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get())) { printf("fresh read failed\n"); exit(1); }
                for (size_t j = std::max(i, np - 1); j < end; j++) {
                    const float * l = llama_get_logits_ith(ctx, (int32_t) (j - i));
                    const float g = *std::max_element(l, l + nv) - l[first[j + 1 - np]];
                    gap = std::max(gap, g); off += g > 0;
                }
            }
            bad += gap >= 0.5f;
            printf("%s: %s first choice differs from a fresh read's at %d of %zu words, worst gap %.3f\n", name.c_str(), gap >= 0.5f ? "WRONG" : "ok", off, ids.size(), gap);
        }
        fflush(stdout);
        return reply;
    };
    chat longc = {{"user", text}};
    const int rounds = getenv("ROUNDS") ? atoi(getenv("ROUNDS")) : 1; // "alone" = the control: the same new chats with no long chat before them
    if (what == "new" || what == "alone") for (int round = 0; round < rounds; round++) {
        for (const char * q : {"Write a short poem about the sea.", "What is the capital of France?", "Give me three tips for a better night's sleep.", "Explain what a black hole is in two sentences.", "Write a polite message to cancel a dentist appointment."}) {
            if (what == "new") { send("long chat", longc, false, 16); }
            send(std::string("new chat \"") + q + "\"", {{"user", q}}, true);
        }
    }
    if (what == "follow-up") {
        longc.push_back({"assistant", send("long chat", longc, false, 64)});
        longc.push_back({"user", "Say that again in one sentence."});
        send("follow-up", longc, true);
    }
    printf("requests with a wrong reply: %d\n", bad);
    return bad ? 3 : 0;
}
