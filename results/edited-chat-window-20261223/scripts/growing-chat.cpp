// Chats that only grow (never cut far back), cachePrompt on: prints every reply and token id, to compare two builds of
// moeflash-core byte for byte. growing-chat MODEL TEXT_FILE POOL_MIB THINKING(0/1)
#include "moeflash-core.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
int main(int argc, char ** v) {
    moeflash_load_args la;
    la.path = v[1]; la.pool_mib = atoi(v[3]); la.threads = argc > 5 ? atoi(v[5]) : 4; la.n_ctx = 8192;
    auto e = moeflash_load(la);
    std::stringstream ss;
    ss << std::ifstream(v[2]).rdbuf();
    const std::string t = ss.str();
    std::vector<std::pair<std::string, std::string>> chat;
    for (const std::string & q : {std::string("Name three rivers in Europe and one fact about each."), t + "\n\nWhat is the text about? One sentence.",
                                  std::string("And which of the rivers is the longest?"), t.substr(0, 900) + "\n\nSay that in one sentence.", std::string("Thanks. Write a two-line poem about it.")}) {
        chat.push_back({"user", q});
        moeflash_gen_args g;
        g.messages = chat; g.max_tokens = 60; g.cache_prompt = true; g.thinking = atoi(v[4]) != 0;
        std::string s, ids;
        moeflash_sink k;
        k.on_token = [&](const std::string & x) { s += x; return true; };
        k.on_id    = [&](llama_token i) { ids += " " + std::to_string(i); };
        double o[MOEFLASH_GEN_N];
        moeflash_generate(e.get(), g, k, o);
        printf("turn %zu: read %.0f of %.0f tokens\n%s\nids:%s\n\n", chat.size() / 2 + 1, o[1], o[0], s.c_str(), ids.c_str());
        fflush(stdout);
        chat.push_back({"assistant", s});
    }
}
