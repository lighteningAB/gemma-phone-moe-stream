#pragma once

// Eviction policy of one layer's slot pool. The engine decides which slots
// may be evicted (never one used by the current ubatch); the policy only
// picks among them.

#include <cstdint>
#include <memory>
#include <string>

class moe_flash_policy {
public:
    virtual ~moe_flash_policy() = default;

    // tok: index of the current ubatch (one generated token during decode)
    virtual void on_hit (int slot, uint32_t tok) = 0;
    virtual void on_fill(int slot, int expert, uint32_t tok) = 0;
    // evictable[s] != 0 for the candidate slots; at least one is set
    virtual int  pick_victim(const uint8_t * evictable) = 0;
};

// "lru", or "lfu": least frequently used, counts halved every 64 tokens, ties to the least recently used
// returns nullptr for an unknown name
std::unique_ptr<moe_flash_policy> moe_flash_make_policy(const std::string & name, int n_slot, int n_expert);
