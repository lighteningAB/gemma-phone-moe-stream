#include "moe-flash-policy.h"

#include <vector>

namespace {

class lru_policy : public moe_flash_policy {
public:
    explicit lru_policy(int n_slot) : last_use(n_slot, 0) {}

    void on_hit (int slot, uint32_t)      override { last_use[slot] = ++clock; }
    void on_fill(int slot, int, uint32_t) override { last_use[slot] = ++clock; }

    int pick_victim(const uint8_t * evictable) override {
        int best = -1;
        for (int s = 0; s < (int) last_use.size(); ++s) {
            if (evictable[s] && (best < 0 || last_use[s] < last_use[best])) {
                best = s;
            }
        }
        return best;
    }

private:
    uint64_t              clock = 0;
    std::vector<uint64_t> last_use; // per slot
};

// Mirrors tools/trace/cachesim.py lfu(aging_every=64): counts are per expert and survive eviction.
class lfu_aging_policy : public moe_flash_policy {
public:
    lfu_aging_policy(int n_slot, int n_expert) : last_use(n_slot, 0), expert_of(n_slot, -1), count(n_expert, 0.0f) {}

    void on_hit(int slot, uint32_t tok) override {
        age(tok);
        count[expert_of[slot]] += 1.0f;
        last_use[slot] = ++clock;
    }

    void on_fill(int slot, int expert, uint32_t tok) override {
        age(tok);
        expert_of[slot] = expert;
        count[expert] += 1.0f;
        last_use[slot] = ++clock;
    }

    int pick_victim(const uint8_t * evictable) override {
        int best = -1;
        for (int s = 0; s < (int) last_use.size(); ++s) {
            if (!evictable[s]) {
                continue;
            }
            if (best < 0) {
                best = s;
                continue;
            }
            const float cs = count[expert_of[s]], cb = count[expert_of[best]];
            if (cs < cb || (cs == cb && last_use[s] < last_use[best])) {
                best = s;
            }
        }
        return best;
    }

private:
    static constexpr uint32_t aging_every = 64;

    void age(uint32_t tok) {
        const uint32_t epoch = tok / aging_every;
        for (; cur_epoch < epoch; ++cur_epoch) {
            for (float & c : count) {
                c *= 0.5f;
            }
        }
    }

    uint64_t              clock     = 0;
    uint32_t              cur_epoch = 0;
    std::vector<uint64_t> last_use;  // per slot
    std::vector<int>      expert_of; // per slot
    std::vector<float>    count;     // per expert
};

} // namespace

std::unique_ptr<moe_flash_policy> moe_flash_make_policy(const std::string & name, int n_slot, int n_expert) {
    if (name == "lru") {
        return std::make_unique<lru_policy>(n_slot);
    }
    if (name == "lfu") {
        return std::make_unique<lfu_aging_policy>(n_slot, n_expert);
    }
    return nullptr;
}
