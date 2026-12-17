#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/backend.h"
#include "engine/models/fish_audio/assets.h"
#include "engine/models/fish_audio/types.h"

#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

namespace engine::models::fish_audio {

class FishAudioDualARRuntime {
public:
    // Largest native batch; batches run at power-of-two lane counts up to kMaxBatch.
    static constexpr int64_t kMaxBatch = 64;
    static constexpr int64_t kDefaultMaxBatch = 16;

    FishAudioDualARRuntime(
        std::shared_ptr<const FishAudioAssets> assets,
        core::BackendConfig backend,
        int threads,
        size_t graph_arena_bytes,
        size_t weight_context_bytes,
        assets::TensorStorageType weight_storage_type);
    ~FishAudioDualARRuntime();

    engine::codecs::FishDacCodes generate(
        const FishAudioPrompt & prompt,
        const FishAudioGenerationOptions & options,
        const std::function<void(const std::vector<int32_t> &)> & on_frame = {});
    void release_runtime_graphs();

    // Whether generate_batch() can run requests with these options: CUDA or HIP with the device fast-AR sampler,
    // and a top_k it supports.
    void set_max_batch(int64_t max_batch);
    int64_t max_batch() const noexcept;
    void set_kv_cache_type(ggml_type type);
    // Native batches hold a common prompt prefix (the voice reference) once for all lanes instead of a copy in each.
    void set_shared_prefix(bool enabled);
    // Native batches prefill several new prompts in one graph (needs the shared prefix, or no common prefix).
    void set_group_prefill(bool enabled);
    bool supports_batch(const FishAudioGenerationOptions & options) const;
    // 2 to kMaxBatch prompts generated together, one KV lane each. on_done(index, codes) is called as each one ends
    // (im_end or its max_new_tokens), so shorter prompts are reported first; the result holds every prompt's codes.
    std::vector<engine::codecs::FishDacCodes> generate_batch(
        const std::vector<FishAudioPrompt> & prompts,
        const std::vector<FishAudioGenerationOptions> & options,
        const std::function<void(size_t, const engine::codecs::FishDacCodes &)> & on_done = {});

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::models::fish_audio
