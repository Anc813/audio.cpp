#include "engine/models/fish_audio/ar.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/packed_linear_weights.h"
#include "engine/framework/modules/transformers/causal_decoder.h"
#include "engine/framework/modules/transformers/decoder.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"
#include "engine/framework/sampling/torch_random.h"

#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
#include "hip_fast_sampler.h"
#endif

#include "engine/framework/core/constant_tensor_cache.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpp.h>
#include <ggml.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace engine::models::fish_audio {
namespace {

namespace binding = engine::modules::binding;
using Clock = std::chrono::steady_clock;

constexpr int64_t kRasWindow = 10;
constexpr float kRasHighTemperature = 1.0F;
constexpr float kRasHighTopP = 0.9F;

struct FishARProfile {
    double graph_build_prefill_ms = 0.0;
    double graph_build_step_ms = 0.0;
    double graph_build_fast_ms = 0.0;
    double slow_embedding_ms = 0.0;
    double fast_embedding_ms = 0.0;
    double prefill_input_upload_ms = 0.0;
    double prefill_graph_ms = 0.0;
    double prefill_output_read_ms = 0.0;
    double step_input_upload_ms = 0.0;
    double step_mask_upload_ms = 0.0;
    double step_graph_ms = 0.0;
    double step_output_read_ms = 0.0;
    double fast_input_upload_ms = 0.0;
    double fast_mask_upload_ms = 0.0;
    double fast_graph_ms = 0.0;
    double fast_output_read_ms = 0.0;
    double sample_bias_ms = 0.0;
    double sample_main_ms = 0.0;
    double sample_high_ms = 0.0;
    double sample_fast_ms = 0.0;
    int64_t prefill_runs = 0;
    int64_t prefill_lanes = 0;  // prompts prefilled by group prefills (prefill_runs counts the graph runs)
    int64_t step_runs = 0;
    int64_t fast_runs = 0;
    int64_t generated_frames = 0;
};

#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
// The device-resident fast-AR path (embedding gather, mask and position kernel and an exact top-k on the device;
// the final draw stays on the host) runs on HIP and CUDA.
bool device_fast_path_backend(core::BackendType type) {
    return type == core::BackendType::Hip || type == core::BackendType::Cuda;
}
#endif

struct SampleCandidate {
    int32_t index = 0;
    float probability = 0.0F;
};

struct SampleDistribution {
    size_t source_size = 0;
    std::vector<SampleCandidate> candidates;
};

struct GgmlContextDeleter {
    void operator()(ggml_context * ctx) const noexcept {
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
};

struct FishLayerWeights {
    assets::TensorDataF32 input_norm;
    core::TensorValue qkv_proj;
    core::TensorValue o_proj;
    std::optional<assets::TensorDataF32> q_norm;
    std::optional<assets::TensorDataF32> k_norm;
    assets::TensorDataF32 post_norm;
    core::TensorValue gate_up_proj;
    core::TensorValue down_proj;
};

struct FishDualARWeights {
    std::shared_ptr<core::BackendWeightStore> store;
    assets::TensorData text_embedding_host;
    assets::TensorData codebook_embedding_host;
    assets::TensorData fast_embedding_host;
    core::TensorValue text_embedding;
    std::vector<FishLayerWeights> slow_layers;
    assets::TensorDataF32 slow_norm;
    std::vector<FishLayerWeights> fast_layers;
    assets::TensorDataF32 fast_norm;
    core::TensorValue fast_output;
};

struct SlowForwardOutput {
    std::vector<float> logits;
    std::vector<float> hidden;
};

struct SlowPrefillOutput {
    SlowForwardOutput forward;
};

struct FishPrefillCacheTarget {
    std::vector<core::TensorValue> keys;
    std::vector<core::TensorValue> values;
    // The lane of a batched cache ([batch, steps, heads, head_dim]) to fill; 0 for the single-sequence cache.
    int64_t lane = 0;
};

modules::DecoderActivationCastPolicy fish_activation_cast_policy(core::BackendType backend_type) {
    modules::DecoderActivationCastPolicy policy;
    if (backend_type == core::BackendType::Vulkan) {
        return policy;
    }
    policy.enabled = true;
    policy.type = GGML_TYPE_BF16;
    // One ROUND_BF16 kernel per cast point instead of two cast kernels (F32 -> BF16 -> F32), which ggml can also fuse
    // into the op before it; the values are the same. About 13 cast points a layer, so on CUDA this removes ~780 of
    // the slow step's ~2,700 kernels and 68 of each fast step's 225.
    policy.fused_round = backend_type == core::BackendType::Cuda || backend_type == core::BackendType::Hip;
    policy.after_input_norm = true;
    policy.after_qkv_projection = true;
    policy.after_qk_norm = true;
    policy.after_rope = true;
    // The slow and fast AR keep their static KV caches in BF16, so rounding the updated cache to BF16 changes no
    // value. On CUDA and HIP the cache then feeds flash attention, which converts BF16 K/V to F16 itself; skipping
    // the round trip there drops a BF16 copy and an F32 conversion of the whole cache per layer and decode step.
    policy.after_static_cache_update = !core::uses_ggml_cuda_or_hip_backend(backend_type);
    policy.after_attention = true;
    policy.after_attention_output = true;
    policy.after_residual = true;
    policy.after_ffn_norm = true;
    policy.after_mlp_projection = true;
    policy.after_mlp_silu = true;
    policy.after_mlp_mul = true;
    policy.after_output = true;
    return policy;
}

// Storage type of the static K/V caches. Vulkan keeps F32. On CUDA and HIP, K (after RoPE) and V (after the QKV
// projection) are already rounded to BF16 by the activation cast policy, and flash attention converts BF16 K/V to
// F16 on every layer and step; an F16 cache holds those same F16 values, so the numbers the kernel reads are
// unchanged and the per-step conversion of the whole cache goes away. Other backends keep BF16.
ggml_type fish_kv_cache_type(core::BackendType backend_type) {
    if (backend_type == core::BackendType::Vulkan) {
        return GGML_TYPE_F32;
    }
    return core::uses_ggml_cuda_or_hip_backend(backend_type) ? GGML_TYPE_F16 : GGML_TYPE_BF16;
}

modules::CausalDecoderConfig make_slow_decoder_config(
    const FishAudioTextConfig & config,
    core::BackendType backend_type) {
    modules::CausalDecoderConfig out;
    out.stack.hidden_size = config.dim;
    out.stack.num_attention_heads = config.n_head;
    out.stack.num_key_value_heads = config.n_local_heads;
    out.stack.head_dim = config.head_dim;
    out.stack.intermediate_size = config.intermediate_size;
    out.stack.layers = config.n_layer;
    out.stack.rms_norm_eps = config.norm_eps;
    out.stack.rope_theta = config.rope_base;
    out.stack.rope_type = GGML_ROPE_TYPE_NORMAL;
    out.stack.attention_precision = GGML_PREC_F32;
    out.stack.qkv_layout = modules::DecoderQKVLayout::PackedQKV;
    out.stack.use_qk_norm = config.attention_qk_norm;
    out.stack.activation_cast = fish_activation_cast_policy(backend_type);
    out.stack.runtime.attention.prefill_mode = modules::DecoderAttentionMode::FlashGroupedViewKV;
    out.stack.runtime.attention.static_mode = modules::DecoderAttentionMode::FlashGroupedViewKV;
    out.stack.runtime.static_cache.update_mode = modules::DecoderStaticCacheUpdateMode::DirectSetRows;
    out.stack.runtime.static_cache.set_rows_mode = modules::DecoderStaticCacheSetRowsMode::BackendViewOptimized;
    out.stack.runtime.mlp.mode = modules::DecoderMLPMode::PackedGateUp;
    out.logits_size = config.vocab_size;
    out.logits_mode = modules::CausalDecoderLogitsMode::LastStep;
    out.lm_head_precision = GGML_PREC_F32;
    return out;
}

modules::CausalDecoderConfig make_fast_decoder_config(
    const FishAudioFastConfig & config,
    core::BackendType backend_type) {
    modules::CausalDecoderConfig out;
    out.stack.hidden_size = config.dim;
    out.stack.num_attention_heads = config.n_head;
    out.stack.num_key_value_heads = config.n_local_heads;
    out.stack.head_dim = config.head_dim;
    out.stack.intermediate_size = config.intermediate_size;
    out.stack.layers = config.n_layer;
    out.stack.rms_norm_eps = config.norm_eps;
    out.stack.rope_theta = config.rope_base;
    out.stack.rope_type = GGML_ROPE_TYPE_NORMAL;
    out.stack.attention_precision = GGML_PREC_F32;
    out.stack.qkv_layout = modules::DecoderQKVLayout::PackedQKV;
    out.stack.use_qk_norm = config.attention_qk_norm;
    out.stack.activation_cast = fish_activation_cast_policy(backend_type);
    out.stack.runtime.attention.prefill_mode = modules::DecoderAttentionMode::FlashGroupedViewKV;
    out.stack.runtime.attention.static_mode = modules::DecoderAttentionMode::FlashGroupedViewKV;
    out.stack.runtime.static_cache.update_mode = modules::DecoderStaticCacheUpdateMode::DirectSetRows;
    out.stack.runtime.static_cache.set_rows_mode = modules::DecoderStaticCacheSetRowsMode::BackendViewOptimized;
    out.stack.runtime.mlp.mode = modules::DecoderMLPMode::PackedGateUp;
    out.logits_size = config.vocab_size;
    out.logits_mode = modules::CausalDecoderLogitsMode::LastStep;
    out.lm_head_precision = GGML_PREC_F32;
    return out;
}

modules::DecoderLayerWeights bind_layer(
    core::ConstantTensorCache & constants,
    const FishLayerWeights & weights,
    bool use_qk_norm) {
    modules::DecoderLayerWeights out;
    out.input_norm = binding::norm_data(constants, weights.input_norm);
    out.self_attention.qkv_weight = weights.qkv_proj;
    out.self_attention.out_weight = weights.o_proj;
    if (use_qk_norm) {
        if (!weights.q_norm.has_value() || !weights.k_norm.has_value()) {
            throw std::runtime_error("Fish Audio q/k norm weights are missing");
        }
        out.q_norm = binding::norm_data(constants, *weights.q_norm);
        out.k_norm = binding::norm_data(constants, *weights.k_norm);
    }
    out.post_norm = binding::norm_data(constants, weights.post_norm);
    out.mlp.gate_up_proj = binding::linear_data(constants, weights.gate_up_proj);
    out.mlp.down_proj = binding::linear_data(constants, weights.down_proj);
    return out;
}

modules::CausalDecoderWeights bind_slow_weights(
    core::ConstantTensorCache & constants,
    const FishDualARWeights & weights,
    const FishAudioTextConfig & config) {
    modules::CausalDecoderWeights out;
    out.stack.layers.reserve(weights.slow_layers.size());
    for (const auto & layer : weights.slow_layers) {
        out.stack.layers.push_back(bind_layer(constants, layer, config.attention_qk_norm));
    }
    out.final_norm = binding::norm_data(constants, weights.slow_norm);
    out.lm_head = binding::linear_data(constants, weights.text_embedding);
    return out;
}

modules::DecoderLayerWeights bind_fast_layer(
    core::ConstantTensorCache & constants,
    const FishLayerWeights & weights,
    const FishAudioFastConfig & config) {
    return bind_layer(constants, weights, config.attention_qk_norm);
}

void copy_tensor_row_to_f32(const assets::TensorData & table, int64_t row, int64_t width, float * out) {
    if (row < 0 || width <= 0 || table.shape.rank != 2 || table.shape.dims[1] != width ||
        row >= table.shape.dims[0]) {
        throw std::runtime_error("Fish Audio embedding row lookup shape mismatch");
    }
    const size_t row_bytes = ggml_row_size(table.type, width);
    const size_t offset = static_cast<size_t>(row) * row_bytes;
    if (offset + row_bytes > table.bytes.size()) {
        throw std::runtime_error("Fish Audio embedding row lookup exceeded tensor storage");
    }
    const auto * bytes = reinterpret_cast<const uint8_t *>(table.bytes.data()) + offset;
    if (table.type == GGML_TYPE_F32) {
        std::memcpy(out, bytes, static_cast<size_t>(width) * sizeof(float));
    } else if (table.type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(bytes), out, width);
    } else if (table.type == GGML_TYPE_BF16) {
        ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(bytes), out, width);
    } else {
        throw std::runtime_error("Fish Audio host embedding lookup requires f32/f16/bf16 native embeddings");
    }
}

std::vector<float> lookup_row(const assets::TensorData & table, int64_t row, int64_t width) {
    std::vector<float> out(static_cast<size_t>(width), 0.0F);
    copy_tensor_row_to_f32(table, row, width, out.data());
    return out;
}

void add_row(const assets::TensorData & table, int64_t row, int64_t width, std::vector<float> & out) {
    std::vector<float> tmp(static_cast<size_t>(width), 0.0F);
    copy_tensor_row_to_f32(table, row, width, tmp.data());
    for (int64_t i = 0; i < width; ++i) {
        out[static_cast<size_t>(i)] += tmp[static_cast<size_t>(i)];
    }
}

bool is_semantic_token(const FishAudioConfig & config, int32_t token) {
    return token >= config.semantic_start_token_id && token <= config.semantic_end_token_id;
}

std::vector<float> build_slow_embeddings_slice(
    const FishAudioConfig & config,
    const FishDualARWeights & weights,
    const int32_t * matrix,
    int64_t total_steps,
    int64_t start_step,
    int64_t count) {
    const int64_t rows = config.fast.num_codebooks + 1;
    const int64_t hidden = config.text.dim;
    std::vector<float> out(static_cast<size_t>(count * hidden), 0.0F);
    const float semantic_scale = 1.0F / std::sqrt(static_cast<float>(rows));
    for (int64_t i = 0; i < count; ++i) {
        const int64_t step = start_step + i;
        const int32_t token = matrix[step];
        auto row = lookup_row(weights.text_embedding_host, token, hidden);
        if (is_semantic_token(config, token)) {
            for (int64_t codebook = 0; codebook < config.fast.num_codebooks; ++codebook) {
                const int32_t code = matrix[(codebook + 1) * total_steps + step];
                add_row(
                    weights.codebook_embedding_host,
                    codebook * config.fast.vocab_size + code,
                    hidden,
                    row);
            }
            for (float & value : row) {
                value *= semantic_scale;
            }
        }
        std::copy(row.begin(), row.end(), out.begin() + static_cast<std::ptrdiff_t>(i * hidden));
    }
    return out;
}

std::vector<float> build_slow_embeddings(
    const FishAudioConfig & config,
    const FishDualARWeights & weights,
    const int32_t * matrix,
    int64_t steps) {
    return build_slow_embeddings_slice(config, weights, matrix, steps, 0, steps);
}

std::vector<float> build_slow_embedding_for_frame(
    const FishAudioConfig & config,
    const FishDualARWeights & weights,
    const std::vector<int32_t> & frame) {
    if (static_cast<int64_t>(frame.size()) != config.fast.num_codebooks + 1) {
        throw std::runtime_error("Fish Audio frame size mismatch");
    }
    return build_slow_embeddings(config, weights, frame.data(), 1);
}

std::vector<float> build_fast_embedding(
    const FishAudioConfig & config,
    const FishDualARWeights & weights,
    int32_t code) {
    return lookup_row(weights.fast_embedding_host, code, config.fast.dim);
}

FishLayerWeights load_layer(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const std::string & prefix,
    int64_t hidden,
    int64_t heads,
    int64_t kv_heads,
    int64_t head_dim,
    int64_t intermediate,
    bool qk_norm,
    assets::TensorStorageType storage_type) {
    FishLayerWeights w;
    w.input_norm = source.require_f32_tensor(prefix + ".attention_norm.weight", {hidden});
    // QKV and gate/up are packed along the leading dimension by the shared builder, which records views of one
    // device tensor and copies each source from the mapped file at upload time: no host-side concatenation.
    modules::PackedLinearWeightsConfig qkv_config;
    qkv_config.in_features = hidden;
    qkv_config.defer_upload = true;
    qkv_config.sources = {
        {prefix + ".attention.q_proj.weight", std::nullopt, heads * head_dim},
        {prefix + ".attention.k_proj.weight", std::nullopt, kv_heads * head_dim},
        {prefix + ".attention.v_proj.weight", std::nullopt, kv_heads * head_dim},
    };
    w.qkv_proj = modules::PackedLinearWeightsBuilder(std::move(qkv_config)).build(store, source, storage_type).weight;
    w.o_proj = store.load_tensor(source, prefix + ".attention.wo.weight", storage_type, {hidden, heads * head_dim});
    if (qk_norm) {
        w.q_norm = source.require_f32_tensor(prefix + ".attention.q_norm.weight", {head_dim});
        w.k_norm = source.require_f32_tensor(prefix + ".attention.k_norm.weight", {head_dim});
    }
    w.post_norm = source.require_f32_tensor(prefix + ".ffn_norm.weight", {hidden});
    w.down_proj = store.load_tensor(source, prefix + ".feed_forward.w2.weight", storage_type, {hidden, intermediate});
    modules::PackedLinearWeightsConfig gate_up_config;
    gate_up_config.in_features = hidden;
    gate_up_config.defer_upload = true;
    gate_up_config.sources = {
        {prefix + ".feed_forward.w1.weight", std::nullopt, intermediate},
        {prefix + ".feed_forward.w3.weight", std::nullopt, intermediate},
    };
    w.gate_up_proj =
        modules::PackedLinearWeightsBuilder(std::move(gate_up_config)).build(store, source, storage_type).weight;
    return w;
}

FishDualARWeights load_ar_weights(
    const FishAudioAssets & assets,
    ggml_backend_t backend,
    core::BackendType backend_type,
    size_t weight_context_bytes,
    assets::TensorStorageType storage_type) {
    const auto & source = *assets.model_weights;
    const auto & config = assets.config;
    FishDualARWeights weights;
    weights.store = std::make_shared<core::BackendWeightStore>(
        backend,
        backend_type,
        "fish_audio.ar.weights",
        weight_context_bytes);
    weights.text_embedding_host = source.require_tensor(
        "embeddings.weight",
        assets::TensorStorageType::Native,
        {config.text.vocab_size, config.text.dim});
    weights.codebook_embedding_host = source.require_tensor(
        "codebook_embeddings.weight",
        assets::TensorStorageType::Native,
        {config.fast.vocab_size * config.fast.num_codebooks, config.text.dim});
    weights.fast_embedding_host = source.require_tensor(
        "fast_embeddings.weight",
        assets::TensorStorageType::Native,
        {config.fast.vocab_size, config.fast.dim});
    weights.text_embedding = weights.store->load_tensor(
        source,
        "embeddings.weight",
        storage_type,
        {config.text.vocab_size, config.text.dim});
    weights.slow_layers.reserve(static_cast<size_t>(config.text.n_layer));
    for (int64_t i = 0; i < config.text.n_layer; ++i) {
        weights.slow_layers.push_back(load_layer(
            *weights.store,
            source,
            "layers." + std::to_string(i),
            config.text.dim,
            config.text.n_head,
            config.text.n_local_heads,
            config.text.head_dim,
            config.text.intermediate_size,
            config.text.attention_qk_norm,
            storage_type));
    }
    weights.slow_norm = source.require_f32_tensor("norm.weight", {config.text.dim});
    weights.fast_layers.reserve(static_cast<size_t>(config.fast.n_layer));
    for (int64_t i = 0; i < config.fast.n_layer; ++i) {
        weights.fast_layers.push_back(load_layer(
            *weights.store,
            source,
            "fast_layers." + std::to_string(i),
            config.fast.dim,
            config.fast.n_head,
            config.fast.n_local_heads,
            config.fast.head_dim,
            config.fast.intermediate_size,
            config.fast.attention_qk_norm,
            storage_type));
    }
    weights.fast_norm = source.require_f32_tensor("fast_norm.weight", {config.fast.dim});
    weights.fast_output = weights.store->load_tensor(
        source,
        "fast_output.weight",
        storage_type,
        {config.fast.vocab_size, config.fast.dim});
    weights.store->upload();
    return weights;
}

struct SampleState {
    uint64_t seed = 0;
    uint64_t call_index = 0;
    std::mt19937 rng;
    std::vector<int32_t> previous_main;
};

SampleDistribution logits_to_distribution(
    const std::vector<float> & logits,
    float temperature,
    float top_p,
    int top_k) {
    if (logits.empty()) {
        throw std::runtime_error("Fish Audio sampling requires non-empty logits");
    }
    std::vector<int32_t> order;
    order.reserve(logits.size());
    float max_logit = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < logits.size(); ++i) {
        const float logit = logits[i];
        if (!std::isfinite(logit)) {
            continue;
        }
        order.push_back(static_cast<int32_t>(i));
        max_logit = std::max(max_logit, logit);
    }
    double denom = 0.0;
    for (const int32_t index : order) {
        denom += std::exp(logits[static_cast<size_t>(index)] - max_logit);
    }
    if (denom <= 0.0) {
        throw std::runtime_error("Fish Audio sampling logits produced zero probability mass");
    }
    const size_t candidate_count = std::min(order.size(), static_cast<size_t>(std::max(top_k, 1)));
    const auto by_logit_desc = [&](int32_t lhs, int32_t rhs) {
        return logits[static_cast<size_t>(lhs)] > logits[static_cast<size_t>(rhs)];
    };
    if (candidate_count < order.size()) {
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(candidate_count), order.end(), by_logit_desc);
        order.resize(candidate_count);
    } else {
        std::sort(order.begin(), order.end(), by_logit_desc);
    }
    double cumulative = 0.0;
    std::vector<SampleCandidate> kept;
    kept.reserve(candidate_count);
    for (size_t i = 0; i < order.size(); ++i) {
        const int32_t index = order[i];
        const float logit = logits[static_cast<size_t>(index)];
        const float prob = static_cast<float>(std::exp(logit - max_logit) / denom);
        cumulative += prob;
        const bool remove = cumulative > static_cast<double>(top_p) && i != 0;
        if (!remove) {
            kept.push_back({index, 0.0F});
        }
    }
    float filtered_max = -std::numeric_limits<float>::infinity();
    const float temperature_scale = std::max(temperature, 1.0e-5F);
    for (const auto & candidate : kept) {
        filtered_max = std::max(filtered_max, logits[static_cast<size_t>(candidate.index)] / temperature_scale);
    }
    double filtered_denom = 0.0;
    for (auto & candidate : kept) {
        candidate.probability =
            std::exp(logits[static_cast<size_t>(candidate.index)] / temperature_scale - filtered_max);
        filtered_denom += candidate.probability;
    }
    if (filtered_denom <= 0.0) {
        throw std::runtime_error("Fish Audio sampling filter produced zero probability mass");
    }
    for (auto & candidate : kept) {
        candidate.probability = static_cast<float>(static_cast<double>(candidate.probability) / filtered_denom);
    }
    return {logits.size(), std::move(kept)};
}

int32_t sample_from_distribution(
    const SampleDistribution & distribution,
    SampleState & state,
    const sampling::TorchCudaSamplingPolicy & policy) {
    const uint64_t call_index = state.call_index++;
    if (!policy.cuda_fast_path) {
        std::vector<double> weights;
        weights.reserve(distribution.candidates.size());
        for (const auto & candidate : distribution.candidates) {
            weights.push_back(static_cast<double>(std::max(candidate.probability, 0.0F)));
        }
        std::discrete_distribution<size_t> sampler(weights.begin(), weights.end());
        return distribution.candidates[sampler(state.rng)].index;
    }
    int32_t best = 0;
    double best_score = -std::numeric_limits<double>::infinity();
    for (const auto & candidate : distribution.candidates) {
        if (!(candidate.probability > 0.0F)) {
            continue;
        }
        const float exponential = sampling::torch_cuda_tensor_iterator_exponential_element(
            state.seed,
            static_cast<uint64_t>(distribution.source_size),
            static_cast<uint64_t>(candidate.index),
            call_index,
            policy.multiprocessor_count,
            policy.max_threads_per_multiprocessor);
        const float uniform = std::exp(-exponential);
        const float uniform_bf16 = ggml_bf16_to_fp32(ggml_fp32_to_bf16(uniform));
        const float exponential_bf16 = ggml_bf16_to_fp32(ggml_fp32_to_bf16(-std::log(uniform_bf16)));
        const double score = static_cast<double>(candidate.probability) / static_cast<double>(exponential_bf16);
        if (score > best_score) {
            best_score = score;
            best = candidate.index;
        }
    }
    return best;
}

int32_t sample_from_logits(
    const std::vector<float> & logits,
    float temperature,
    float top_p,
    int top_k,
    SampleState & state,
    const sampling::TorchCudaSamplingPolicy & policy) {
    const auto distribution = logits_to_distribution(logits, temperature, top_p, top_k);
    return sample_from_distribution(distribution, state, policy);
}

#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
int32_t sample_from_hip_topk(
    const detail::HipFastTopKResult & result,
    size_t source_size,
    float temperature,
    float top_p,
    SampleState & state,
    const sampling::TorchCudaSamplingPolicy & policy) {
    if (result.count <= 0 || !(result.denom > 0.0)) {
        throw std::runtime_error("HIP Fish fast sampler produced an invalid distribution");
    }

    double cumulative = 0.0;
    int32_t kept_count = 0;
    for (int32_t i = 0; i < result.count; ++i) {
        const float probability = static_cast<float>(std::exp(result.logits[i] - result.max_logit) / result.denom);
        cumulative += probability;
        if (cumulative > static_cast<double>(top_p) && i != 0) {
            break;
        }
        ++kept_count;
    }

    const float temperature_scale = std::max(temperature, 1.0e-5F);
    float filtered_max = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < kept_count; ++i) {
        filtered_max = std::max(filtered_max, result.logits[i] / temperature_scale);
    }
    std::vector<SampleCandidate> candidates;
    candidates.reserve(static_cast<size_t>(kept_count));
    double filtered_denom = 0.0;
    for (int32_t i = 0; i < kept_count; ++i) {
        const float weight = std::exp(result.logits[i] / temperature_scale - filtered_max);
        candidates.push_back({result.indices[i], weight});
        filtered_denom += weight;
    }
    if (!(filtered_denom > 0.0)) {
        throw std::runtime_error("HIP Fish fast sampler produced zero filtered probability mass");
    }
    for (auto & candidate : candidates) {
        candidate.probability = static_cast<float>(static_cast<double>(candidate.probability) / filtered_denom);
    }

    const SampleDistribution distribution{source_size, std::move(candidates)};
    return sample_from_distribution(distribution, state, policy);
}
#endif

std::vector<float> apply_semantic_bias(
    const FishAudioConfig & config,
    int32_t im_end_id,
    const std::vector<float> & logits) {
    std::vector<float> out(logits.size(), -std::numeric_limits<float>::infinity());
    const int64_t begin = std::max<int64_t>(0, config.semantic_start_token_id);
    const int64_t end = std::min<int64_t>(static_cast<int64_t>(logits.size()) - 1, config.semantic_end_token_id);
    for (int64_t i = begin; i <= end; ++i) {
        out[static_cast<size_t>(i)] = logits[static_cast<size_t>(i)];
    }
    if (im_end_id >= 0 && static_cast<size_t>(im_end_id) < logits.size()) {
        out[static_cast<size_t>(im_end_id)] = logits[static_cast<size_t>(im_end_id)];
    }
    return out;
}

core::TensorValue make_fish_causal_mask(
    core::ModuleBuildContext &,
    core::ConstantTensorCache & constants,
    int64_t steps,
    int64_t prefix_steps = 0) {
    if (prefix_steps > 0) {
        auto values = modules::causal_suffix_mask_values(1, steps, prefix_steps);
        return constants.make_tensor(
            core::TensorShape::from_dims({1, 1, steps, prefix_steps + steps}),
            GGML_TYPE_F16,
            values.data(),
            values.size() * sizeof(ggml_fp16_t));
    }
    auto values = modules::causal_prefill_mask_values(1, steps);
    return constants.make_tensor(
        core::TensorShape::from_dims({1, 1, steps, steps}),
        GGML_TYPE_F16,
        values.data(),
        values.size() * sizeof(ggml_fp16_t));
}

struct FishCausalDecoderOutputs {
    core::TensorValue hidden;
    core::TensorValue logits;
    modules::DecoderStackState state;
};

FishCausalDecoderOutputs build_fish_causal_decoder(
    core::ModuleBuildContext & ctx,
    core::ConstantTensorCache & constants,
    const core::TensorValue & input,
    const core::TensorValue & positions,
    const modules::CausalDecoderWeights & weights,
    const modules::CausalDecoderConfig & config,
    bool norm_fastlayer_input,
    const std::vector<core::TensorValue> * prefix_keys = nullptr,
    const std::vector<core::TensorValue> * prefix_values = nullptr,
    int64_t prefix_steps = 0,
    const core::TensorValue * mask_override = nullptr,
    const core::TensorValue * last_rows = nullptr) {
    auto mask = mask_override != nullptr ? *mask_override
                                         : make_fish_causal_mask(ctx, constants, input.shape.dims[1], prefix_steps);
    auto x = input;
    modules::DecoderStackState state;
    state.layers.reserve(weights.stack.layers.size());
    auto layer_config = modules::decoder_layer_config_from_stack(config.stack);
    if (prefix_steps > 0) {
        layer_config.runtime.attention.prefix_mode = modules::DecoderPrefixAttentionMode::FlashWithPrefix;
    }
    const modules::DecoderLayerModule layer_module(layer_config);
    for (size_t layer_index = 0; layer_index < weights.stack.layers.size(); ++layer_index) {
        const auto & layer = weights.stack.layers[layer_index];
        const std::optional<core::TensorValue> p_key =
            (prefix_steps > 0 && prefix_keys != nullptr) ? std::optional<core::TensorValue>((*prefix_keys)[layer_index]) : std::nullopt;
        const std::optional<core::TensorValue> p_val =
            (prefix_steps > 0 && prefix_values != nullptr) ? std::optional<core::TensorValue>((*prefix_values)[layer_index]) : std::nullopt;
        auto out = layer_module.build(ctx, x, positions, layer, p_key, p_val, mask);
        x = out.output;
        auto state_key = core::wrap_tensor(ggml_dup(ctx.ggml, out.key.tensor), out.key.shape, out.key.type);
        auto state_value = core::wrap_tensor(ggml_dup(ctx.ggml, out.value.tensor), out.value.shape, out.value.type);
        state.layers.push_back({state_key, state_value});
    }
    auto hidden_sequence = modules::RMSNormModule({config.stack.hidden_size, config.stack.rms_norm_eps, true, false})
                               .build(ctx, x, weights.final_norm);
    const int64_t steps = hidden_sequence.shape.dims[1];
    auto fast_hidden_source = norm_fastlayer_input ? hidden_sequence : x;
    // The last row, or (last_rows, I32 [n]) the given rows: a group prefill reads one row per prompt.
    const auto pick_rows = [&](const core::TensorValue & sequence) {
        if (last_rows == nullptr) {
            return modules::SliceModule({1, steps - 1, 1}).build(ctx, sequence);
        }
        const int64_t n = last_rows->tensor->ne[0];
        return core::wrap_tensor(
            ggml_get_rows(ctx.ggml, sequence.tensor, last_rows->tensor),
            core::TensorShape::from_dims({1, n, sequence.shape.dims[2]}),
            GGML_TYPE_F32);
    };
    auto hidden = pick_rows(fast_hidden_source);
    auto logits = modules::LinearModule({config.stack.hidden_size, config.logits_size, false, config.lm_head_precision})
                      .build(ctx, pick_rows(hidden_sequence), weights.lm_head);
    auto hidden_out = core::wrap_tensor(ggml_dup(ctx.ggml, hidden.tensor), hidden.shape, hidden.type);
    auto logits_out = core::wrap_tensor(ggml_dup(ctx.ggml, logits.tensor), logits.shape, logits.type);
    return {hidden_out, logits_out, std::move(state)};
}

// The lm_head rows the slow-step sampler can pick (the semantic range and im_end), as {begin, rows}; the whole
// vocabulary when that range is not a small part of it.
std::pair<int64_t, int64_t> semantic_lm_rows(const FishAudioConfig & full) {
    const int64_t vocab = full.text.vocab_size;
    const int64_t begin = std::min(full.semantic_start_token_id, full.im_end_token_id);
    const int64_t end = std::max(full.semantic_end_token_id, full.im_end_token_id);
    // Only worth it when the range is a small part of the vocabulary.
    if (begin >= 0 && end < vocab && (end - begin + 1) * 4 < vocab) {
        return {begin, end - begin + 1};
    }
    return {0, vocab};
}

// lm_rows > 0: project onto rows [lm_row_begin, lm_row_begin + lm_rows) of the lm_head only. Each
// output row of a matrix-vector product is computed on its own, so the logits in that range are the
// same values the full projection gives; the slow step's sampler never looks outside it.
core::TensorValue build_fish_lm_head(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & hidden,
    const modules::CausalDecoderWeights & weights,
    const modules::CausalDecoderConfig & config,
    int64_t lm_row_begin,
    int64_t lm_rows) {
    auto lm_head = weights.lm_head;
    int64_t out_rows = config.logits_size;
    if (lm_rows > 0 && lm_rows < config.logits_size && !config.use_lm_head_bias) {
        ggml_tensor * w = weights.lm_head.weight.tensor;
        ggml_tensor * rows = ggml_view_2d(ctx.ggml, w, w->ne[0], lm_rows, w->nb[1],
                                          static_cast<size_t>(lm_row_begin) * w->nb[1]);
        lm_head.weight = core::wrap_tensor(
            rows, core::TensorShape::from_dims({lm_rows, config.stack.hidden_size}), weights.lm_head.weight.type);
        out_rows = lm_rows;
    }
    return modules::LinearModule({
                                     config.stack.hidden_size,
                                     out_rows,
                                     config.use_lm_head_bias,
                                     config.lm_head_precision,
                                 })
        .build(ctx, hidden, lm_head);
}

struct FishStaticDecoderOutputs {
    core::TensorValue hidden;
    core::TensorValue logits;
    runtime::TransformerKVCache cache;
};

FishStaticDecoderOutputs build_fish_static_decoder(
    core::ModuleBuildContext & ctx,
    ggml_cgraph * graph,
    const core::TensorValue & input,
    const core::TensorValue & positions,
    const modules::CausalDecoderWeights & weights,
    const modules::CausalDecoderConfig & config,
    int64_t cache_steps,
    const core::TensorValue & attention_mask,
    const core::TensorValue & cache_slot,
    std::vector<core::TensorValue> cache_keys,
    std::vector<core::TensorValue> cache_values,
    bool norm_fastlayer_input,
    int64_t lm_row_begin = 0,
    int64_t lm_rows = -1) {
    if (cache_keys.size() != weights.stack.layers.size() || cache_values.size() != weights.stack.layers.size()) {
        throw std::runtime_error("Fish Audio static decoder cache layer count mismatch");
    }
    const int64_t step_elems = config.stack.num_key_value_heads * config.stack.head_dim;
    auto x = input;
    const auto layer_config = modules::decoder_layer_config_from_stack(config.stack);
    const modules::DecoderLayerModule layer_module(layer_config);
    for (size_t layer_index = 0; layer_index < weights.stack.layers.size(); ++layer_index) {
        auto out = layer_module.build_with_static_cache_tail(
            ctx,
            graph,
            x,
            positions,
            weights.stack.layers[layer_index],
            cache_keys[layer_index],
            cache_values[layer_index],
            cache_slot,
            attention_mask);
        x = out.output;
    }
    auto hidden = modules::RMSNormModule({config.stack.hidden_size, config.stack.rms_norm_eps, true, false})
                      .build(ctx, x, weights.final_norm);
    const auto logits = build_fish_lm_head(ctx, hidden, weights, config, lm_row_begin, lm_rows);
    auto fast_hidden = norm_fastlayer_input ? hidden : x;
    runtime::TransformerKVCacheOptions cache_options;
    cache_options.lazy_import_scratch = true;
    cache_options.allow_bf16_storage = !cache_keys.empty() && cache_keys.front().type == GGML_TYPE_BF16;
    cache_options.allow_f16_storage = !cache_keys.empty() && cache_keys.front().type == GGML_TYPE_F16;
    return {
        fast_hidden,
        logits,
        runtime::TransformerKVCache(
            cache_steps,
            step_elems,
            std::move(cache_keys),
            std::move(cache_values),
            cache_options),
    };
}

struct FishBatchedDecoderOutputs {
    core::TensorValue hidden;
    core::TensorValue logits;
};

// The prompt prefix every lane of a batch shares (the voice reference), once for all lanes, in the layouts
// modules::DecoderBatchedSharedPrefixLayer wants; built from the PrefixKVCache. Each lane's cache then starts with
// `group` rows that stand for it instead of a copy of the prefix (fish_audio.shared_prefix).
struct FishSharedPrefixKV {
    uint64_t source_generation = 0;  // the PrefixKVCache it was built from
    int64_t prefix_steps = 0;
    int64_t group = 0;               // query heads per KV head: rows each lane keeps for the prefix
    std::unique_ptr<ggml_context, GgmlContextDeleter> ctx;
    ggml_backend_buffer_ptr buffer;
    std::vector<core::TensorValue> keys;      // per layer, ggml ne [head_dim, prefix_steps, kv_heads] F16
    std::vector<core::TensorValue> values_t;  // per layer, ggml ne [prefix_steps, head_dim, kv_heads] F16
    core::TensorValue row_select;             // ggml ne [group, 1, heads, 1] F32
    core::TensorValue row_index;              // ggml ne [group] I32: 0 .. group - 1
};

// The static decoder over [batch, 1, hidden] inputs, one KV lane per sequence ([batch, steps, heads, head_dim]
// caches): the framework's batched decoder stack (DecoderHiddenModule::build_static_cache_tail_batched, per-lane
// positions or one shared position, flattened per-lane cache slots and a [batch, 1, 1, steps] mask), then the same
// lm_head projection as the single-sequence graph.
FishBatchedDecoderOutputs build_fish_static_decoder_batched(
    core::ModuleBuildContext & ctx,
    ggml_cgraph * graph,
    const core::TensorValue & input,
    const core::TensorValue & positions,
    const modules::CausalDecoderWeights & weights,
    const modules::CausalDecoderConfig & config,
    const core::TensorValue & attention_mask,
    const core::TensorValue & cache_slot,
    const runtime::TransformerBatchedKVCache & cache,
    bool norm_fastlayer_input,
    int64_t lm_row_begin = 0,
    int64_t lm_rows = -1,
    const FishSharedPrefixKV * shared_prefix = nullptr) {
    if (shared_prefix != nullptr) {
        // The same stack as DecoderHiddenModule::build_static_cache_tail_batched, with the shared prefix attended
        // in every layer. The [batch, 1, 1, steps] mask becomes a per-head mask once per step; each layer writes
        // its prefix rows into it (see modules::DecoderBatchedSharedPrefixLayer).
        const int64_t batch = input.shape.dims[0];
        const int64_t heads = config.stack.num_attention_heads;
        const int64_t steps = attention_mask.tensor->ne[0];
        if (shared_prefix->keys.size() != weights.stack.layers.size() ||
            shared_prefix->values_t.size() != weights.stack.layers.size()) {
            throw std::runtime_error("Fish Audio shared prefix layer count mismatch");
        }
        core::TensorValue head_mask = core::wrap_tensor(
            ggml_repeat_4d(ctx.ggml, attention_mask.tensor, steps, 1, heads, batch),
            core::TensorShape::from_dims({batch, heads, 1, steps}),
            GGML_TYPE_F16);
        const int64_t group = shared_prefix->group;
        const core::TensorValue row_select = core::wrap_tensor(
            ggml_repeat_4d(ctx.ggml, shared_prefix->row_select.tensor, group, 1, heads, batch),
            core::TensorShape::from_dims({batch, heads, 1, group}),
            GGML_TYPE_F32);
        const modules::DecoderLayerModule layer_module(modules::decoder_layer_config_from_stack(config.stack));
        auto x = input;
        for (size_t layer = 0; layer < weights.stack.layers.size(); ++layer) {
            modules::DecoderBatchedSharedPrefixLayer layer_prefix{
                shared_prefix->keys[layer],
                shared_prefix->values_t[layer],
                row_select,
                shared_prefix->row_index,
                &head_mask,
            };
            auto out = layer_module.build_with_static_cache_tail_batched(
                ctx, graph, x, positions, weights.stack.layers[layer], cache.key_tensor(layer),
                cache.value_tensor(layer), cache_slot, attention_mask, &layer_prefix);
            x = out.output;
        }
        auto hidden = modules::RMSNormModule({config.stack.hidden_size, config.stack.rms_norm_eps, true, false, false,
                                              false, config.stack.activation_cast.norm_intermediate_type})
                          .build(ctx, x, weights.final_norm);
        auto logits = build_fish_lm_head(ctx, hidden, weights, config, lm_row_begin, lm_rows);
        return {norm_fastlayer_input ? hidden : x, logits};
    }
    modules::DecoderHiddenConfig hidden_config;
    hidden_config.stack = config.stack;
    hidden_config.static_cache_type = cache.key_tensor(0).type;
    modules::DecoderHiddenWeights hidden_weights{weights.stack, weights.final_norm};
    runtime::TransformerKVCacheOptions cache_options;
    cache_options.lazy_import_scratch = true;  // the returned cache object is not used: no host scratch
    auto out = modules::DecoderHiddenModule(hidden_config).build_static_cache_tail_batched(
        ctx, graph, input, positions, hidden_weights, cache.cache_steps(), attention_mask, cache_slot, &cache,
        cache_options);
    auto logits = build_fish_lm_head(ctx, out.hidden, weights, config, lm_row_begin, lm_rows);
    return {norm_fastlayer_input ? out.hidden : out.sequence, logits};
}

}  // namespace

class FishDualARWeightsRuntime {
public:
    FishDualARWeightsRuntime(
        std::shared_ptr<const FishAudioAssets> assets,
        core::BackendConfig backend_config,
        int threads,
        size_t graph_arena_bytes,
        size_t weight_context_bytes,
        assets::TensorStorageType weight_storage_type)
        : assets_(std::move(assets)),
          threads_(threads),
          graph_arena_bytes_(graph_arena_bytes) {
        if (assets_ == nullptr) {
            throw std::runtime_error("Fish Audio AR weights runtime requires assets");
        }
        backend_config.threads = threads_;
        backend_ = core::init_backend(backend_config);
        backend_type_ = core::backend_type(backend_);
        weights_ = std::make_shared<FishDualARWeights>(
            load_ar_weights(*assets_, backend_, backend_type_, weight_context_bytes, weight_storage_type));
        slow_step_constants_ = std::make_unique<core::ConstantTensorCache>(
            backend_,
            threads_,
            "fish_audio.ar.step.constants",
            256ull * 1024ull * 1024ull);
        fast_constants_ = std::make_unique<core::ConstantTensorCache>(
            backend_,
            threads_,
            "fish_audio.ar.fast.constants",
            256ull * 1024ull * 1024ull);
    }

    ~FishDualARWeightsRuntime() {
        fast_constants_.reset();
        slow_step_constants_.reset();
        weights_.reset();
        if (backend_ != nullptr) {
            ggml_backend_free(backend_);
        }
    }

    FishDualARWeightsRuntime(const FishDualARWeightsRuntime &) = delete;
    FishDualARWeightsRuntime & operator=(const FishDualARWeightsRuntime &) = delete;

    const FishAudioAssets & assets() const noexcept {
        return *assets_;
    }

    const FishDualARWeights & weights() const noexcept {
        return *weights_;
    }

    int threads() const noexcept {
        return threads_;
    }

    size_t graph_arena_bytes() const noexcept {
        return graph_arena_bytes_;
    }

    ggml_backend_t backend() const noexcept {
        return backend_;
    }

    core::BackendType backend_type() const noexcept {
        return backend_type_;
    }

    core::ConstantTensorCache & slow_step_constants() const noexcept {
        return *slow_step_constants_;
    }

    core::ConstantTensorCache & fast_constants() const noexcept {
        return *fast_constants_;
    }

private:
    std::shared_ptr<const FishAudioAssets> assets_;
    std::shared_ptr<const FishDualARWeights> weights_;
    int threads_ = 1;
    size_t graph_arena_bytes_ = 0;
    ggml_backend_t backend_ = nullptr;
    core::BackendType backend_type_ = core::BackendType::Cpu;
    std::unique_ptr<core::ConstantTensorCache> slow_step_constants_;
    std::unique_ptr<core::ConstantTensorCache> fast_constants_;
};

class FishAudioDualARRuntime::Impl {
public:
    Impl(
        std::shared_ptr<const FishAudioAssets> assets,
        core::BackendConfig backend_config,
        int threads,
        size_t graph_arena_bytes,
        size_t weight_context_bytes,
        assets::TensorStorageType weight_storage_type)
        : runtime_(std::make_shared<FishDualARWeightsRuntime>(
              std::move(assets),
              backend_config,
              threads,
              graph_arena_bytes,
              weight_context_bytes,
              weight_storage_type)),
          sampling_policy_(sampling::resolve_torch_cuda_sampling_policy(
              runtime_->backend_type(),
              backend_config.device,
              "fish_audio.ar.cuda_sampling_policy",
              "Fish Audio",
              sampling::TorchCudaSamplingPolicyFailureMode::FallbackToDefault)) {}

    ~Impl() {
#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
        batch_step_graph_.reset();
        batch_fast_graph_.reset();
#endif
        prefill_graph_.reset();
        shared_prefix_.reset();
        prefix_cache_.reset();
        step_graph_.reset();
        fast_graph_.reset();
        runtime_.reset();
    }

    engine::codecs::FishDacCodes generate(
        const FishAudioPrompt & prompt,
        const FishAudioGenerationOptions & options,
        const std::function<void(const std::vector<int32_t> &)> & on_frame) {
        FishARProfile profile;
        const auto & assets = runtime_->assets();
        const auto & weights = runtime_->weights();
        if (prompt.codebook_rows != assets.config.fast.num_codebooks + 1 ||
            static_cast<int64_t>(prompt.matrix.size()) != prompt.codebook_rows * prompt.steps) {
            throw std::runtime_error("Fish Audio AR prompt shape mismatch");
        }
        const int64_t max_new_tokens = std::min(options.max_new_tokens, assets.config.text.max_seq_len - prompt.steps);
        if (max_new_tokens <= 0) {
            throw std::runtime_error("Fish Audio prompt leaves no room for generated tokens");
        }
        // Prefill writes into the reusable step KV cache; rebuild the copy graph for each request.
        prefill_graph_.reset();
        ensure_fast_graph(profile);
        ensure_step_graph(prompt.steps + max_new_tokens, profile, semantic_head_enabled());
        ensure_prefill_graph(prompt.steps, profile);
        SampleState sample;
        sample.seed = options.seed;
        sample.rng.seed(options.seed);
        sample.previous_main.assign(static_cast<size_t>(kRasWindow), 0);
        auto timing_start = Clock::now();
        auto embeddings = build_slow_embeddings(assets.config, weights, prompt.matrix.data(), prompt.steps);
        profile.slow_embedding_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
        auto prefill = prefill_graph_->run(embeddings, profile);
        std::vector<int32_t> generated_frame_major;
        generated_frame_major.reserve(static_cast<size_t>(max_new_tokens * assets.config.fast.num_codebooks));
        auto frame = sample_frame(prefill.forward.logits, prefill.forward.hidden, options, sample, false, profile);
        if (frame.front() == im_end_id()) {
            log_profile(profile);
            return engine::codecs::FishDacCodes{{}, assets.config.fast.num_codebooks, 0};
        }
        append_frame(generated_frame_major, frame);
        ++profile.generated_frames;
        step_graph_->finish_prefill(prompt.steps);
        bool ended_by_im_end = false;
        for (int64_t step = 1; step < max_new_tokens; ++step) {
            timing_start = Clock::now();
            const auto input = build_slow_embedding_for_frame(assets.config, weights, frame);
            profile.slow_embedding_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
            auto step_out = step_graph_->run(input, profile, fast_graph_->has_device_sampler());
#else
            auto step_out = step_graph_->run(input, profile);
#endif
            // The last frame is discarded on a length-limited generation.
            // Only publish it once a subsequent decoding step has started.
            if (on_frame) on_frame(std::vector<int32_t>(frame.begin() + 1, frame.end()));
            frame = sample_frame(step_out.logits, step_out.hidden, options, sample, true, profile);
            if (frame.front() == im_end_id()) {
                ended_by_im_end = true;
                break;
            }
            append_frame(generated_frame_major, frame);
            ++profile.generated_frames;
        }
        if (!ended_by_im_end && !generated_frame_major.empty()) {
            generated_frame_major.resize(generated_frame_major.size() - static_cast<size_t>(assets.config.fast.num_codebooks));
            --profile.generated_frames;
        }
        auto out = codes_from_frames(generated_frame_major);
        log_profile(profile);
        return out;
    }

    bool supports_batch(const FishAudioGenerationOptions & options) const {
#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
        return device_fast_path_backend(runtime_->backend_type()) &&
            options.top_k > 0 && options.top_k <= detail::kHipFastSamplerMaxTopK;
#else
        (void) options;
        return false;
#endif
    }

    void set_max_batch(int64_t max_batch) {
        max_batch_ = std::clamp<int64_t>(max_batch, 2, FishAudioDualARRuntime::kMaxBatch);
    }

    int64_t max_batch() const noexcept { return max_batch_; }

    void set_kv_cache_type(ggml_type type) {
        kv_cache_type_ = (type == GGML_TYPE_Q8_0) ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    }

    void set_shared_prefix(bool enabled) {
        shared_prefix_enabled_ = enabled;
    }

    void set_group_prefill(bool enabled) {
        group_prefill_enabled_ = enabled;
    }

    // Continuous native batching: up to `max_batch_` simultaneous GPU lanes (power-of-two CUDA graph buckets).
    // Any number of prompts >= 2 can be supplied; as soon as a lane retires (im_end or max_new_tokens), it emits its
    // codes via on_done(req_idx, codes) and immediately prefills the next queued prompt into that lane (reusing the
    // shared prefix KV cache) so GPU slots stay saturated with zero tail waste between requests.
    std::vector<engine::codecs::FishDacCodes> generate_batch(
        const std::vector<FishAudioPrompt> & prompts,
        const std::vector<FishAudioGenerationOptions> & options,
        const std::function<void(size_t, const engine::codecs::FishDacCodes &)> & on_done) {
#ifndef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
        (void) prompts;
        (void) options;
        (void) on_done;
        throw std::runtime_error("Fish Audio native batching needs the CUDA or HIP fast-AR sampler");
#else
        const auto & assets = runtime_->assets();
        const auto & config = assets.config;
        const auto & weights = runtime_->weights();
        const size_t total = prompts.size();
        if (total < 2 || options.size() != total) {
            throw std::runtime_error("Fish Audio batched generation takes at least 2 prompts, one options entry each");
        }
        FishARProfile profile;
        const int64_t slot_limit = std::clamp<int64_t>(max_batch_, 2, FishAudioDualARRuntime::kMaxBatch);
        const int64_t target_lanes = std::min<int64_t>(static_cast<int64_t>(total), slot_limit);
        int64_t batch = 2;
        if (static_cast<int64_t>(total) >= slot_limit) {
            batch = slot_limit;
        } else {
            while (batch < target_lanes && batch < slot_limit) {
                batch *= 2;
            }
            batch = std::min(batch, slot_limit);
        }
        const size_t num_slots = static_cast<size_t>(std::min<int64_t>(batch, static_cast<int64_t>(total)));

        std::vector<int64_t> max_new_tokens(total, 0);
        for (size_t i = 0; i < total; ++i) {
            const auto & prompt = prompts[i];
            if (!supports_batch(options[i])) {
                throw std::runtime_error("Fish Audio batched generation needs the device fast-AR sampler and top_k <= 256");
            }
            if (prompt.codebook_rows != config.fast.num_codebooks + 1 ||
                static_cast<int64_t>(prompt.matrix.size()) != prompt.codebook_rows * prompt.steps) {
                throw std::runtime_error("Fish Audio AR prompt shape mismatch");
            }
            max_new_tokens[i] = std::min(options[i].max_new_tokens, config.text.max_seq_len - prompt.steps);
            if (max_new_tokens[i] <= 0) {
                throw std::runtime_error("Fish Audio prompt leaves no room for generated tokens");
            }
        }

        // Share KV prefill across lanes (and across batches) for any common prompt prefix (e.g. voice reference).
        // With fish_audio.shared_prefix the lanes do not hold a copy of it either (see FishSharedPrefixKV).
        const int64_t shared_prefix = common_prefix_steps(prompts);
        const PrefixKVCache * active_prefix = nullptr;
        if (shared_prefix >= 16) {
            active_prefix = ensure_prefix_cache(prompts[0], shared_prefix, profile);
        }
        const FishSharedPrefixKV * shared_kv = nullptr;
        if (active_prefix != nullptr && shared_prefix_enabled_ &&
            core::uses_ggml_cuda_or_hip_backend(runtime_->backend_type())) {
            shared_kv = ensure_shared_prefix(*active_prefix, profile);
        }
        // Rows of a prompt not held in its lane, and rows a lane keeps before its own.
        const int64_t lane_skip = shared_kv != nullptr ? shared_kv->prefix_steps : 0;
        const int64_t lane_lead = shared_kv != nullptr ? shared_kv->group : 0;
        // Group prefill needs every prompt's rows after the prefix (a lane without a copy of it, or no prefix).
        const bool group_prefill = group_prefill_enabled_ && (shared_kv != nullptr || active_prefix == nullptr);
        int64_t capacity = 0;
        for (size_t i = 0; i < total; ++i) {
            capacity = std::max(capacity, prompts[i].steps - lane_skip + lane_lead + max_new_tokens[i]);
            if (group_prefill) {  // room for the padding rows written after the last prompt of a group
                capacity = std::max(capacity, prompts[i].steps - lane_skip + lane_lead + GroupPrefillGraph::kRowAlign);
            }
        }
        // Pad the attention extent to the CUDA flash-attention KQ stride (256): ggml only picks the vector kernel
        // (reads a Q8_0 cache directly) and the GQA-packed MMA kernel when K->ne[1] % 256 == 0. Otherwise every
        // step falls back to MMA_F16 without GQA packing and, for a Q8_0 cache, converts all of K and V to F16
        // in every layer. The extra rows stay masked.
        constexpr int64_t kAttentionStepAlign = 256;
        capacity = (capacity + kAttentionStepAlign - 1) / kAttentionStepAlign * kAttentionStepAlign;
        ensure_batch_graphs(batch, capacity, shared_kv, profile);
        auto & step = *batch_step_graph_;
        step.reset();
        for (int64_t lane = static_cast<int64_t>(num_slots); lane < batch; ++lane) {
            step.set_lane_prefilled(lane, 0);
        }

        // One allocator for every lane prefill of this batch: its buffer is reused, so a refill does not
        // cudaMalloc/cudaFree (which would wait for the codec worker's decode, see generate_batch_overlapped).
        ggml_gallocr_ptr prefill_allocator(ggml_gallocr_new(ggml_backend_get_default_buffer_type(runtime_->backend())));
        if (prefill_allocator == nullptr) {
            throw std::runtime_error("failed to create Fish Audio AR batch prefill allocator");
        }
        // And one constant cache: the slow norms are uploaded by the first prefill and reused by the rest.
        core::ConstantTensorCache prefill_constants(
            runtime_->backend(), runtime_->threads(), "fish_audio.ar.batch_prefill.constants", 256ull * 1024ull * 1024ull);

        std::vector<BatchLane> state(num_slots);
        std::vector<size_t> slot_req(num_slots, 0);
        std::vector<FishAudioGenerationOptions> slot_options(num_slots);
        std::vector<std::vector<float>> slow_logits(num_slots);
        std::vector<float> prefill_hidden(static_cast<size_t>(batch * config.text.dim), 0.0F);
        std::vector<engine::codecs::FishDacCodes> results(total);
        size_t next_req = 0;
        size_t remaining = 0;

        const auto retire = [&](size_t lane, bool drop_last) {
            auto & lane_state = state[lane];
            lane_state.active = false;
            --remaining;
            if (drop_last && !lane_state.generated.empty()) {
                lane_state.generated.resize(lane_state.generated.size() - static_cast<size_t>(config.fast.num_codebooks));
                --profile.generated_frames;
            }
            const size_t req_idx = slot_req[lane];
            results[req_idx] = codes_from_frames(lane_state.generated);
            if (on_done) on_done(req_idx, results[req_idx]);
        };

        const auto keep_frames = [&](const std::vector<bool> * subset) {
            for (size_t lane = 0; lane < num_slots; ++lane) {
                if (subset != nullptr && !(*subset)[lane]) {
                    continue;
                }
                auto & lane_state = state[lane];
                if (!lane_state.active) {
                    continue;
                }
                ++lane_state.frames;
                if (lane_state.frame.front() == im_end_id()) {
                    retire(lane, false);
                    continue;
                }
                append_frame(lane_state.generated, lane_state.frame);
                ++profile.generated_frames;
            }
        };

        // Group prefill graphs by row count, all in prefill_allocator's buffer (one runs at a time). Declared after
        // the allocator, so they are freed before it.
        std::map<int64_t, std::unique_ptr<GroupPrefillGraph>> group_graphs;
        size_t group_buffer_size = 0;
        const int64_t cache_capacity = step.capacity();
        const auto group_graph = [&](int64_t rows) -> GroupPrefillGraph & {
            const auto found = group_graphs.find(rows);
            if (found != group_graphs.end()) {
                return *found->second;
            }
            const auto build_start = Clock::now();
            auto graph = std::make_unique<GroupPrefillGraph>(
                runtime_, rows, step.prefill_target_cache(0), active_prefix, prefill_allocator.get(), prefill_constants);
            const size_t buffer_size = ggml_gallocr_get_buffer_size(prefill_allocator.get(), 0);
            if (buffer_size != group_buffer_size) {
                // The allocator grew its buffer for this graph: the graphs allocated before point into the old one.
                group_graphs.clear();
                group_buffer_size = buffer_size;
            }
            profile.graph_build_prefill_ms += engine::debug::elapsed_ms(build_start, Clock::now());
            auto & slot = group_graphs[rows];
            slot = std::move(graph);
            return *slot;
        };
        // Rows of one group prefill (a longer prompt goes alone), and how many lanes must be free before a refill
        // while others still run: a lane waits a few steps so that several prompts share one prefill.
        constexpr int64_t kGroupRows = 512;
        const size_t refill_min = group_prefill ? static_cast<size_t>(std::max<int64_t>(1, batch / 8)) : 1;
        if (group_prefill) {
            int64_t largest = kGroupRows;
            for (const auto & prompt : prompts) {
                largest = std::max(largest, prompt.steps - lane_skip);
            }
            // The largest graph first, so the allocator's buffer does not grow later.
            group_graph((largest + GroupPrefillGraph::kRowAlign - 1) / GroupPrefillGraph::kRowAlign *
                        GroupPrefillGraph::kRowAlign);
        }

        const auto start_lane = [&](size_t lane, size_t req_idx, std::vector<float> logits, const float * hidden) {
            const auto & prompt = prompts[req_idx];
            step.set_lane_prefilled(static_cast<int64_t>(lane), prompt.steps - lane_skip + lane_lead);
            slow_logits[lane] = std::move(logits);
            std::copy_n(hidden, config.text.dim,
                        prefill_hidden.begin() + static_cast<std::ptrdiff_t>(lane * static_cast<size_t>(config.text.dim)));
            slot_req[lane] = req_idx;
            slot_options[lane] = options[req_idx];
            state[lane].sample = SampleState{};
            state[lane].sample.seed = options[req_idx].seed;
            state[lane].sample.rng.seed(options[req_idx].seed);
            state[lane].sample.previous_main.assign(static_cast<size_t>(kRasWindow), 0);
            state[lane].frame.clear();
            state[lane].generated.clear();
            state[lane].frames = 0;
            state[lane].active = true;
            ++remaining;
        };

        std::vector<std::vector<float>> group_logits;
        std::vector<float> group_hidden;
        const auto refill_idle_slots = [&]() {
            while (next_req < total) {
                std::vector<size_t> idle;
                for (size_t lane = 0; lane < num_slots; ++lane) {
                    if (!state[lane].active) {
                        idle.push_back(lane);
                    }
                }
                if (idle.empty() || (remaining > 0 && idle.size() < std::min(refill_min, total - next_req))) {
                    break;
                }
                std::vector<bool> just_filled(num_slots, false);
                size_t at = 0;
                while (at < idle.size() && next_req < total) {
                    if (!group_prefill) {
                        const size_t lane = idle[at++];
                        const size_t req_idx = next_req++;
                        const auto & prompt = prompts[req_idx];
                        const int64_t p_steps = active_prefix != nullptr ? active_prefix->steps : 0;
                        const int64_t suffix_steps = prompt.steps - p_steps;
                        auto timing_start = Clock::now();
                        const auto embeddings = build_slow_embeddings_slice(
                            config, weights, prompt.matrix.data(), prompt.steps, p_steps, suffix_steps);
                        profile.slow_embedding_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
                        timing_start = Clock::now();
                        PrefillGraph prefill(
                            runtime_,
                            suffix_steps,
                            step.prefill_target_cache(static_cast<int64_t>(lane)),
                            active_prefix,
                            prefill_allocator.get(),
                            &prefill_constants,
                            shared_kv != nullptr ? lane_lead : -1,
                            shared_kv == nullptr);
                        profile.graph_build_prefill_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
                        auto out = prefill.run(embeddings, profile);
                        start_lane(lane, req_idx, std::move(out.forward.logits), out.forward.hidden.data());
                        just_filled[lane] = true;
                        continue;
                    }
                    // One group: lanes in order while the rows fit (at least one prompt).
                    std::vector<size_t> lanes;
                    std::vector<size_t> reqs;
                    std::vector<GroupPrefillGraph::Segment> segments;
                    std::vector<float> embeddings;
                    int64_t rows = 0;
                    auto timing_start = Clock::now();
                    while (at < idle.size() && next_req < total &&
                           static_cast<int64_t>(lanes.size()) < GroupPrefillGraph::kMaxLanes) {
                        const auto & prompt = prompts[next_req];
                        const int64_t suffix_steps = prompt.steps - lane_skip;
                        if (!lanes.empty() && rows + suffix_steps > kGroupRows) {
                            break;
                        }
                        const size_t lane = idle[at++];
                        const auto own = build_slow_embeddings_slice(
                            config, weights, prompt.matrix.data(), prompt.steps, lane_skip, suffix_steps);
                        embeddings.insert(embeddings.end(), own.begin(), own.end());
                        segments.push_back({suffix_steps, static_cast<int64_t>(lane) * cache_capacity + lane_lead});
                        lanes.push_back(lane);
                        reqs.push_back(next_req++);
                        rows += suffix_steps;
                    }
                    const int64_t padded = (rows + GroupPrefillGraph::kRowAlign - 1) / GroupPrefillGraph::kRowAlign *
                                           GroupPrefillGraph::kRowAlign;
                    if (lane_lead + segments.back().steps + (padded - rows) > cache_capacity) {
                        throw std::runtime_error("Fish Audio group prefill padding does not fit the lane");
                    }
                    embeddings.resize(static_cast<size_t>(padded * config.text.dim), 0.0F);
                    profile.slow_embedding_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
                    group_graph(padded).run(embeddings, segments, profile, group_logits, group_hidden);
                    for (size_t k = 0; k < lanes.size(); ++k) {
                        start_lane(lanes[k], reqs[k], std::move(group_logits[k]),
                                   group_hidden.data() + k * static_cast<size_t>(config.text.dim));
                        just_filled[lanes[k]] = true;
                    }
                }
                sample_frames_batch(slow_logits, prefill_hidden, slot_options, state, false, profile, &just_filled);
                keep_frames(&just_filled);
            }
        };

        refill_idle_slots();
        std::vector<float> inputs(static_cast<size_t>(batch * config.text.dim), 0.0F);
        std::vector<bool> active(static_cast<size_t>(batch), false);
        BatchStepGraph::Output step_out;
        const auto & full = config;
        const int64_t sem_begin = std::max<int64_t>(0, full.semantic_start_token_id);
        const int64_t sem_end = std::min<int64_t>(full.text.vocab_size - 1, full.semantic_end_token_id);
        while (remaining > 0) {
            for (size_t lane = 0; lane < num_slots; ++lane) {
                if (state[lane].active && state[lane].frames >= max_new_tokens[slot_req[lane]]) {
                    retire(lane, true);
                }
            }
            refill_idle_slots();
            if (remaining == 0) {
                break;
            }
            auto timing_start = Clock::now();
            std::fill(inputs.begin(), inputs.end(), 0.0F);
            std::fill(active.begin(), active.end(), false);
            for (size_t lane = 0; lane < num_slots; ++lane) {
                if (!state[lane].active) {
                    continue;
                }
                active[lane] = true;
                const auto input = build_slow_embedding_for_frame(config, weights, state[lane].frame);
                std::copy(input.begin(), input.end(),
                          inputs.begin() + static_cast<std::ptrdiff_t>(lane * static_cast<size_t>(config.text.dim)));
            }
            profile.slow_embedding_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            step.run(inputs, active, profile, step_out);
            const int64_t rows = step.lm_rows();
            const int64_t row_begin = step.lm_row_begin();
            for (size_t lane = 0; lane < num_slots; ++lane) {
                if (!state[lane].active) {
                    continue;
                }
                auto & logits = slow_logits[lane];
                logits.assign(static_cast<size_t>(full.text.vocab_size), -std::numeric_limits<float>::infinity());
                const float * lane_rows = step_out.logits.data() + lane * static_cast<size_t>(rows);
                if (sem_end >= sem_begin) {
                    std::copy_n(lane_rows + (sem_begin - row_begin), sem_end - sem_begin + 1, logits.begin() + sem_begin);
                }
                const int64_t im_end = full.im_end_token_id;
                if (im_end >= 0 && im_end < full.text.vocab_size && (im_end < sem_begin || im_end > sem_end)) {
                    logits[static_cast<size_t>(im_end)] = lane_rows[im_end - row_begin];
                }
            }
            sample_frames_batch(slow_logits, step_out.hidden, slot_options, state, true, profile, nullptr);
            keep_frames(nullptr);
        }
        engine::debug::trace_log_scalar("fish_audio.ar.batch.size", batch);
        engine::debug::trace_log_scalar("fish_audio.ar.batch.sequences", static_cast<int64_t>(total));
        engine::debug::trace_log_scalar("fish_audio.ar.batch.attention_steps", capacity);
        log_profile(profile);
        return results;
#endif
    }

    void release_runtime_graphs() {
#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
        batch_step_graph_.reset();
        batch_fast_graph_.reset();
#endif
        prefill_graph_.reset();
        shared_prefix_.reset();
        step_graph_.reset();
        fast_graph_.reset();
    }

private:
    struct PrefixKVCache {
        int64_t steps = 0;
        int64_t codebook_rows = 0;
        std::vector<int32_t> tokens;
        std::unique_ptr<ggml_context, GgmlContextDeleter> ctx;
        ggml_backend_buffer_ptr buffer;
        std::vector<core::TensorValue> keys;
        std::vector<core::TensorValue> values;
    };

    static std::vector<int32_t> extract_prefix_tokens(const FishAudioPrompt & prompt, int64_t prefix_steps) {
        std::vector<int32_t> out(static_cast<size_t>(prompt.codebook_rows * prefix_steps));
        for (int64_t r = 0; r < prompt.codebook_rows; ++r) {
            std::copy_n(
                prompt.matrix.data() + r * prompt.steps,
                prefix_steps,
                out.data() + r * prefix_steps);
        }
        return out;
    }

    static int64_t common_prefix_steps(const std::vector<FishAudioPrompt> & prompts) {
        if (prompts.size() < 2) {
            return 0;
        }
        const int64_t rows = prompts[0].codebook_rows;
        int64_t limit = prompts[0].steps;
        for (size_t i = 1; i < prompts.size(); ++i) {
            if (prompts[i].codebook_rows != rows) {
                return 0;
            }
            limit = std::min(limit, prompts[i].steps);
        }
        limit = std::max<int64_t>(0, limit - 1);
        int64_t p = 0;
        for (; p < limit; ++p) {
            bool same = true;
            for (int64_t r = 0; r < rows && same; ++r) {
                const int32_t v0 = prompts[0].matrix[static_cast<size_t>(r * prompts[0].steps + p)];
                for (size_t i = 1; i < prompts.size(); ++i) {
                    if (prompts[i].matrix[static_cast<size_t>(r * prompts[i].steps + p)] != v0) {
                        same = false;
                        break;
                    }
                }
            }
            if (!same) {
                break;
            }
        }
        return p;
    }

    class PrefillGraph {
    public:
        PrefillGraph(
            std::shared_ptr<const FishDualARWeightsRuntime> runtime,
            int64_t steps,
            FishPrefillCacheTarget target_cache,
            const PrefixKVCache * prefix_cache = nullptr,
            ggml_gallocr_t shared_allocator = nullptr,
            core::ConstantTensorCache * shared_constants = nullptr,
            int64_t suffix_row = -1,
            bool copy_prefix = true)
            : runtime_(std::move(runtime)),
              steps_(steps),
              target_cache_(std::move(target_cache)),
              shared_allocator_(shared_allocator) {
            const auto & assets = runtime_->assets();
            const auto & config = assets.config.text;
            if (target_cache_.keys.size() != runtime_->weights().slow_layers.size() ||
                target_cache_.values.size() != runtime_->weights().slow_layers.size()) {
                throw std::runtime_error("Fish Audio prefill target cache layer count mismatch");
            }
            const int64_t prefix_steps = (prefix_cache != nullptr) ? prefix_cache->steps : 0;
            // Where the prompt's own rows go in the target cache: after the copied prefix, or (shared prefix) after
            // the rows a lane keeps for it.
            const int64_t own_row = suffix_row >= 0 ? suffix_row : prefix_steps;
            ggml_init_params params{runtime_->graph_arena_bytes(), nullptr, true};
            ctx_.reset(ggml_init(params));
            if (ctx_ == nullptr) {
                throw std::runtime_error("failed to initialize Fish Audio AR prefill context");
            }
            core::ModuleBuildContext ctx{ctx_.get(), "fish_audio.ar.prefill", runtime_->backend_type()};
            auto input = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, steps_, config.dim}));
            input_ = input.tensor;
            positions_ = ggml_new_tensor_1d(ctx_.get(), GGML_TYPE_I32, steps_);
            auto positions_value = core::wrap_tensor(positions_, core::TensorShape::from_dims({steps_}), GGML_TYPE_I32);
            // The slow layers' norms live on the host, so binding them puts ~145 constants in the cache. A shared
            // cache uploads them once (its tensor sequence is the same for every prefill once the mask is not in
            // it); an own cache uploads them on every prefill, one synchronizing copy each, and frees the buffer.
            if (shared_constants == nullptr) {
                constants_ = std::make_unique<core::ConstantTensorCache>(
                    runtime_->backend(),
                    runtime_->threads(),
                    "fish_audio.ar.prefill.constants",
                    256ull * 1024ull * 1024ull);
            }
            core::ConstantTensorCache & constants = shared_constants != nullptr ? *shared_constants : *constants_;
            if (shared_constants != nullptr && shared_allocator_ == nullptr) {
                throw std::runtime_error("Fish Audio prefill shared constants need the shared allocator");
            }
            constants.begin_graph();
            // With a shared allocator the causal mask is a graph input in the allocator's buffer, set after the
            // allocation, instead of a constant with a device buffer of its own: a prefill then allocates and frees
            // nothing on the device. cudaFree waits for the whole device, the codec worker's decode included.
            std::optional<core::TensorValue> mask_value;
            if (shared_allocator_ != nullptr) {
                const auto mask_shape = core::TensorShape::from_dims({1, 1, steps_, prefix_steps + steps_});
                const auto mask_dims = core::to_ggml_dims(mask_shape);
                mask_ = ggml_new_tensor_4d(
                    ctx_.get(), GGML_TYPE_F16, mask_dims[0], mask_dims[1], mask_dims[2], mask_dims[3]);
                ggml_set_input(mask_);
                mask_value = core::wrap_tensor(mask_, mask_shape, GGML_TYPE_F16);
            }
            auto decoder = build_fish_causal_decoder(
                ctx,
                constants,
                input,
                positions_value,
                bind_slow_weights(constants, runtime_->weights(), config),
                make_slow_decoder_config(config, runtime_->backend_type()),
                assets.config.norm_fastlayer_input,
                prefix_steps > 0 ? &prefix_cache->keys : nullptr,
                prefix_steps > 0 ? &prefix_cache->values : nullptr,
                prefix_steps,
                mask_value.has_value() ? &*mask_value : nullptr);
            graph_ = ggml_new_graph_custom(ctx_.get(), 65536, false);
            for (size_t layer_index = 0; layer_index < decoder.state.layers.size(); ++layer_index) {
                const auto & layer = decoder.state.layers[layer_index];
                if (!layer.key.has_value() || !layer.value.has_value()) {
                    throw std::runtime_error("Fish Audio prefill decoder did not produce K/V state");
                }
                if (prefix_steps > 0 && copy_prefix) {
                    auto key_prefix_dest = runtime::view_transformer_kv_cache_steps(
                        ctx,
                        target_cache_.keys[layer_index],
                        0,
                        prefix_steps,
                        config.n_local_heads,
                        config.head_dim,
                        "Fish Audio prefill prefix key cache",
                        target_cache_.keys[layer_index].type,
                        target_cache_.lane);
                    auto value_prefix_dest = runtime::view_transformer_kv_cache_steps(
                        ctx,
                        target_cache_.values[layer_index],
                        0,
                        prefix_steps,
                        config.n_local_heads,
                        config.head_dim,
                        "Fish Audio prefill prefix value cache",
                        target_cache_.values[layer_index].type,
                        target_cache_.lane);
                    ggml_tensor * src_k = prefix_cache->keys[layer_index].tensor;
                    ggml_tensor * src_v = prefix_cache->values[layer_index].tensor;
                    if (key_prefix_dest.type == GGML_TYPE_Q8_0 && src_k->type != GGML_TYPE_F32) {
                        src_k = ggml_cast(ctx_.get(), src_k, GGML_TYPE_F32);
                        src_v = ggml_cast(ctx_.get(), src_v, GGML_TYPE_F32);
                    }
                    ggml_build_forward_expand(
                        graph_, ggml_cpy(ctx_.get(), src_k, key_prefix_dest.tensor));
                    ggml_build_forward_expand(
                        graph_, ggml_cpy(ctx_.get(), src_v, value_prefix_dest.tensor));
                }
                auto key_dest = runtime::view_transformer_kv_cache_steps(
                    ctx,
                    target_cache_.keys[layer_index],
                    own_row,
                    steps_,
                    config.n_local_heads,
                    config.head_dim,
                    "Fish Audio prefill key cache",
                    target_cache_.keys[layer_index].type,
                    target_cache_.lane);
                auto value_dest = runtime::view_transformer_kv_cache_steps(
                    ctx,
                    target_cache_.values[layer_index],
                    own_row,
                    steps_,
                    config.n_local_heads,
                    config.head_dim,
                    "Fish Audio prefill value cache",
                    target_cache_.values[layer_index].type,
                    target_cache_.lane);
                ggml_build_forward_expand(graph_, ggml_cpy(ctx_.get(), layer.key->tensor, key_dest.tensor));
                ggml_build_forward_expand(graph_, ggml_cpy(ctx_.get(), layer.value->tensor, value_dest.tensor));
            }
            hidden_ = decoder.hidden.tensor;
            logits_ = decoder.logits.tensor;
            ggml_set_output(hidden_);
            ggml_set_output(logits_);
            ggml_build_forward_expand(graph_, logits_);
            ggml_build_forward_expand(graph_, hidden_);
            constants.finish_graph();
            constants.ensure_uploaded();
            // The shared allocator keeps its buffer from one prefill to the next and grows it only for a larger graph.
            ggml_gallocr_t allocator = shared_allocator_;
            if (allocator == nullptr) {
                gallocr_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(runtime_->backend()));
                allocator = gallocr_;
            }
            if (allocator == nullptr ||
                !ggml_gallocr_reserve(allocator, graph_) ||
                !ggml_gallocr_alloc_graph(allocator, graph_)) {
                throw std::runtime_error("failed to allocate Fish Audio AR prefill graph");
            }
            auto positions = modules::decoder_position_ids(steps_, prefix_steps);
            ggml_backend_tensor_set(positions_, positions.data(), 0, positions.size() * sizeof(int32_t));
            if (mask_ != nullptr && mask_->buffer != nullptr) {  // no buffer: the attention did not use it
                const auto mask = prefix_steps > 0 ? modules::causal_suffix_mask_values(1, steps_, prefix_steps)
                                                   : modules::causal_prefill_mask_values(1, steps_);
                if (mask.size() * sizeof(ggml_fp16_t) != ggml_nbytes(mask_)) {
                    throw std::runtime_error("Fish Audio prefill mask size mismatch");
                }
                ggml_backend_tensor_set(mask_, mask.data(), 0, ggml_nbytes(mask_));
            }
        }

        ~PrefillGraph() {
            core::release_backend_graph_resources(runtime_->backend(), graph_);
            if (gallocr_ != nullptr) {
                ggml_gallocr_free(gallocr_);
            }
        }

        SlowPrefillOutput run(const std::vector<float> & embeddings, FishARProfile & profile) {
            const auto & config = runtime_->assets().config.text;
            if (static_cast<int64_t>(embeddings.size()) != steps_ * config.dim) {
                throw std::runtime_error("Fish Audio prefill embedding size mismatch");
            }
            ++profile.prefill_runs;
            auto timing_start = Clock::now();
            ggml_backend_tensor_set(input_, embeddings.data(), 0, embeddings.size() * sizeof(float));
            profile.prefill_input_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            core::set_backend_threads(runtime_->backend(), runtime_->threads());
            timing_start = Clock::now();
            const ggml_status status = core::compute_backend_graph(runtime_->backend(), graph_, nullptr, "fish_audio.ar.prefill");
            ggml_backend_synchronize(runtime_->backend());
            profile.prefill_graph_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Fish Audio AR prefill graph compute failed");
            }
            SlowPrefillOutput out;
            out.forward.logits.resize(static_cast<size_t>(config.vocab_size));
            out.forward.hidden.resize(static_cast<size_t>(config.dim));
            timing_start = Clock::now();
            ggml_backend_tensor_get(logits_, out.forward.logits.data(), 0, out.forward.logits.size() * sizeof(float));
            ggml_backend_tensor_get(hidden_, out.forward.hidden.data(), 0, out.forward.hidden.size() * sizeof(float));
            profile.prefill_output_read_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            return out;
        }

        int64_t steps() const noexcept { return steps_; }

    private:
        std::shared_ptr<const FishDualARWeightsRuntime> runtime_;
        int64_t steps_ = 0;
        std::unique_ptr<ggml_context, GgmlContextDeleter> ctx_;
        ggml_tensor * input_ = nullptr;
        ggml_tensor * positions_ = nullptr;
        ggml_tensor * hidden_ = nullptr;
        ggml_tensor * logits_ = nullptr;
        ggml_cgraph * graph_ = nullptr;
        ggml_gallocr_t gallocr_ = nullptr;
        std::unique_ptr<core::ConstantTensorCache> constants_;
        FishPrefillCacheTarget target_cache_;
        ggml_gallocr_t shared_allocator_ = nullptr;  // not owned
        ggml_tensor * mask_ = nullptr;                // set when shared_allocator_ is
    };

    // Prefill of several lanes in one graph (fish_audio.group_prefill): their prompts (after the shared prefix) one
    // after another in one sequence of `rows` rows, each row seeing the prefix and the earlier rows of its own prompt
    // (a block-diagonal causal mask), so the slow weights are read once for the whole group. The graph does not
    // depend on the lanes or the prompt lengths: K/V rows go to the batch cache through set_rows at slots given per
    // run, and the hidden state and logits are taken at each prompt's last row. One graph per padded row count
    // serves the whole batch call; rows after the last prompt are padding, written past the end of its lane (masked
    // there until generated tokens overwrite them).
    class GroupPrefillGraph {
    public:
        static constexpr int64_t kRowAlign = 64;
        static constexpr int64_t kMaxLanes = 16;

        struct Segment {
            int64_t steps = 0;       // the prompt's own rows
            int64_t first_slot = 0;  // batch-cache slot (lane * capacity + row) of its first row
        };

        GroupPrefillGraph(
            std::shared_ptr<const FishDualARWeightsRuntime> runtime,
            int64_t rows,
            const FishPrefillCacheTarget & target_cache,
            const PrefixKVCache * prefix_cache,
            ggml_gallocr_t allocator,
            core::ConstantTensorCache & constants)
            : runtime_(std::move(runtime)),
              rows_(rows),
              prefix_steps_(prefix_cache != nullptr ? prefix_cache->steps : 0) {
            const auto & assets = runtime_->assets();
            const auto & config = assets.config.text;
            const size_t layers = runtime_->weights().slow_layers.size();
            if (rows_ <= 0 || rows_ % kRowAlign != 0 || allocator == nullptr ||
                target_cache.keys.size() != layers || target_cache.values.size() != layers) {
                throw std::runtime_error("Fish Audio group prefill got invalid arguments");
            }
            constexpr size_t kNodes = 16384;
            ggml_init_params params{
                ggml_tensor_overhead() * kNodes * 2 + ggml_graph_overhead_custom(kNodes, false), nullptr, true};
            ctx_.reset(ggml_init(params));
            if (ctx_ == nullptr) {
                throw std::runtime_error("failed to initialize Fish Audio group prefill context");
            }
            core::ModuleBuildContext ctx{ctx_.get(), "fish_audio.ar.group_prefill", runtime_->backend_type()};
            auto input = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, rows_, config.dim}));
            input_ = input.tensor;
            ggml_set_input(input_);
            positions_ = ggml_new_tensor_1d(ctx_.get(), GGML_TYPE_I32, rows_);
            ggml_set_input(positions_);
            slots_ = ggml_new_tensor_1d(ctx_.get(), GGML_TYPE_I32, rows_);
            ggml_set_input(slots_);
            last_rows_ = ggml_new_tensor_1d(ctx_.get(), GGML_TYPE_I32, kMaxLanes);
            ggml_set_input(last_rows_);
            const auto mask_shape = core::TensorShape::from_dims({1, 1, rows_, prefix_steps_ + rows_});
            const auto mask_dims = core::to_ggml_dims(mask_shape);
            mask_ = ggml_new_tensor_4d(ctx_.get(), GGML_TYPE_F16, mask_dims[0], mask_dims[1], mask_dims[2], mask_dims[3]);
            ggml_set_input(mask_);
            const auto mask_value = core::wrap_tensor(mask_, mask_shape, GGML_TYPE_F16);
            const auto last_value = core::wrap_tensor(last_rows_, core::TensorShape::from_dims({kMaxLanes}), GGML_TYPE_I32);

            constants.begin_graph();
            auto decoder = build_fish_causal_decoder(
                ctx,
                constants,
                input,
                core::wrap_tensor(positions_, core::TensorShape::from_dims({rows_}), GGML_TYPE_I32),
                bind_slow_weights(constants, runtime_->weights(), config),
                make_slow_decoder_config(config, runtime_->backend_type()),
                assets.config.norm_fastlayer_input,
                prefix_steps_ > 0 ? &prefix_cache->keys : nullptr,
                prefix_steps_ > 0 ? &prefix_cache->values : nullptr,
                prefix_steps_,
                &mask_value,
                &last_value);
            graph_ = ggml_new_graph_custom(ctx_.get(), kNodes, false);
            for (size_t layer_index = 0; layer_index < decoder.state.layers.size(); ++layer_index) {
                const auto & layer = decoder.state.layers[layer_index];
                if (!layer.key.has_value() || !layer.value.has_value()) {
                    throw std::runtime_error("Fish Audio group prefill decoder did not produce K/V state");
                }
                for (int kv = 0; kv < 2; ++kv) {
                    ggml_tensor * own = kv == 0 ? layer.key->tensor : layer.value->tensor;
                    ggml_tensor * cache = kv == 0 ? target_cache.keys[layer_index].tensor
                                                  : target_cache.values[layer_index].tensor;
                    const int64_t row_elems = cache->ne[0] * cache->ne[1];
                    if (ggml_nelements(own) != row_elems * rows_ || !ggml_is_contiguous(cache)) {
                        throw std::runtime_error("Fish Audio group prefill K/V shape does not match the batch cache");
                    }
                    if (own->type != GGML_TYPE_F32) {
                        own = ggml_cast(ctx_.get(), own, GGML_TYPE_F32);
                    } else if (!ggml_is_contiguous(own)) {
                        own = ggml_cont(ctx_.get(), own);
                    }
                    ggml_tensor * flat = ggml_reshape_2d(ctx_.get(), cache, row_elems, cache->ne[2] * cache->ne[3]);
                    ggml_build_forward_expand(
                        graph_,
                        ggml_set_rows(ctx_.get(), flat, ggml_reshape_2d(ctx_.get(), own, row_elems, rows_), slots_));
                }
            }
            hidden_ = decoder.hidden.tensor;
            logits_ = decoder.logits.tensor;
            ggml_set_output(hidden_);
            ggml_set_output(logits_);
            ggml_build_forward_expand(graph_, logits_);
            ggml_build_forward_expand(graph_, hidden_);
            constants.finish_graph();
            constants.ensure_uploaded();
            if (ggml_nelements(hidden_) != config.dim * kMaxLanes ||
                ggml_nelements(logits_) != config.vocab_size * kMaxLanes) {
                throw std::runtime_error("Fish Audio group prefill output shape mismatch");
            }
            if (!ggml_gallocr_reserve(allocator, graph_) || !ggml_gallocr_alloc_graph(allocator, graph_)) {
                throw std::runtime_error("failed to allocate Fish Audio group prefill graph");
            }
        }

        ~GroupPrefillGraph() {
            core::release_backend_graph_resources(runtime_->backend(), graph_);
        }

        GroupPrefillGraph(const GroupPrefillGraph &) = delete;
        GroupPrefillGraph & operator=(const GroupPrefillGraph &) = delete;

        int64_t rows() const noexcept { return rows_; }

        // embeddings: the segments' rows one after another, rows() * dim (padding rows zero). Fills logits[k] and
        // hidden rows k (dim each) for segment k.
        void run(const std::vector<float> & embeddings, const std::vector<Segment> & segments, FishARProfile & profile,
                 std::vector<std::vector<float>> & logits, std::vector<float> & hidden) {
            const auto & config = runtime_->assets().config.text;
            const int64_t lanes = static_cast<int64_t>(segments.size());
            if (static_cast<int64_t>(embeddings.size()) != rows_ * config.dim || lanes <= 0 || lanes > kMaxLanes) {
                throw std::runtime_error("Fish Audio group prefill input size mismatch");
            }
            ++profile.prefill_runs;
            profile.prefill_lanes += lanes;
            auto timing_start = Clock::now();
            const int64_t keys = prefix_steps_ + rows_;
            const auto visible = ggml_fp32_to_fp16(0.0F);
            positions_host_.assign(static_cast<size_t>(rows_), 0);
            slots_host_.assign(static_cast<size_t>(rows_), 0);
            last_host_.assign(static_cast<size_t>(kMaxLanes), 0);
            mask_host_.assign(static_cast<size_t>(rows_ * keys), ggml_fp32_to_fp16(-INFINITY));
            const auto fill_row = [&](int64_t row, int64_t own_begin, int64_t step, int64_t slot) {
                positions_host_[static_cast<size_t>(row)] = static_cast<int32_t>(prefix_steps_ + step);
                slots_host_[static_cast<size_t>(row)] = static_cast<int32_t>(slot);
                auto * mask_row = mask_host_.data() + row * keys;
                std::fill_n(mask_row, prefix_steps_, visible);
                std::fill(mask_row + prefix_steps_ + own_begin, mask_row + prefix_steps_ + row + 1, visible);
            };
            int64_t row = 0;
            for (int64_t k = 0; k < lanes; ++k) {
                const auto & segment = segments[static_cast<size_t>(k)];
                for (int64_t step = 0; step < segment.steps; ++step) {
                    fill_row(row + step, row, step, segment.first_slot + step);
                }
                row += segment.steps;
                last_host_[static_cast<size_t>(k)] = static_cast<int32_t>(row - 1);
            }
            if (row > rows_) {
                throw std::runtime_error("Fish Audio group prefill segments exceed the graph rows");
            }
            // Padding: continues the last prompt in its lane (see the class comment), each row seeing only itself.
            const auto & last = segments.back();
            for (int64_t pad = row; pad < rows_; ++pad) {
                const int64_t step = last.steps + (pad - row);
                fill_row(pad, pad, step, last.first_slot + step);
            }
            ggml_backend_t backend = runtime_->backend();
            ggml_backend_tensor_set(input_, embeddings.data(), 0, embeddings.size() * sizeof(float));
            ggml_backend_tensor_set(positions_, positions_host_.data(), 0, positions_host_.size() * sizeof(int32_t));
            ggml_backend_tensor_set(slots_, slots_host_.data(), 0, slots_host_.size() * sizeof(int32_t));
            ggml_backend_tensor_set(last_rows_, last_host_.data(), 0, last_host_.size() * sizeof(int32_t));
            ggml_backend_tensor_set(mask_, mask_host_.data(), 0, mask_host_.size() * sizeof(ggml_fp16_t));
            profile.prefill_input_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            core::set_backend_threads(backend, runtime_->threads());
            timing_start = Clock::now();
            const ggml_status status = core::compute_backend_graph(backend, graph_, nullptr, "fish_audio.ar.group_prefill");
            ggml_backend_synchronize(backend);
            profile.prefill_graph_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Fish Audio group prefill graph compute failed");
            }
            timing_start = Clock::now();
            const size_t vocab = static_cast<size_t>(config.vocab_size);
            const size_t dim = static_cast<size_t>(config.dim);
            logits_host_.resize(static_cast<size_t>(lanes) * vocab);
            hidden.resize(static_cast<size_t>(lanes) * dim);
            ggml_backend_tensor_get(logits_, logits_host_.data(), 0, logits_host_.size() * sizeof(float));
            ggml_backend_tensor_get(hidden_, hidden.data(), 0, hidden.size() * sizeof(float));
            logits.resize(static_cast<size_t>(lanes));
            for (size_t k = 0; k < static_cast<size_t>(lanes); ++k) {
                logits[k].assign(logits_host_.begin() + static_cast<std::ptrdiff_t>(k * vocab),
                                 logits_host_.begin() + static_cast<std::ptrdiff_t>((k + 1) * vocab));
            }
            profile.prefill_output_read_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
        }

    private:
        std::shared_ptr<const FishDualARWeightsRuntime> runtime_;
        int64_t rows_ = 0;
        int64_t prefix_steps_ = 0;
        std::unique_ptr<ggml_context, GgmlContextDeleter> ctx_;
        ggml_tensor * input_ = nullptr;
        ggml_tensor * positions_ = nullptr;
        ggml_tensor * slots_ = nullptr;
        ggml_tensor * last_rows_ = nullptr;
        ggml_tensor * mask_ = nullptr;
        ggml_tensor * hidden_ = nullptr;
        ggml_tensor * logits_ = nullptr;
        ggml_cgraph * graph_ = nullptr;
        std::vector<int32_t> positions_host_;
        std::vector<int32_t> slots_host_;
        std::vector<int32_t> last_host_;
        std::vector<ggml_fp16_t> mask_host_;
        std::vector<float> logits_host_;
    };

    class StepGraph {
    public:
        // semantic_head: the graph projects only onto the lm_head rows the sampler can pick (the
        // semantic range and im_end), and only run(..., semantic_only = true) may be used.
        StepGraph(std::shared_ptr<const FishDualARWeightsRuntime> runtime, int64_t cache_steps, bool semantic_head = false)
            : runtime_(std::move(runtime)),
              cache_steps_(cache_steps) {
            ggml_init_params state_params{8ull * 1024ull * 1024ull, nullptr, true};
            state_ctx_.reset(ggml_init(state_params));
            if (state_ctx_ == nullptr) {
                throw std::runtime_error("failed to initialize Fish Audio AR step state context");
            }
            const auto & assets = runtime_->assets();
            const auto & config = assets.config.text;
            input_ = ggml_new_tensor_3d(state_ctx_.get(), GGML_TYPE_F32, config.dim, 1, 1);
            position_ = ggml_new_tensor_1d(state_ctx_.get(), GGML_TYPE_I32, 1);
            cache_slot_ = ggml_new_tensor_1d(state_ctx_.get(), GGML_TYPE_I32, 1);
            mask_ = ggml_new_tensor_4d(state_ctx_.get(), GGML_TYPE_F16, cache_steps_, 1, 1, 1);
            std::vector<core::TensorValue> cache_keys;
            std::vector<core::TensorValue> cache_values;
            cache_keys.reserve(runtime_->weights().slow_layers.size());
            cache_values.reserve(runtime_->weights().slow_layers.size());
            const ggml_type cache_type = fish_kv_cache_type(runtime_->backend_type());
            for (size_t layer = 0; layer < runtime_->weights().slow_layers.size(); ++layer) {
                cache_keys.push_back(core::wrap_tensor(
                    ggml_new_tensor_4d(
                        state_ctx_.get(),
                        cache_type,
                        config.head_dim,
                        config.n_local_heads,
                        cache_steps_,
                        1),
                    core::TensorShape::from_dims({1, cache_steps_, config.n_local_heads, config.head_dim}),
                    cache_type));
                cache_values.push_back(core::wrap_tensor(
                    ggml_new_tensor_4d(
                        state_ctx_.get(),
                        cache_type,
                        config.head_dim,
                        config.n_local_heads,
                        cache_steps_,
                        1),
                    core::TensorShape::from_dims({1, cache_steps_, config.n_local_heads, config.head_dim}),
                    cache_type));
            }
            state_buffer_ = ggml_backend_alloc_ctx_tensors(state_ctx_.get(), runtime_->backend());
            if (state_buffer_ == nullptr) {
                throw std::runtime_error("failed to allocate Fish Audio AR step state tensors");
            }

            lm_row_begin_ = 0;
            lm_rows_ = config.vocab_size;
            if (semantic_head) {
                std::tie(lm_row_begin_, lm_rows_) = semantic_lm_rows(assets.config);
            }
            // Keep KV storage separate from the current request's attention extent.
            const int64_t step_elems = config.n_local_heads * config.head_dim;
            runtime::TransformerKVCacheOptions cache_options;
            cache_options.lazy_import_scratch = true;
            cache_options.allow_bf16_storage = cache_type == GGML_TYPE_BF16;
            cache_options.allow_f16_storage = cache_type == GGML_TYPE_F16;
            cache_ = runtime::TransformerKVCache(cache_steps_, step_elems, cache_keys, cache_values, cache_options);
            ggml_backend_buffer_clear(state_buffer_, 0);
            gallocr_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(runtime_->backend()));
            prepare_attention(cache_steps_);
            mask_scratch_.assign(static_cast<size_t>(cache_steps_), ggml_fp32_to_fp16(-INFINITY));
        }

        ~StepGraph() {
            core::release_backend_graph_resources(runtime_->backend(), graph_, true);
            if (gallocr_ != nullptr) {
                ggml_gallocr_free(gallocr_);
            }
            if (state_buffer_ != nullptr) {
                ggml_backend_buffer_free(state_buffer_);
            }
        }

        int64_t cache_steps() const noexcept { return cache_steps_; }
        bool semantic_head() const noexcept { return lm_rows_ != runtime_->assets().config.text.vocab_size; }
        int64_t attention_steps() const noexcept { return attention_steps_; }

        FishPrefillCacheTarget prefill_target_cache() const {
            FishPrefillCacheTarget out;
            out.keys.reserve(runtime_->weights().slow_layers.size());
            out.values.reserve(runtime_->weights().slow_layers.size());
            for (size_t layer = 0; layer < runtime_->weights().slow_layers.size(); ++layer) {
                out.keys.push_back(cache_.key_tensor(layer));
                out.values.push_back(cache_.value_tensor(layer));
            }
            return out;
        }

        void finish_prefill(int64_t steps) {
            cache_.retain_prefix(0);
            cache_.advance_after_direct_append(steps);
            const auto masked = ggml_fp32_to_fp16(-INFINITY);
            const auto visible = ggml_fp32_to_fp16(0.0F);
            std::fill(mask_scratch_.begin(), mask_scratch_.end(), masked);
            for (int64_t i = 0; i < cache_.valid_steps(); ++i) {
                mask_scratch_[static_cast<size_t>(i)] = visible;
            }
            ggml_backend_tensor_set(mask_, mask_scratch_.data(), 0, mask_scratch_.size() * sizeof(ggml_fp16_t));
        }

        // semantic_only: read back only the logits the sampler can pick (the semantic
        // range and im_end; apply_semantic_bias masks every other entry to -inf), and
        // queue the small uploads instead of waiting on each.
        SlowForwardOutput run(const std::vector<float> & embedding, FishARProfile & profile, bool semantic_only = false) {
            if (semantic_only) {
                return run_semantic_only(embedding, profile);
            }
            if (semantic_head()) {
                throw std::runtime_error("Fish Audio step graph with a semantic lm_head needs semantic_only");
            }
            const auto & config = runtime_->assets().config.text;
            if (static_cast<int64_t>(embedding.size()) != config.dim) {
                throw std::runtime_error("Fish Audio step embedding size mismatch");
            }
            if (cache_.valid_steps() >= cache_steps_) {
                throw std::runtime_error("Fish Audio step cache exceeds capacity");
            }
            ++profile.step_runs;
            auto timing_start = Clock::now();
            const int32_t pos = static_cast<int32_t>(cache_.current_end());
            ggml_backend_tensor_set(position_, &pos, 0, sizeof(pos));
            const int32_t cache_slot = static_cast<int32_t>(cache_.valid_steps());
            ggml_backend_tensor_set(cache_slot_, &cache_slot, 0, sizeof(cache_slot));
            const auto visible = ggml_fp32_to_fp16(0.0F);
            mask_scratch_[static_cast<size_t>(cache_.valid_steps())] = visible;
            ggml_backend_tensor_set(
                mask_,
                &visible,
                static_cast<size_t>(cache_.valid_steps()) * sizeof(ggml_fp16_t),
                sizeof(ggml_fp16_t));
            profile.step_mask_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            timing_start = Clock::now();
            ggml_backend_tensor_set(input_, embedding.data(), 0, embedding.size() * sizeof(float));
            profile.step_input_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            core::set_backend_threads(runtime_->backend(), runtime_->threads());
            timing_start = Clock::now();
            const ggml_status status = core::compute_backend_graph(runtime_->backend(), graph_, nullptr, "fish_audio.ar.step");
            ggml_backend_synchronize(runtime_->backend());
            profile.step_graph_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Fish Audio AR step graph compute failed");
            }
            cache_.advance_after_direct_append(1);
            SlowForwardOutput out;
            out.logits.resize(static_cast<size_t>(config.vocab_size));
            out.hidden.resize(static_cast<size_t>(config.dim));
            timing_start = Clock::now();
            ggml_backend_tensor_get(logits_, out.logits.data(), 0, out.logits.size() * sizeof(float));
            ggml_backend_tensor_get(hidden_, out.hidden.data(), 0, out.hidden.size() * sizeof(float));
            profile.step_output_read_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            return out;
        }

        SlowForwardOutput run_semantic_only(const std::vector<float> & embedding, FishARProfile & profile) {
            const auto & full = runtime_->assets().config;
            const auto & config = full.text;
            if (static_cast<int64_t>(embedding.size()) != config.dim) {
                throw std::runtime_error("Fish Audio step embedding size mismatch");
            }
            if (cache_.valid_steps() >= cache_steps_) {
                throw std::runtime_error("Fish Audio step cache exceeds capacity");
            }
            ggml_backend_t backend = runtime_->backend();
            ++profile.step_runs;
            auto timing_start = Clock::now();
            // Pageable host-to-device async copies return once the source is staged.
            const int32_t pos = static_cast<int32_t>(cache_.current_end());
            ggml_backend_tensor_set_async(backend, position_, &pos, 0, sizeof(pos));
            const int32_t cache_slot = static_cast<int32_t>(cache_.valid_steps());
            ggml_backend_tensor_set_async(backend, cache_slot_, &cache_slot, 0, sizeof(cache_slot));
            const auto visible = ggml_fp32_to_fp16(0.0F);
            mask_scratch_[static_cast<size_t>(cache_.valid_steps())] = visible;
            ggml_backend_tensor_set_async(
                backend,
                mask_,
                &visible,
                static_cast<size_t>(cache_.valid_steps()) * sizeof(ggml_fp16_t),
                sizeof(ggml_fp16_t));
            profile.step_mask_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            timing_start = Clock::now();
            ggml_backend_tensor_set_async(backend, input_, embedding.data(), 0, embedding.size() * sizeof(float));
            profile.step_input_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            timing_start = Clock::now();
            const ggml_status status = core::compute_backend_graph(backend, graph_, nullptr, "fish_audio.ar.step");
            profile.step_graph_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Fish Audio AR step graph compute failed");
            }
            cache_.advance_after_direct_append(1);
            SlowForwardOutput out;
            out.logits.assign(static_cast<size_t>(config.vocab_size), -std::numeric_limits<float>::infinity());
            out.hidden.resize(static_cast<size_t>(config.dim));
            timing_start = Clock::now();
            const int64_t begin = std::max<int64_t>(0, full.semantic_start_token_id);
            const int64_t end = std::min<int64_t>(config.vocab_size - 1, full.semantic_end_token_id);
            if (end >= begin) {
                ggml_backend_tensor_get(
                    logits_,
                    out.logits.data() + begin,
                    static_cast<size_t>(begin - lm_row_begin_) * sizeof(float),
                    static_cast<size_t>(end - begin + 1) * sizeof(float));
            }
            const int64_t im_end = full.im_end_token_id;
            if (im_end >= 0 && im_end < config.vocab_size && (im_end < begin || im_end > end)) {
                ggml_backend_tensor_get(
                    logits_, out.logits.data() + im_end, static_cast<size_t>(im_end - lm_row_begin_) * sizeof(float),
                    sizeof(float));
            }
            ggml_backend_tensor_get(hidden_, out.hidden.data(), 0, out.hidden.size() * sizeof(float));
            profile.step_output_read_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            return out;
        }

        void prepare_attention(int64_t steps) {
            core::release_backend_graph_resources(runtime_->backend(), graph_, true);
            graph_ = nullptr;
            attention_steps_ = 0;
            graph_ctx_.reset();
            ggml_init_params graph_params{runtime_->graph_arena_bytes(), nullptr, true};
            graph_ctx_.reset(ggml_init(graph_params));
            if (graph_ctx_ == nullptr) {
                throw std::runtime_error("failed to initialize Fish Audio AR step context");
            }
            const auto & assets = runtime_->assets();
            const auto & config = assets.config.text;
            auto cache = prefill_target_cache();
            core::ModuleBuildContext ctx{graph_ctx_.get(), "fish_audio.ar.step", runtime_->backend_type()};
            auto input = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, 1, config.dim}));
            input = core::wrap_tensor(ggml_cpy(ctx.ggml, input_, input.tensor), input.shape, input.type);
            auto position_value = core::wrap_tensor(position_, core::TensorShape::from_dims({1}), GGML_TYPE_I32);
            auto cache_slot_value = core::wrap_tensor(cache_slot_, core::TensorShape::from_dims({1}), GGML_TYPE_I32);
            auto * mask = steps == cache_steps_ ? mask_ : ggml_view_1d(ctx.ggml, mask_, steps, 0);
            auto mask_value = core::wrap_tensor(mask, core::TensorShape::from_dims({1, 1, 1, steps}), GGML_TYPE_F16);
            // Slice before cache update/casting too: those operations must see
            // the same logical shape before and after backing storage grows.
            if (steps < cache_steps_) {
                for (size_t layer = 0; layer < cache.keys.size(); ++layer) {
                    cache.keys[layer] = runtime::view_transformer_kv_cache_steps(
                        ctx, cache.keys[layer], 0, steps, config.n_local_heads, config.head_dim,
                        "Fish Audio step key cache", cache.keys[layer].type);
                    cache.values[layer] = runtime::view_transformer_kv_cache_steps(
                        ctx, cache.values[layer], 0, steps, config.n_local_heads, config.head_dim,
                        "Fish Audio step value cache", cache.values[layer].type);
                }
            }
            auto * graph = ggml_new_graph_custom(graph_ctx_.get(), 65536, false);
            auto & constants = runtime_->slow_step_constants();
            constants.begin_graph();
            auto decoder = build_fish_static_decoder(
                ctx,
                graph,
                input,
                position_value,
                bind_slow_weights(constants, runtime_->weights(), config),
                make_slow_decoder_config(config, runtime_->backend_type()),
                steps,
                mask_value,
                cache_slot_value,
                cache.keys,
                cache.values,
                assets.config.norm_fastlayer_input,
                lm_row_begin_,
                lm_rows_);
            ggml_set_output(decoder.hidden.tensor);
            ggml_set_output(decoder.logits.tensor);
            ggml_build_forward_expand(graph, decoder.logits.tensor);
            ggml_build_forward_expand(graph, decoder.hidden.tensor);
            constants.finish_graph();
            constants.ensure_uploaded();
            if (gallocr_ == nullptr ||
                !ggml_gallocr_reserve(gallocr_, graph) ||
                !ggml_gallocr_alloc_graph(gallocr_, graph)) {
                throw std::runtime_error("failed to allocate Fish Audio AR step tensors");
            }
            graph_ = graph;
            hidden_ = decoder.hidden.tensor;
            logits_ = decoder.logits.tensor;
            attention_steps_ = steps;
        }

    private:
        std::shared_ptr<const FishDualARWeightsRuntime> runtime_;
        int64_t cache_steps_ = 0;
        int64_t lm_row_begin_ = 0;
        int64_t lm_rows_ = 0;
        std::unique_ptr<ggml_context, GgmlContextDeleter> state_ctx_;
        std::unique_ptr<ggml_context, GgmlContextDeleter> graph_ctx_;
        ggml_tensor * input_ = nullptr;
        ggml_tensor * position_ = nullptr;
        ggml_tensor * cache_slot_ = nullptr;
        ggml_tensor * mask_ = nullptr;
        ggml_cgraph * graph_ = nullptr;
        ggml_tensor * hidden_ = nullptr;
        ggml_tensor * logits_ = nullptr;
        int64_t attention_steps_ = 0;
        runtime::TransformerKVCache cache_;
        std::vector<ggml_fp16_t> mask_scratch_;
        ggml_gallocr_t gallocr_ = nullptr;
        ggml_backend_buffer_t state_buffer_ = nullptr;
    };

    class FastGraph {
    public:
        explicit FastGraph(std::shared_ptr<const FishDualARWeightsRuntime> runtime)
            : runtime_(std::move(runtime)) {
            ggml_init_params state_params{8ull * 1024ull * 1024ull, nullptr, true};
            state_ctx_.reset(ggml_init(state_params));
            if (state_ctx_ == nullptr) {
                throw std::runtime_error("failed to initialize Fish Audio fast AR state context");
            }
            ggml_init_params graph_params{runtime_->graph_arena_bytes(), nullptr, true};
            graph_ctx_.reset(ggml_init(graph_params));
            if (graph_ctx_ == nullptr) {
                throw std::runtime_error("failed to initialize Fish Audio fast AR context");
            }
            const auto & config = runtime_->assets().config.fast;
            const auto & weights = runtime_->weights();
            input_ = ggml_new_tensor_3d(state_ctx_.get(), GGML_TYPE_F32, config.dim, 1, 1);
            position_ = ggml_new_tensor_1d(state_ctx_.get(), GGML_TYPE_I32, 1);
            mask_ = ggml_new_tensor_4d(state_ctx_.get(), GGML_TYPE_F16, config.num_codebooks, 1, 1, 1);
            std::vector<core::TensorValue> cache_keys;
            std::vector<core::TensorValue> cache_values;
            cache_keys.reserve(weights.fast_layers.size());
            cache_values.reserve(weights.fast_layers.size());
            const ggml_type cache_type = fish_kv_cache_type(runtime_->backend_type());
            for (size_t layer = 0; layer < weights.fast_layers.size(); ++layer) {
                cache_keys.push_back(core::wrap_tensor(
                    ggml_new_tensor_4d(
                        state_ctx_.get(),
                        cache_type,
                        config.head_dim,
                        config.n_local_heads,
                        config.num_codebooks,
                        1),
                    core::TensorShape::from_dims({1, config.num_codebooks, config.n_local_heads, config.head_dim}),
                    cache_type));
                cache_values.push_back(core::wrap_tensor(
                    ggml_new_tensor_4d(
                        state_ctx_.get(),
                        cache_type,
                        config.head_dim,
                        config.n_local_heads,
                        config.num_codebooks,
                        1),
                    core::TensorShape::from_dims({1, config.num_codebooks, config.n_local_heads, config.head_dim}),
                    cache_type));
            }
            state_buffer_ = ggml_backend_alloc_ctx_tensors(state_ctx_.get(), runtime_->backend());
            if (state_buffer_ == nullptr) {
                throw std::runtime_error("failed to allocate Fish Audio fast AR state tensors");
            }
            for (const auto & cache : cache_keys) {
                std::vector<uint8_t> zeros(static_cast<size_t>(ggml_nbytes(cache.tensor)), 0);
                ggml_backend_tensor_set(cache.tensor, zeros.data(), 0, zeros.size());
            }
            for (const auto & cache : cache_values) {
                std::vector<uint8_t> zeros(static_cast<size_t>(ggml_nbytes(cache.tensor)), 0);
                ggml_backend_tensor_set(cache.tensor, zeros.data(), 0, zeros.size());
            }

            core::ModuleBuildContext ctx{graph_ctx_.get(), "fish_audio.ar.fast", runtime_->backend_type()};
            auto input = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1, 1, config.dim}));
            input = core::wrap_tensor(ggml_cpy(ctx.ggml, input_, input.tensor), input.shape, input.type);
            auto position_value = core::wrap_tensor(position_, core::TensorShape::from_dims({1}), GGML_TYPE_I32);
            auto mask_value = core::wrap_tensor(mask_, core::TensorShape::from_dims({1, 1, 1, config.num_codebooks}), GGML_TYPE_F16);
            graph_ = ggml_new_graph_custom(graph_ctx_.get(), 32768, false);
            auto & constants = runtime_->fast_constants();
            constants.begin_graph();
            modules::CausalDecoderWeights decoder_weights;
            decoder_weights.stack.layers.reserve(weights.fast_layers.size());
            for (const auto & layer : weights.fast_layers) {
                decoder_weights.stack.layers.push_back(bind_fast_layer(constants, layer, config));
            }
            decoder_weights.final_norm = binding::norm_data(constants, weights.fast_norm);
            decoder_weights.lm_head = binding::linear_data(constants, weights.fast_output);
            auto decoder = build_fish_static_decoder(
                ctx,
                graph_,
                input,
                position_value,
                decoder_weights,
                make_fast_decoder_config(config, runtime_->backend_type()),
                config.num_codebooks,
                mask_value,
                position_value,
                std::move(cache_keys),
                std::move(cache_values),
                true);
            logits_ = decoder.logits.tensor;
            ggml_set_output(logits_);
            ggml_build_forward_expand(graph_, logits_);
            constants.finish_graph();
            constants.ensure_uploaded();
            gallocr_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(runtime_->backend()));
            if (gallocr_ == nullptr ||
                !ggml_gallocr_reserve(gallocr_, graph_) ||
                !ggml_gallocr_alloc_graph(gallocr_, graph_)) {
                throw std::runtime_error("failed to allocate Fish Audio fast AR graph");
            }
            mask_scratch_.assign(static_cast<size_t>(config.num_codebooks), ggml_fp32_to_fp16(-INFINITY));
#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
            if (device_fast_path_backend(runtime_->backend_type())) {
                hip_sampler_ = detail::hip_fast_sampler_create(static_cast<int32_t>(config.vocab_size));
                upload_fast_embeddings(hip_sampler_, *runtime_);
            }
#endif
        }

        ~FastGraph() {
#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
            detail::hip_fast_sampler_destroy(hip_sampler_);
            hip_sampler_ = nullptr;
#endif
            core::release_backend_graph_resources(runtime_->backend(), graph_);
            if (gallocr_ != nullptr) {
                ggml_gallocr_free(gallocr_);
            }
            if (state_buffer_ != nullptr) {
                ggml_backend_buffer_free(state_buffer_);
            }
        }

        void run_initial_step(const std::vector<float> & input, FishARProfile & profile) {
            const auto & config = runtime_->assets().config.fast;
            if (static_cast<int64_t>(input.size()) != config.dim) {
                throw std::runtime_error("Fish Audio fast AR input size mismatch");
            }
            ++profile.fast_runs;
            auto timing_start = Clock::now();
#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
            if (hip_sampler_ != nullptr) {
                detail::hip_fast_sampler_prepare_step(
                    hip_sampler_,
                    0,
                    static_cast<int32_t>(config.num_codebooks),
                    static_cast<int32_t *>(position_->data),
                    mask_->data,
                    core::backend_cuda_stream(runtime_->backend()));
            } else
#endif
            {
                const int32_t pos = 0;
                ggml_backend_tensor_set(position_, &pos, 0, sizeof(pos));
                const auto visible = ggml_fp32_to_fp16(0.0F);
                std::fill(mask_scratch_.begin(), mask_scratch_.end(), ggml_fp32_to_fp16(-INFINITY));
                mask_scratch_[0] = visible;
                ggml_backend_tensor_set(mask_, mask_scratch_.data(), 0, mask_scratch_.size() * sizeof(ggml_fp16_t));
            }
            profile.fast_mask_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
            if (hip_sampler_ != nullptr) {
                // Nothing reads this step's output on the host: queue it, and let the
                // first top-k step's wait cover it. A pageable host-to-device copy
                // returns once the source is staged, so `input` may go out of scope.
                timing_start = Clock::now();
                ggml_backend_tensor_set_async(runtime_->backend(), input_, input.data(), 0, input.size() * sizeof(float));
                profile.fast_input_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
                timing_start = Clock::now();
                const ggml_status status = ggml_backend_graph_compute_async(runtime_->backend(), graph_);
                profile.fast_graph_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
                if (status != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("Fish Audio fast AR graph compute failed");
                }
                return;
            }
#endif
            timing_start = Clock::now();
            ggml_backend_tensor_set(input_, input.data(), 0, input.size() * sizeof(float));
            profile.fast_input_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            core::set_backend_threads(runtime_->backend(), runtime_->threads());
            timing_start = Clock::now();
            const ggml_status status = core::compute_backend_graph(runtime_->backend(), graph_, nullptr, "fish_audio.ar.fast");
            ggml_backend_synchronize(runtime_->backend());
            profile.fast_graph_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Fish Audio fast AR graph compute failed");
            }
        }

        std::vector<float> run(const std::vector<float> & input, int64_t position, FishARProfile & profile) {
            const auto & config = runtime_->assets().config.fast;
            if (static_cast<int64_t>(input.size()) != config.dim) {
                throw std::runtime_error("Fish Audio fast AR input size mismatch");
            }
            ++profile.fast_runs;
            auto timing_start = Clock::now();
            const int32_t pos = static_cast<int32_t>(position);
            ggml_backend_tensor_set(position_, &pos, 0, sizeof(pos));
            const auto visible = ggml_fp32_to_fp16(0.0F);
            if (position == 0) {
                std::fill(mask_scratch_.begin(), mask_scratch_.end(), ggml_fp32_to_fp16(-INFINITY));
                mask_scratch_[0] = visible;
                ggml_backend_tensor_set(mask_, mask_scratch_.data(), 0, mask_scratch_.size() * sizeof(ggml_fp16_t));
            } else {
                mask_scratch_[static_cast<size_t>(position)] = visible;
                ggml_backend_tensor_set(
                    mask_,
                    &visible,
                    static_cast<size_t>(position) * sizeof(ggml_fp16_t),
                    sizeof(ggml_fp16_t));
            }
            profile.fast_mask_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            timing_start = Clock::now();
            ggml_backend_tensor_set(input_, input.data(), 0, input.size() * sizeof(float));
            profile.fast_input_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            core::set_backend_threads(runtime_->backend(), runtime_->threads());
            timing_start = Clock::now();
            const ggml_status status = core::compute_backend_graph(runtime_->backend(), graph_, nullptr, "fish_audio.ar.fast");
            ggml_backend_synchronize(runtime_->backend());
            profile.fast_graph_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Fish Audio fast AR graph compute failed");
            }
            std::vector<float> logits(static_cast<size_t>(config.vocab_size), 0.0F);
            timing_start = Clock::now();
            ggml_backend_tensor_get(logits_, logits.data(), 0, logits.size() * sizeof(float));
            profile.fast_output_read_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            return logits;
        }

#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
        bool has_device_sampler() const noexcept { return hip_sampler_ != nullptr; }

        detail::HipFastTopKResult run_topk_code(
            int32_t code,
            int64_t position,
            int top_k,
            FishARProfile & profile) {
            const auto & config = runtime_->assets().config.fast;
            if (hip_sampler_ == nullptr || code < 0 || code >= config.vocab_size) {
                throw std::runtime_error("HIP Fish fast AR embedding gather is unavailable or code is invalid");
            }
            ++profile.fast_runs;
            auto timing_start = Clock::now();
            detail::hip_fast_sampler_prepare_step(
                hip_sampler_,
                static_cast<int32_t>(position),
                static_cast<int32_t>(config.num_codebooks),
                static_cast<int32_t *>(position_->data),
                mask_->data,
                core::backend_cuda_stream(runtime_->backend()));
            profile.fast_mask_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            timing_start = Clock::now();
            detail::hip_fast_sampler_gather_embedding(
                hip_sampler_,
                code,
                static_cast<float *>(input_->data),
                core::backend_cuda_stream(runtime_->backend()));
            profile.fast_input_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            // Graph, top-k and the result copy queued on one stream; one wait.
            timing_start = Clock::now();
            void * stream = core::backend_cuda_stream(runtime_->backend());
            const ggml_status status = ggml_backend_graph_compute_async(runtime_->backend(), graph_);
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Fish Audio fast AR graph compute failed");
            }
            detail::hip_fast_sampler_topk_on_stream(
                hip_sampler_, static_cast<const float *>(logits_->data), top_k, stream);
            const detail::HipFastTopKResult * pinned = detail::hip_fast_sampler_wait(hip_sampler_, stream);
            profile.fast_graph_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            timing_start = Clock::now();
            detail::HipFastTopKResult result;
            result.count = pinned->count;
            result.max_logit = pinned->max_logit;
            result.denom = pinned->denom;
            std::copy_n(pinned->logits, pinned->count, result.logits);
            std::copy_n(pinned->indices, pinned->count, result.indices);
            profile.fast_output_read_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            return result;
        }

#endif

    private:
        std::shared_ptr<const FishDualARWeightsRuntime> runtime_;
        std::unique_ptr<ggml_context, GgmlContextDeleter> state_ctx_;
        std::unique_ptr<ggml_context, GgmlContextDeleter> graph_ctx_;
        ggml_tensor * input_ = nullptr;
        ggml_tensor * position_ = nullptr;
        ggml_tensor * mask_ = nullptr;
        ggml_tensor * logits_ = nullptr;
        std::vector<ggml_fp16_t> mask_scratch_;
        ggml_cgraph * graph_ = nullptr;
        ggml_gallocr_t gallocr_ = nullptr;
        ggml_backend_buffer_t state_buffer_ = nullptr;
#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
        void * hip_sampler_ = nullptr;
#endif
    };


#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
    struct FishFastSamplerDeleter {
        void operator()(void * workspace) const noexcept { detail::hip_fast_sampler_destroy(workspace); }
    };

    // Native batching (generate_batch): the slow-AR step over `batch` sequences, one KV lane each
    // ([batch, capacity, heads, head_dim] caches), per-lane positions and cache slots, and a [batch, 1, 1, steps]
    // mask whose rows each lane opens as it fills them. The graph attends over the first `steps` rows of every
    // lane (the batch's longest prompt plus its max_new_tokens) and projects onto the semantic lm_head rows only.
    class BatchStepGraph {
    public:
        struct Output {
            std::vector<float> logits;  // [batch, lm_rows]
            std::vector<float> hidden;  // [batch, dim]
        };

        // shared_prefix: null, or the batch's shared prompt prefix; each lane's cache then holds its `group` rows for
        // the prefix and its own rows, and a lane length counts those rows (see set_lane_prefilled).
        BatchStepGraph(
            std::shared_ptr<const FishDualARWeightsRuntime> runtime,
            int64_t batch,
            int64_t capacity,
            ggml_type cache_type,
            const FishSharedPrefixKV * shared_prefix = nullptr)
            : runtime_(std::move(runtime)),
              batch_(batch),
              capacity_(capacity),
              cache_type_(cache_type),
              shared_prefix_(shared_prefix) {
            if (shared_prefix_ != nullptr) {
                shared_generation_ = shared_prefix_->source_generation;
                // A lane row r >= group holds position r - group + prefix_steps.
                position_shift_ = shared_prefix_->prefix_steps - shared_prefix_->group;
                lead_rows_ = shared_prefix_->group;
            }
            ggml_init_params state_params{8ull * 1024ull * 1024ull, nullptr, true};
            state_ctx_.reset(ggml_init(state_params));
            if (state_ctx_ == nullptr) {
                throw std::runtime_error("failed to initialize Fish Audio batched AR step state context");
            }
            const auto & config = runtime_->assets().config.text;
            input_ = ggml_new_tensor_3d(state_ctx_.get(), GGML_TYPE_F32, config.dim, 1, batch_);
            positions_ = ggml_new_tensor_1d(state_ctx_.get(), GGML_TYPE_I32, batch_);
            slots_ = ggml_new_tensor_1d(state_ctx_.get(), GGML_TYPE_I32, batch_);
            const auto shape = core::TensorShape::from_dims({batch_, capacity_, config.n_local_heads, config.head_dim});
            std::vector<core::TensorValue> keys;
            std::vector<core::TensorValue> values;
            for (size_t layer = 0; layer < runtime_->weights().slow_layers.size(); ++layer) {
                for (auto * list : {&keys, &values}) {
                    list->push_back(core::wrap_tensor(
                        ggml_new_tensor_4d(
                            state_ctx_.get(), cache_type, config.head_dim, config.n_local_heads, capacity_, batch_),
                        shape,
                        cache_type));
                }
            }
            state_buffer_.reset(ggml_backend_alloc_ctx_tensors(state_ctx_.get(), runtime_->backend()));
            if (state_buffer_ == nullptr) {
                throw std::runtime_error("failed to allocate Fish Audio batched AR step state tensors");
            }
            // Masked rows still reach the kernels: start from zeros, never from uninitialised memory.
            ggml_backend_buffer_clear(state_buffer_.get(), 0);
            runtime::TransformerKVCacheOptions cache_options;
            cache_options.lazy_import_scratch = true;
            cache_options.allow_bf16_storage = cache_type == GGML_TYPE_BF16;
            cache_options.allow_f16_storage = cache_type == GGML_TYPE_F16;
            cache_options.allow_q8_0_storage = cache_type == GGML_TYPE_Q8_0;
            cache_ = runtime::TransformerBatchedKVCache(
                capacity_, batch_, config.n_local_heads * config.head_dim, std::move(keys), std::move(values),
                cache_options);
            std::tie(lm_row_begin_, lm_rows_) = semantic_lm_rows(runtime_->assets().config);
            positions_host_.assign(static_cast<size_t>(batch_), 0);
            slots_host_.assign(static_cast<size_t>(batch_), 0);
            gallocr_.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(runtime_->backend())));
            prepare_attention(capacity_);
        }

        // The buffers, the allocator and the contexts are owned members, so a constructor that throws part-way
        // frees what it had allocated; only the captured graph's backend resources need releasing here.
        ~BatchStepGraph() {
            core::release_backend_graph_resources(runtime_->backend(), graph_, true);
        }

        BatchStepGraph(const BatchStepGraph &) = delete;
        BatchStepGraph & operator=(const BatchStepGraph &) = delete;

        int64_t batch() const noexcept { return batch_; }
        int64_t capacity() const noexcept { return capacity_; }
        ggml_type cache_type() const noexcept { return cache_type_; }
        int64_t attention_steps() const noexcept { return attention_steps_; }
        int64_t lm_row_begin() const noexcept { return lm_row_begin_; }
        int64_t lm_rows() const noexcept { return lm_rows_; }
        const FishSharedPrefixKV * shared_prefix() const noexcept { return shared_prefix_; }
        uint64_t shared_generation() const noexcept { return shared_generation_; }

        FishPrefillCacheTarget prefill_target_cache(int64_t lane) const {
            FishPrefillCacheTarget out;
            for (size_t layer = 0; layer < runtime_->weights().slow_layers.size(); ++layer) {
                out.keys.push_back(cache_.key_tensor(layer));
                out.values.push_back(cache_.value_tensor(layer));
            }
            out.lane = lane;
            return out;
        }

        // Empties every lane before a new batch.
        void reset() { cache_.clear_on_backend(); }

        // Sets one lane's prefilled length and resets its attention mask row (for continuous batching).
        void set_lane_prefilled(int64_t lane, int64_t steps) {
            cache_.set_lane_length(lane, steps);
            const auto visible = ggml_fp32_to_fp16(0.0F);
            const auto masked = ggml_fp32_to_fp16(-INFINITY);
            auto * row_begin = mask_scratch_.data() + lane * attention_steps_;
            std::fill_n(row_begin, attention_steps_, masked);
            const int64_t rows = std::max<int64_t>(1, steps);
            std::fill_n(row_begin, rows, visible);
            ggml_backend_tensor_set(
                mask_,
                row_begin,
                static_cast<size_t>(lane * attention_steps_) * sizeof(ggml_fp16_t),
                static_cast<size_t>(attention_steps_) * sizeof(ggml_fp16_t));
        }

        // steps[lane]: the prompt rows prefilled into that lane (0 for a lane without a sequence, which keeps row 0
        // visible so its attention stays finite).
        void finish_prefill(const std::vector<int64_t> & steps) {
            cache_.advance_after_direct_append(steps);
            const auto visible = ggml_fp32_to_fp16(0.0F);
            std::fill(mask_scratch_.begin(), mask_scratch_.end(), ggml_fp32_to_fp16(-INFINITY));
            for (int64_t lane = 0; lane < batch_; ++lane) {
                const int64_t rows = std::max<int64_t>(1, steps[static_cast<size_t>(lane)]);
                std::fill_n(mask_scratch_.begin() + lane * attention_steps_, rows, visible);
            }
            ggml_backend_tensor_set(mask_, mask_scratch_.data(), 0, mask_scratch_.size() * sizeof(ggml_fp16_t));
        }

        // One step for every lane. inputs: [batch, dim] embeddings; an inactive lane's input and outputs are
        // ignored, and its cache does not advance.
        void run(const std::vector<float> & inputs, const std::vector<bool> & active, FishARProfile & profile,
                 Output & out) {
            const auto & config = runtime_->assets().config.text;
            if (static_cast<int64_t>(inputs.size()) != batch_ * config.dim ||
                static_cast<int64_t>(active.size()) != batch_) {
                throw std::runtime_error("Fish Audio batched step input size mismatch");
            }
            ggml_backend_t backend = runtime_->backend();
            ++profile.step_runs;
            auto timing_start = Clock::now();
            const auto & valid = cache_.valid_steps_by_batch();
            const auto & ends = cache_.current_end_by_batch();
            const auto visible = ggml_fp32_to_fp16(0.0F);
            std::vector<int64_t> advance(static_cast<size_t>(batch_), 0);
            for (int64_t lane = 0; lane < batch_; ++lane) {
                const auto i = static_cast<size_t>(lane);
                if (active[i] && valid[i] >= attention_steps_) {
                    throw std::runtime_error("Fish Audio batched step cache exceeds capacity");
                }
                // Never write a lane's prefix rows: their keys must stay zero (an empty lane has valid 0).
                const int64_t row = std::min(std::max(valid[i], lead_rows_), attention_steps_ - 1);
                positions_host_[i] = static_cast<int32_t>(ends[i] + position_shift_);
                slots_host_[i] = static_cast<int32_t>(lane * capacity_ + row);
                if (active[i]) {
                    const size_t at = static_cast<size_t>(lane * attention_steps_ + row);
                    mask_scratch_[at] = visible;
                    ggml_backend_tensor_set_async(backend, mask_, &mask_scratch_[at], at * sizeof(ggml_fp16_t),
                                                  sizeof(ggml_fp16_t));
                    advance[i] = 1;
                }
            }
            ggml_backend_tensor_set_async(backend, positions_, positions_host_.data(), 0,
                                          positions_host_.size() * sizeof(int32_t));
            ggml_backend_tensor_set_async(backend, slots_, slots_host_.data(), 0, slots_host_.size() * sizeof(int32_t));
            profile.step_mask_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            timing_start = Clock::now();
            ggml_backend_tensor_set_async(backend, input_, inputs.data(), 0, inputs.size() * sizeof(float));
            profile.step_input_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            timing_start = Clock::now();
            const ggml_status status = core::compute_backend_graph(backend, graph_, nullptr, "fish_audio.ar.batch_step");
            profile.step_graph_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Fish Audio batched AR step graph compute failed");
            }
            cache_.advance_after_direct_append(advance);
            timing_start = Clock::now();
            out.logits.resize(static_cast<size_t>(batch_ * lm_rows_));
            out.hidden.resize(static_cast<size_t>(batch_ * config.dim));
            ggml_backend_tensor_get(logits_, out.logits.data(), 0, out.logits.size() * sizeof(float));
            ggml_backend_tensor_get(hidden_, out.hidden.data(), 0, out.hidden.size() * sizeof(float));
            profile.step_output_read_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
        }

        void prepare_attention(int64_t steps) {
            if (steps <= 0 || steps > capacity_) {
                throw std::runtime_error("Fish Audio batched step attention extent is out of range");
            }
            core::release_backend_graph_resources(runtime_->backend(), graph_, true);
            graph_ = nullptr;
            attention_steps_ = 0;
            graph_ctx_.reset();
            mask_buffer_.reset();
            // The mask has its own small buffer, sized for this extent; the KV state keeps its capacity.
            mask_ctx_.reset(ggml_init({ggml_tensor_overhead() * 2, nullptr, true}));
            if (mask_ctx_ == nullptr) {
                throw std::runtime_error("failed to initialize Fish Audio batched AR mask context");
            }
            mask_ = ggml_new_tensor_4d(mask_ctx_.get(), GGML_TYPE_F16, steps, 1, 1, batch_);
            mask_buffer_.reset(ggml_backend_alloc_ctx_tensors(mask_ctx_.get(), runtime_->backend()));
            if (mask_buffer_ == nullptr) {
                throw std::runtime_error("failed to allocate Fish Audio batched AR mask");
            }
            ggml_init_params graph_params{runtime_->graph_arena_bytes(), nullptr, true};
            graph_ctx_.reset(ggml_init(graph_params));
            if (graph_ctx_ == nullptr) {
                throw std::runtime_error("failed to initialize Fish Audio batched AR step context");
            }
            const auto & assets = runtime_->assets();
            const auto & config = assets.config.text;
            core::ModuleBuildContext ctx{graph_ctx_.get(), "fish_audio.ar.batch_step", runtime_->backend_type()};
            auto input = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({batch_, 1, config.dim}));
            input = core::wrap_tensor(ggml_cpy(ctx.ggml, input_, input.tensor), input.shape, input.type);
            auto * graph = ggml_new_graph_custom(graph_ctx_.get(), 65536, false);
            auto & constants = runtime_->slow_step_constants();
            constants.begin_graph();
            auto decoder = build_fish_static_decoder_batched(
                ctx,
                graph,
                input,
                core::wrap_tensor(positions_, core::TensorShape::from_dims({batch_}), GGML_TYPE_I32),
                bind_slow_weights(constants, runtime_->weights(), config),
                make_slow_decoder_config(config, runtime_->backend_type()),
                core::wrap_tensor(mask_, core::TensorShape::from_dims({batch_, 1, 1, steps}), GGML_TYPE_F16),
                core::wrap_tensor(slots_, core::TensorShape::from_dims({batch_}), GGML_TYPE_I32),
                cache_,
                assets.config.norm_fastlayer_input,
                lm_row_begin_,
                lm_rows_,
                shared_prefix_);
            ggml_set_output(decoder.hidden.tensor);
            ggml_set_output(decoder.logits.tensor);
            ggml_build_forward_expand(graph, decoder.logits.tensor);
            ggml_build_forward_expand(graph, decoder.hidden.tensor);
            constants.finish_graph();
            constants.ensure_uploaded();
            if (gallocr_ == nullptr ||
                !ggml_gallocr_reserve(gallocr_.get(), graph) ||
                !ggml_gallocr_alloc_graph(gallocr_.get(), graph)) {
                throw std::runtime_error("failed to allocate Fish Audio batched AR step tensors");
            }
            graph_ = graph;
            hidden_ = decoder.hidden.tensor;
            logits_ = decoder.logits.tensor;
            attention_steps_ = steps;
            mask_scratch_.assign(static_cast<size_t>(steps * batch_), ggml_fp32_to_fp16(-INFINITY));
        }

    private:
        std::shared_ptr<const FishDualARWeightsRuntime> runtime_;
        int64_t batch_ = 0;
        int64_t capacity_ = 0;
        ggml_type cache_type_ = GGML_TYPE_F16;
        const FishSharedPrefixKV * shared_prefix_ = nullptr;  // owned by the runtime, rebuilt with this graph
        uint64_t shared_generation_ = 0;
        int64_t position_shift_ = 0;
        int64_t lead_rows_ = 0;
        int64_t attention_steps_ = 0;
        int64_t lm_row_begin_ = 0;
        int64_t lm_rows_ = 0;
        std::unique_ptr<ggml_context, GgmlContextDeleter> state_ctx_;
        std::unique_ptr<ggml_context, GgmlContextDeleter> mask_ctx_;
        std::unique_ptr<ggml_context, GgmlContextDeleter> graph_ctx_;
        ggml_tensor * input_ = nullptr;
        ggml_tensor * positions_ = nullptr;
        ggml_tensor * slots_ = nullptr;
        ggml_tensor * mask_ = nullptr;
        ggml_tensor * hidden_ = nullptr;
        ggml_tensor * logits_ = nullptr;
        ggml_cgraph * graph_ = nullptr;
        runtime::TransformerBatchedKVCache cache_;
        std::vector<int32_t> positions_host_;
        std::vector<int32_t> slots_host_;
        std::vector<ggml_fp16_t> mask_scratch_;
        ggml_backend_buffer_ptr state_buffer_;
        ggml_backend_buffer_ptr mask_buffer_;
        ggml_gallocr_ptr gallocr_;
    };

    // The fast AR over `batch` lanes, all at the same codebook position (one shared RoPE position, per-lane cache
    // slots and mask rows), with the device sampler extended to B rows: the mask, slot and position update, the
    // embedding gather and an exact top-k per row run on the device; each lane's draw stays on the host.
    class BatchFastGraph {
    public:
        BatchFastGraph(std::shared_ptr<const FishDualARWeightsRuntime> runtime, int64_t batch)
            : runtime_(std::move(runtime)),
              batch_(batch) {
            ggml_init_params state_params{8ull * 1024ull * 1024ull, nullptr, true};
            state_ctx_.reset(ggml_init(state_params));
            ggml_init_params graph_params{runtime_->graph_arena_bytes(), nullptr, true};
            graph_ctx_.reset(ggml_init(graph_params));
            if (state_ctx_ == nullptr || graph_ctx_ == nullptr) {
                throw std::runtime_error("failed to initialize Fish Audio batched fast AR contexts");
            }
            const auto & config = runtime_->assets().config.fast;
            const auto & weights = runtime_->weights();
            const int64_t codebooks = config.num_codebooks;
            input_ = ggml_new_tensor_3d(state_ctx_.get(), GGML_TYPE_F32, config.dim, 1, batch_);
            position_ = ggml_new_tensor_1d(state_ctx_.get(), GGML_TYPE_I32, 1);
            slots_ = ggml_new_tensor_1d(state_ctx_.get(), GGML_TYPE_I32, batch_);
            mask_ = ggml_new_tensor_4d(state_ctx_.get(), GGML_TYPE_F16, codebooks, 1, 1, batch_);
            const ggml_type cache_type = fish_kv_cache_type(runtime_->backend_type());
            const auto shape = core::TensorShape::from_dims({batch_, codebooks, config.n_local_heads, config.head_dim});
            std::vector<core::TensorValue> keys;
            std::vector<core::TensorValue> values;
            for (size_t layer = 0; layer < weights.fast_layers.size(); ++layer) {
                for (auto * list : {&keys, &values}) {
                    list->push_back(core::wrap_tensor(
                        ggml_new_tensor_4d(
                            state_ctx_.get(), cache_type, config.head_dim, config.n_local_heads, codebooks, batch_),
                        shape,
                        cache_type));
                }
            }
            state_buffer_.reset(ggml_backend_alloc_ctx_tensors(state_ctx_.get(), runtime_->backend()));
            if (state_buffer_ == nullptr) {
                throw std::runtime_error("failed to allocate Fish Audio batched fast AR state tensors");
            }
            ggml_backend_buffer_clear(state_buffer_.get(), 0);
            runtime::TransformerKVCacheOptions cache_options;
            cache_options.lazy_import_scratch = true;
            cache_options.allow_bf16_storage = cache_type == GGML_TYPE_BF16;
            cache_options.allow_f16_storage = cache_type == GGML_TYPE_F16;
            cache_ = runtime::TransformerBatchedKVCache(
                codebooks, batch_, config.n_local_heads * config.head_dim, std::move(keys), std::move(values),
                cache_options);

            core::ModuleBuildContext ctx{graph_ctx_.get(), "fish_audio.ar.batch_fast", runtime_->backend_type()};
            auto input = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({batch_, 1, config.dim}));
            input = core::wrap_tensor(ggml_cpy(ctx.ggml, input_, input.tensor), input.shape, input.type);
            graph_ = ggml_new_graph_custom(graph_ctx_.get(), 32768, false);
            auto & constants = runtime_->fast_constants();
            constants.begin_graph();
            modules::CausalDecoderWeights decoder_weights;
            decoder_weights.stack.layers.reserve(weights.fast_layers.size());
            for (const auto & layer : weights.fast_layers) {
                decoder_weights.stack.layers.push_back(bind_fast_layer(constants, layer, config));
            }
            decoder_weights.final_norm = binding::norm_data(constants, weights.fast_norm);
            decoder_weights.lm_head = binding::linear_data(constants, weights.fast_output);
            auto decoder = build_fish_static_decoder_batched(
                ctx,
                graph_,
                input,
                core::wrap_tensor(position_, core::TensorShape::from_dims({1}), GGML_TYPE_I32),
                decoder_weights,
                make_fast_decoder_config(config, runtime_->backend_type()),
                core::wrap_tensor(mask_, core::TensorShape::from_dims({batch_, 1, 1, codebooks}), GGML_TYPE_F16),
                core::wrap_tensor(slots_, core::TensorShape::from_dims({batch_}), GGML_TYPE_I32),
                cache_,
                true);
            logits_ = decoder.logits.tensor;
            ggml_set_output(logits_);
            ggml_build_forward_expand(graph_, logits_);
            constants.finish_graph();
            constants.ensure_uploaded();
            gallocr_.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(runtime_->backend())));
            if (gallocr_ == nullptr ||
                !ggml_gallocr_reserve(gallocr_.get(), graph_) ||
                !ggml_gallocr_alloc_graph(gallocr_.get(), graph_)) {
                throw std::runtime_error("failed to allocate Fish Audio batched fast AR graph");
            }
            sampler_.reset(
                detail::hip_fast_sampler_create(static_cast<int32_t>(config.vocab_size), static_cast<int32_t>(batch_)));
            upload_fast_embeddings(sampler_.get(), *runtime_);
        }

        // Owned members free the buffer, the allocator, the sampler and the contexts, also when the constructor
        // throws part-way.
        ~BatchFastGraph() {
            core::release_backend_graph_resources(runtime_->backend(), graph_);
        }

        BatchFastGraph(const BatchFastGraph &) = delete;
        BatchFastGraph & operator=(const BatchFastGraph &) = delete;

        int64_t batch() const noexcept { return batch_; }

        // Codebook 0: every lane's slow hidden state ([batch, dim]) in, nothing read back.
        void run_initial_step(const std::vector<float> & inputs, FishARProfile & profile) {
            const auto & config = runtime_->assets().config.fast;
            if (static_cast<int64_t>(inputs.size()) != batch_ * config.dim) {
                throw std::runtime_error("Fish Audio batched fast AR input size mismatch");
            }
            ++profile.fast_runs;
            void * stream = core::backend_cuda_stream(runtime_->backend());
            auto timing_start = Clock::now();
            prepare(0, stream);
            profile.fast_mask_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            timing_start = Clock::now();
            ggml_backend_tensor_set_async(runtime_->backend(), input_, inputs.data(), 0, inputs.size() * sizeof(float));
            profile.fast_input_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            timing_start = Clock::now();
            const ggml_status status = ggml_backend_graph_compute_async(runtime_->backend(), graph_);
            profile.fast_graph_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Fish Audio batched fast AR graph compute failed");
            }
        }

        // Codebook `position`: gathers each lane's previous code, runs the graph and an exact top-k of `top_k` per
        // lane, and returns one result per lane (valid until the next call).
        const std::vector<detail::HipFastTopKResult> & run_topk_codes(
            const std::vector<int32_t> & codes, int64_t position, int top_k, FishARProfile & profile) {
            if (static_cast<int64_t>(codes.size()) != batch_) {
                throw std::runtime_error("Fish Audio batched fast AR code count mismatch");
            }
            ++profile.fast_runs;
            void * stream = core::backend_cuda_stream(runtime_->backend());
            auto timing_start = Clock::now();
            prepare(position, stream);
            profile.fast_mask_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            timing_start = Clock::now();
            detail::hip_fast_sampler_gather_embeddings(
                sampler_.get(), codes.data(), static_cast<int32_t>(batch_), static_cast<float *>(input_->data), stream);
            profile.fast_input_upload_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            // Graph, top-k and the result copy queued on one stream; one wait.
            timing_start = Clock::now();
            const ggml_status status = ggml_backend_graph_compute_async(runtime_->backend(), graph_);
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Fish Audio batched fast AR graph compute failed");
            }
            detail::hip_fast_sampler_topk_rows_on_stream(
                sampler_.get(), static_cast<const float *>(logits_->data), static_cast<int32_t>(batch_), top_k, stream);
            const detail::HipFastTopKResult * pinned = detail::hip_fast_sampler_wait(sampler_.get(), stream);
            profile.fast_graph_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            timing_start = Clock::now();
            results_.assign(pinned, pinned + batch_);
            profile.fast_output_read_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            return results_;
        }

    private:
        void prepare(int64_t position, void * stream) {
            detail::hip_fast_sampler_prepare_step_rows(
                sampler_.get(),
                static_cast<int32_t>(position),
                static_cast<int32_t>(runtime_->assets().config.fast.num_codebooks),
                static_cast<int32_t>(batch_),
                static_cast<int32_t *>(position_->data),
                mask_->data,
                static_cast<int32_t *>(slots_->data),
                stream);
        }

        std::shared_ptr<const FishDualARWeightsRuntime> runtime_;
        int64_t batch_ = 0;
        std::unique_ptr<ggml_context, GgmlContextDeleter> state_ctx_;
        std::unique_ptr<ggml_context, GgmlContextDeleter> graph_ctx_;
        ggml_tensor * input_ = nullptr;
        ggml_tensor * position_ = nullptr;
        ggml_tensor * slots_ = nullptr;
        ggml_tensor * mask_ = nullptr;
        ggml_tensor * logits_ = nullptr;
        ggml_cgraph * graph_ = nullptr;
        runtime::TransformerBatchedKVCache cache_;
        ggml_backend_buffer_ptr state_buffer_;
        ggml_gallocr_ptr gallocr_;
        std::unique_ptr<void, FishFastSamplerDeleter> sampler_;
        std::vector<detail::HipFastTopKResult> results_;
    };

    struct BatchLane {
        SampleState sample;
        std::vector<int32_t> frame;      // the frame sampled last: main token, then one code per codebook
        std::vector<int32_t> generated;  // frame-major codes kept so far
        int64_t frames = 0;              // frames sampled, the last one included
        bool active = false;
    };

    void ensure_batch_graphs(
        int64_t batch, int64_t capacity, const FishSharedPrefixKV * shared, FishARProfile & profile) {
        if (!batch_fast_graph_ || batch_fast_graph_->batch() != batch) {
            const auto build_start = Clock::now();
            batch_fast_graph_.reset();
            batch_fast_graph_ = std::make_unique<BatchFastGraph>(runtime_, batch);
            profile.graph_build_fast_ms += engine::debug::elapsed_ms(build_start, Clock::now());
        }
        const ggml_type desired_cache_type =
            (kv_cache_type_ == GGML_TYPE_Q8_0 && core::uses_ggml_cuda_or_hip_backend(runtime_->backend_type()))
                ? GGML_TYPE_Q8_0
                : fish_kv_cache_type(runtime_->backend_type());
        const bool shared_changed = batch_step_graph_ &&
            (batch_step_graph_->shared_prefix() != shared ||
             (shared != nullptr && batch_step_graph_->shared_generation() != shared->source_generation));
        if (!batch_step_graph_ || batch_step_graph_->batch() != batch || shared_changed ||
            batch_step_graph_->capacity() < capacity || batch_step_graph_->cache_type() != desired_cache_type) {
            const auto build_start = Clock::now();
            batch_step_graph_.reset();
            batch_step_graph_ = std::make_unique<BatchStepGraph>(runtime_, batch, capacity, desired_cache_type, shared);
            profile.graph_build_step_ms += engine::debug::elapsed_ms(build_start, Clock::now());
        }
        if (batch_step_graph_->attention_steps() != capacity) {
            const auto build_start = Clock::now();
            batch_step_graph_->prepare_attention(capacity);
            profile.graph_build_step_ms += engine::debug::elapsed_ms(build_start, Clock::now());
        }
    }

    // One frame for every active lane: each lane's main token on the host (its own SampleState), then the fast AR
    // for all lanes in lockstep, each lane drawing its codes from its own top-k on the host.
    void sample_frames_batch(
        const std::vector<std::vector<float>> & slow_logits,
        const std::vector<float> & slow_hidden,
        const std::vector<FishAudioGenerationOptions> & options,
        std::vector<BatchLane> & lanes,
        bool apply_ras,
        FishARProfile & profile,
        const std::vector<bool> * lane_mask = nullptr) {
        const auto & config = runtime_->assets().config;
        auto & fast = *batch_fast_graph_;
        const int64_t codebooks = config.fast.num_codebooks;
        std::vector<int32_t> codes(static_cast<size_t>(fast.batch()), 0);
        std::vector<size_t> fast_lanes;
        int top_k = 0;
        for (size_t lane = 0; lane < lanes.size(); ++lane) {
            if (lane_mask != nullptr && !(*lane_mask)[lane]) {
                continue;
            }
            auto & state = lanes[lane];
            if (!state.active) {
                continue;
            }
            state.frame.assign(static_cast<size_t>(codebooks + 1), 0);
            const int32_t main_token = sample_main_token(slow_logits[lane], options[lane], state.sample, apply_ras, profile);
            state.frame[0] = main_token;
            if (!is_semantic_token(config, main_token)) {
                continue;
            }
            codes[lane] = std::clamp<int32_t>(
                main_token - static_cast<int32_t>(config.semantic_start_token_id),
                0,
                static_cast<int32_t>(config.fast.vocab_size - 1));
            state.frame[1] = codes[lane];
            top_k = std::max(top_k, options[lane].top_k);
            fast_lanes.push_back(lane);
        }
        if (fast_lanes.empty()) {
            return;
        }
        fast.run_initial_step(slow_hidden, profile);
        for (int64_t codebook = 1; codebook < codebooks; ++codebook) {
            // An exact top-k is a prefix of a larger one, so one top-k of the largest top_k serves every lane.
            const auto & results = fast.run_topk_codes(codes, codebook, top_k, profile);
            const auto timing_start = Clock::now();
            for (const size_t lane : fast_lanes) {
                auto result = results[lane];
                result.count = std::min(result.count, static_cast<int32_t>(options[lane].top_k));
                codes[lane] = sample_from_hip_topk(
                    result,
                    static_cast<size_t>(config.fast.vocab_size),
                    options[lane].temperature,
                    options[lane].top_p,
                    lanes[lane].sample,
                    sampling_policy_);
                lanes[lane].frame[static_cast<size_t>(codebook + 1)] = codes[lane];
            }
            profile.sample_fast_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
        }
    }
#endif

#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
    // The fast-AR embedding table, as F32 rows, into a device sampler workspace.
    static void upload_fast_embeddings(void * sampler, const FishDualARWeightsRuntime & runtime) {
        const auto & config = runtime.assets().config.fast;
        std::vector<float> embedding_table(static_cast<size_t>(config.vocab_size * config.dim));
        for (int64_t row = 0; row < config.vocab_size; ++row) {
            copy_tensor_row_to_f32(
                runtime.weights().fast_embedding_host,
                row,
                config.dim,
                embedding_table.data() + static_cast<size_t>(row * config.dim));
        }
        detail::hip_fast_sampler_upload_embeddings(
            sampler,
            embedding_table.data(),
            static_cast<int32_t>(config.vocab_size),
            static_cast<int32_t>(config.dim));
    }
#endif

    const PrefixKVCache * ensure_prefix_cache(
        const FishAudioPrompt & prompt,
        int64_t prefix_steps,
        FishARProfile & profile) {
        auto tokens = extract_prefix_tokens(prompt, prefix_steps);
        if (prefix_cache_ &&
            prefix_cache_->steps == prefix_steps &&
            prefix_cache_->codebook_rows == prompt.codebook_rows &&
            prefix_cache_->tokens == tokens) {
            return prefix_cache_.get();
        }
        prefix_cache_.reset();
        const auto & config = runtime_->assets().config;
        const auto & text_cfg = config.text;
        auto cache = std::make_unique<PrefixKVCache>();
        cache->steps = prefix_steps;
        cache->codebook_rows = prompt.codebook_rows;
        cache->tokens = std::move(tokens);
        ggml_init_params state_params{8ull * 1024ull * 1024ull, nullptr, true};
        cache->ctx.reset(ggml_init(state_params));
        if (cache->ctx == nullptr) {
            throw std::runtime_error("failed to initialize Fish Audio prefix KV cache context");
        }
        const ggml_type cache_type = fish_kv_cache_type(runtime_->backend_type());
        const auto shape = core::TensorShape::from_dims({1, prefix_steps, text_cfg.n_local_heads, text_cfg.head_dim});
        const size_t num_layers = runtime_->weights().slow_layers.size();
        cache->keys.reserve(num_layers);
        cache->values.reserve(num_layers);
        for (size_t layer = 0; layer < num_layers; ++layer) {
            cache->keys.push_back(core::wrap_tensor(
                ggml_new_tensor_4d(cache->ctx.get(), cache_type, text_cfg.head_dim, text_cfg.n_local_heads, prefix_steps, 1),
                shape,
                cache_type));
            cache->values.push_back(core::wrap_tensor(
                ggml_new_tensor_4d(cache->ctx.get(), cache_type, text_cfg.head_dim, text_cfg.n_local_heads, prefix_steps, 1),
                shape,
                cache_type));
        }
        cache->buffer.reset(ggml_backend_alloc_ctx_tensors(cache->ctx.get(), runtime_->backend()));
        if (cache->buffer == nullptr) {
            throw std::runtime_error("failed to allocate Fish Audio prefix KV cache tensors");
        }
        auto timing_start = Clock::now();
        const auto embeddings = build_slow_embeddings_slice(
            config, runtime_->weights(), prompt.matrix.data(), prompt.steps, 0, prefix_steps);
        profile.slow_embedding_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
        timing_start = Clock::now();
        FishPrefillCacheTarget target{cache->keys, cache->values, 0};
        PrefillGraph prefill(runtime_, prefix_steps, std::move(target));
        profile.graph_build_prefill_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
        (void) prefill.run(embeddings, profile);
        prefix_cache_ = std::move(cache);
        ++prefix_generation_;
        return prefix_cache_.get();
    }

    // The batch's shared prefix once for all lanes (FishSharedPrefixKV): keys [head_dim, steps, kv_heads] and
    // transposed values [steps, head_dim, kv_heads] in F16, copied from the PrefixKVCache once per prefix.
    const FishSharedPrefixKV * ensure_shared_prefix(const PrefixKVCache & prefix, FishARProfile & profile) {
        if (shared_prefix_ && shared_prefix_->source_generation == prefix_generation_ &&
            shared_prefix_->prefix_steps == prefix.steps) {
            return shared_prefix_.get();
        }
#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
        // The step graph points at the old prefix: drop it first (it is rebuilt anyway) so it never dangles and
        // its memory is free for the new prefix.
        batch_step_graph_.reset();
#endif
        shared_prefix_.reset();
        const auto build_start = Clock::now();
        const auto & text = runtime_->assets().config.text;
        const int64_t dim = text.head_dim;
        const int64_t kv_heads = text.n_local_heads;
        const int64_t heads = text.n_head;
        const int64_t steps = prefix.steps;
        const size_t layers = prefix.keys.size();
        if (kv_heads <= 0 || heads % kv_heads != 0 || prefix.values.size() != layers ||
            layers != runtime_->weights().slow_layers.size()) {
            throw std::runtime_error("Fish Audio shared prefix needs whole query-head groups and every layer");
        }
        auto shared = std::make_unique<FishSharedPrefixKV>();
        shared->source_generation = prefix_generation_;
        shared->prefix_steps = steps;
        shared->group = heads / kv_heads;
        shared->ctx.reset(ggml_init({ggml_tensor_overhead() * (2 * layers + 8), nullptr, true}));
        if (shared->ctx == nullptr) {
            throw std::runtime_error("failed to initialize Fish Audio shared prefix context");
        }
        for (size_t layer = 0; layer < layers; ++layer) {
            shared->keys.push_back(core::wrap_tensor(
                ggml_new_tensor_3d(shared->ctx.get(), GGML_TYPE_F16, dim, steps, kv_heads),
                core::TensorShape::from_dims({kv_heads, steps, dim}),
                GGML_TYPE_F16));
            shared->values_t.push_back(core::wrap_tensor(
                ggml_new_tensor_3d(shared->ctx.get(), GGML_TYPE_F16, steps, dim, kv_heads),
                core::TensorShape::from_dims({kv_heads, dim, steps}),
                GGML_TYPE_F16));
        }
        shared->row_select = core::wrap_tensor(
            ggml_new_tensor_4d(shared->ctx.get(), GGML_TYPE_F32, shared->group, 1, heads, 1),
            core::TensorShape::from_dims({1, heads, 1, shared->group}),
            GGML_TYPE_F32);
        shared->row_index = core::wrap_tensor(
            ggml_new_tensor_1d(shared->ctx.get(), GGML_TYPE_I32, shared->group),
            core::TensorShape::from_dims({shared->group}),
            GGML_TYPE_I32);
        shared->buffer.reset(ggml_backend_alloc_ctx_tensors(shared->ctx.get(), runtime_->backend()));
        if (shared->buffer == nullptr) {
            throw std::runtime_error("failed to allocate Fish Audio shared prefix tensors");
        }
        std::vector<float> select(static_cast<size_t>(shared->group * heads));
        for (int64_t head = 0; head < heads; ++head) {
            for (int64_t row = 0; row < shared->group; ++row) {
                select[static_cast<size_t>(head * shared->group + row)] =
                    row == head % shared->group ? 0.0F : -std::numeric_limits<float>::infinity();
            }
        }
        ggml_backend_tensor_set(shared->row_select.tensor, select.data(), 0, select.size() * sizeof(float));
        std::vector<int32_t> row_index(static_cast<size_t>(shared->group));
        for (int64_t row = 0; row < shared->group; ++row) {
            row_index[static_cast<size_t>(row)] = static_cast<int32_t>(row);
        }
        ggml_backend_tensor_set(shared->row_index.tensor, row_index.data(), 0, row_index.size() * sizeof(int32_t));

        // The prefix cache is ggml ne [head_dim, kv_heads, steps, 1]: permute into the shared layouts.
        const size_t nodes = 4 * layers + 16;
        std::unique_ptr<ggml_context, GgmlContextDeleter> copy_ctx(ggml_init(
            {ggml_tensor_overhead() * nodes * 2 + ggml_graph_overhead_custom(nodes, false), nullptr, true}));
        if (copy_ctx == nullptr) {
            throw std::runtime_error("failed to initialize Fish Audio shared prefix copy context");
        }
        ggml_cgraph * graph = ggml_new_graph_custom(copy_ctx.get(), nodes, false);
        for (size_t layer = 0; layer < layers; ++layer) {
            ggml_tensor * key = ggml_permute(copy_ctx.get(), prefix.keys[layer].tensor, 0, 2, 1, 3);
            ggml_tensor * value = ggml_permute(copy_ctx.get(), prefix.values[layer].tensor, 1, 2, 0, 3);
            ggml_build_forward_expand(graph, ggml_cpy(copy_ctx.get(), key, shared->keys[layer].tensor));
            ggml_build_forward_expand(graph, ggml_cpy(copy_ctx.get(), value, shared->values_t[layer].tensor));
        }
        ggml_gallocr_ptr allocator(ggml_gallocr_new(ggml_backend_get_default_buffer_type(runtime_->backend())));
        if (allocator == nullptr || !ggml_gallocr_alloc_graph(allocator.get(), graph)) {
            throw std::runtime_error("failed to allocate Fish Audio shared prefix copy graph");
        }
        if (core::compute_backend_graph(runtime_->backend(), graph, nullptr, "fish_audio.ar.shared_prefix") !=
            GGML_STATUS_SUCCESS) {
            throw std::runtime_error("Fish Audio shared prefix copy failed");
        }
        ggml_backend_synchronize(runtime_->backend());
        profile.graph_build_prefill_ms += engine::debug::elapsed_ms(build_start, Clock::now());
        shared_prefix_ = std::move(shared);
        return shared_prefix_.get();
    }

    void ensure_prefill_graph(int64_t steps, FishARProfile & profile) {
        if (!prefill_graph_ || prefill_graph_->steps() != steps) {
            const auto build_start = Clock::now();
            if (!step_graph_) {
                throw std::runtime_error("Fish Audio AR prefill requires a step graph");
            }
            prefill_graph_ = std::make_unique<PrefillGraph>(runtime_, steps, step_graph_->prefill_target_cache());
            profile.graph_build_prefill_ms += engine::debug::elapsed_ms(build_start, Clock::now());
        }
    }

    void ensure_step_graph(int64_t cache_steps, FishARProfile & profile, bool semantic_head = false) {
        if (!step_graph_ || step_graph_->cache_steps() < cache_steps || step_graph_->semantic_head() != semantic_head) {
            const auto build_start = Clock::now();
            prefill_graph_.reset();
            step_graph_.reset();
            step_graph_ = std::make_unique<StepGraph>(runtime_, cache_steps, semantic_head);
            profile.graph_build_step_ms += engine::debug::elapsed_ms(build_start, Clock::now());
        } else if (step_graph_->attention_steps() != cache_steps) {
            const auto build_start = Clock::now();
            step_graph_->prepare_attention(cache_steps);
            profile.graph_build_step_ms += engine::debug::elapsed_ms(build_start, Clock::now());
        }
    }

    void ensure_fast_graph(FishARProfile & profile) {
        if (!fast_graph_) {
            const auto build_start = Clock::now();
            fast_graph_ = std::make_unique<FastGraph>(runtime_);
            profile.graph_build_fast_ms += engine::debug::elapsed_ms(build_start, Clock::now());
        }
    }

    // With the device fast path the slow step projects only onto the lm_head rows its sampler can pick.
    bool semantic_head_enabled() const {
#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
        return fast_graph_ != nullptr && fast_graph_->has_device_sampler();
#else
        return false;
#endif
    }

    int32_t im_end_id() const {
        return static_cast<int32_t>(runtime_->assets().config.im_end_token_id);
    }

    // Frame-major generated codes ([frames, codebooks]) as codebook-major FishDacCodes.
    engine::codecs::FishDacCodes codes_from_frames(const std::vector<int32_t> & frame_major) const {
        engine::codecs::FishDacCodes out;
        out.codebooks = runtime_->assets().config.fast.num_codebooks;
        out.frames = static_cast<int64_t>(frame_major.size()) / out.codebooks;
        out.codes.assign(static_cast<size_t>(out.codebooks * out.frames), 0);
        for (int64_t frame_index = 0; frame_index < out.frames; ++frame_index) {
            for (int64_t codebook = 0; codebook < out.codebooks; ++codebook) {
                out.codes[static_cast<size_t>(codebook * out.frames + frame_index)] =
                    frame_major[static_cast<size_t>(frame_index * out.codebooks + codebook)];
            }
        }
        return out;
    }

    void append_frame(std::vector<int32_t> & out, const std::vector<int32_t> & frame) const {
        if (static_cast<int64_t>(frame.size()) != runtime_->assets().config.fast.num_codebooks + 1) {
            throw std::runtime_error("Fish Audio generated frame shape mismatch");
        }
        out.insert(out.end(), frame.begin() + 1, frame.end());
    }

    // The frame's semantic (main) token from the slow step's logits, with repetition-aware sampling: a semantic
    // token repeated within the last kRasWindow is replaced by a draw at the RAS high temperature and top-p.
    int32_t sample_main_token(
        const std::vector<float> & slow_logits,
        const FishAudioGenerationOptions & options,
        SampleState & sample,
        bool apply_ras,
        FishARProfile & profile) {
        const auto & config = runtime_->assets().config;
        const int32_t eos_id = im_end_id();
        auto timing_start = Clock::now();
        const int64_t begin = std::max<int64_t>(0, config.semantic_start_token_id);
        const int64_t end = std::min<int64_t>(static_cast<int64_t>(slow_logits.size()) - 1, config.semantic_end_token_id);
        std::vector<int32_t> order;
        order.reserve(static_cast<size_t>(std::max<int64_t>(0, end - begin + 2)));
        float max_logit = -std::numeric_limits<float>::infinity();
        const auto push_if_finite = [&](int64_t idx) {
            const float logit = slow_logits[static_cast<size_t>(idx)];
            if (std::isfinite(logit)) {
                order.push_back(static_cast<int32_t>(idx));
                max_logit = std::max(max_logit, logit);
            }
        };
        if (eos_id >= 0 && static_cast<size_t>(eos_id) < slow_logits.size() && eos_id < begin) {
            push_if_finite(eos_id);
        }
        for (int64_t i = begin; i <= end; ++i) {
            push_if_finite(i);
        }
        if (eos_id >= 0 && static_cast<size_t>(eos_id) < slow_logits.size() && eos_id > end) {
            push_if_finite(eos_id);
        }
        double denom = 0.0;
        for (const int32_t index : order) {
            denom += std::exp(slow_logits[static_cast<size_t>(index)] - max_logit);
        }
        if (denom <= 0.0) {
            throw std::runtime_error("Fish Audio sampling logits produced zero probability mass");
        }
        const size_t candidate_count = std::min(order.size(), static_cast<size_t>(std::max(options.top_k, 1)));
        const auto by_logit_desc = [&](int32_t lhs, int32_t rhs) {
            return slow_logits[static_cast<size_t>(lhs)] > slow_logits[static_cast<size_t>(rhs)];
        };
        if (candidate_count < order.size()) {
            std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(candidate_count), order.end(), by_logit_desc);
            order.resize(candidate_count);
        } else {
            std::sort(order.begin(), order.end(), by_logit_desc);
        }
        profile.sample_bias_ms += engine::debug::elapsed_ms(timing_start, Clock::now());

        const auto build_dist = [&](float temperature, float top_p) -> SampleDistribution {
            double cumulative = 0.0;
            std::vector<SampleCandidate> kept;
            kept.reserve(order.size());
            for (size_t i = 0; i < order.size(); ++i) {
                const int32_t index = order[i];
                const float prob = static_cast<float>(std::exp(slow_logits[static_cast<size_t>(index)] - max_logit) / denom);
                cumulative += prob;
                if (!(cumulative > static_cast<double>(top_p) && i != 0)) {
                    kept.push_back({index, 0.0F});
                }
            }
            float filtered_max = -std::numeric_limits<float>::infinity();
            const float temperature_scale = std::max(temperature, 1.0e-5F);
            for (const auto & candidate : kept) {
                filtered_max = std::max(filtered_max, slow_logits[static_cast<size_t>(candidate.index)] / temperature_scale);
            }
            double filtered_denom = 0.0;
            for (auto & candidate : kept) {
                candidate.probability =
                    std::exp(slow_logits[static_cast<size_t>(candidate.index)] / temperature_scale - filtered_max);
                filtered_denom += candidate.probability;
            }
            if (filtered_denom <= 0.0) {
                throw std::runtime_error("Fish Audio sampling filter produced zero probability mass");
            }
            for (auto & candidate : kept) {
                candidate.probability = static_cast<float>(static_cast<double>(candidate.probability) / filtered_denom);
            }
            return {slow_logits.size(), std::move(kept)};
        };

        timing_start = Clock::now();
        int32_t main_token = sample_from_distribution(
            build_dist(options.temperature, options.top_p), sample, sampling_policy_);
        profile.sample_main_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
        timing_start = Clock::now();
        const int32_t high_token = sample_from_distribution(
            build_dist(kRasHighTemperature, kRasHighTopP), sample, sampling_policy_);
        profile.sample_high_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
        if (apply_ras && is_semantic_token(config, main_token) &&
            std::find(sample.previous_main.begin(), sample.previous_main.end(), main_token) != sample.previous_main.end()) {
            main_token = high_token;
        }
        std::rotate(sample.previous_main.begin(), sample.previous_main.begin() + 1, sample.previous_main.end());
        sample.previous_main.back() = main_token;
        return main_token;
    }

    std::vector<int32_t> sample_frame(
        const std::vector<float> & slow_logits,
        const std::vector<float> & slow_hidden,
        const FishAudioGenerationOptions & options,
        SampleState & sample,
        bool apply_ras,
        FishARProfile & profile) {
        const auto & config = runtime_->assets().config;
        const auto & weights = runtime_->weights();
        const int32_t main_token = sample_main_token(slow_logits, options, sample, apply_ras, profile);
        auto timing_start = Clock::now();

        std::vector<int32_t> frame(static_cast<size_t>(config.fast.num_codebooks + 1), 0);
        frame[0] = main_token;
        if (!is_semantic_token(config, main_token)) {
            return frame;
        }
#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
        const bool hip_resident_fast_path =
            fast_graph_->has_device_sampler() &&
            options.top_k > 0 && options.top_k <= detail::kHipFastSamplerMaxTopK;
        if (hip_resident_fast_path) {
            fast_graph_->run_initial_step(slow_hidden, profile);
        } else
#endif
        {
            (void) fast_graph_->run(slow_hidden, 0, profile);
        }
        int32_t code = std::clamp<int32_t>(
            main_token - static_cast<int32_t>(config.semantic_start_token_id),
            0,
            static_cast<int32_t>(config.fast.vocab_size - 1));
        frame[1] = code;
        for (int64_t codebook = 1; codebook < config.fast.num_codebooks; ++codebook) {
#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
            if (hip_resident_fast_path) {
                const auto topk = fast_graph_->run_topk_code(code, codebook, options.top_k, profile);
                timing_start = Clock::now();
                code = sample_from_hip_topk(
                    topk,
                    static_cast<size_t>(config.fast.vocab_size),
                    options.temperature,
                    options.top_p,
                    sample,
                    sampling_policy_);
                profile.sample_fast_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            } else
#endif
            {
                timing_start = Clock::now();
                const auto embedding = build_fast_embedding(config, weights, code);
                profile.fast_embedding_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
                const auto logits = fast_graph_->run(embedding, codebook, profile);
                timing_start = Clock::now();
                code = sample_from_logits(
                    logits,
                    options.temperature,
                    options.top_p,
                    options.top_k,
                    sample,
                    sampling_policy_);
                profile.sample_fast_ms += engine::debug::elapsed_ms(timing_start, Clock::now());
            }
            frame[static_cast<size_t>(codebook + 1)] = code;
        }
        return frame;
    }

    void log_profile(const FishARProfile & profile) const {
        engine::debug::timing_log_scalar("fish_audio.ar.profile.graph_build_prefill_ms", profile.graph_build_prefill_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.graph_build_step_ms", profile.graph_build_step_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.graph_build_fast_ms", profile.graph_build_fast_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.slow_embedding_ms", profile.slow_embedding_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.fast_embedding_ms", profile.fast_embedding_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.prefill_input_upload_ms", profile.prefill_input_upload_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.prefill_graph_ms", profile.prefill_graph_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.prefill_output_read_ms", profile.prefill_output_read_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.step_input_upload_ms", profile.step_input_upload_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.step_mask_upload_ms", profile.step_mask_upload_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.step_graph_ms", profile.step_graph_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.step_output_read_ms", profile.step_output_read_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.fast_input_upload_ms", profile.fast_input_upload_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.fast_mask_upload_ms", profile.fast_mask_upload_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.fast_graph_ms", profile.fast_graph_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.fast_output_read_ms", profile.fast_output_read_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.sample_bias_ms", profile.sample_bias_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.sample_main_ms", profile.sample_main_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.sample_high_ms", profile.sample_high_ms);
        engine::debug::timing_log_scalar("fish_audio.ar.profile.sample_fast_ms", profile.sample_fast_ms);
        engine::debug::trace_log_scalar("fish_audio.ar.profile.prefill_runs", profile.prefill_runs);
        engine::debug::trace_log_scalar("fish_audio.ar.profile.prefill_lanes", profile.prefill_lanes);
        engine::debug::trace_log_scalar("fish_audio.ar.profile.step_runs", profile.step_runs);
        engine::debug::trace_log_scalar("fish_audio.ar.profile.fast_runs", profile.fast_runs);
        engine::debug::trace_log_scalar("fish_audio.ar.profile.generated_frames", profile.generated_frames);
    }

    std::shared_ptr<const FishDualARWeightsRuntime> runtime_;
    sampling::TorchCudaSamplingPolicy sampling_policy_;
    std::unique_ptr<PrefillGraph> prefill_graph_;
    std::unique_ptr<PrefixKVCache> prefix_cache_;
    uint64_t prefix_generation_ = 0;
    std::unique_ptr<FishSharedPrefixKV> shared_prefix_;
    bool shared_prefix_enabled_ = true;
    bool group_prefill_enabled_ = true;
    std::unique_ptr<StepGraph> step_graph_;
    std::unique_ptr<FastGraph> fast_graph_;
#ifdef ENGINE_HAS_HIP_FISH_FAST_SAMPLER
    std::unique_ptr<BatchStepGraph> batch_step_graph_;
    std::unique_ptr<BatchFastGraph> batch_fast_graph_;
#endif
    int64_t max_batch_ = FishAudioDualARRuntime::kDefaultMaxBatch;
    ggml_type kv_cache_type_ = GGML_TYPE_F16;
};

FishAudioDualARRuntime::FishAudioDualARRuntime(
    std::shared_ptr<const FishAudioAssets> assets,
    core::BackendConfig backend,
    int threads,
    size_t graph_arena_bytes,
    size_t weight_context_bytes,
    assets::TensorStorageType weight_storage_type)
    : impl_(std::make_unique<Impl>(
          std::move(assets),
          backend,
          threads,
          graph_arena_bytes,
          weight_context_bytes,
          weight_storage_type)) {}

FishAudioDualARRuntime::~FishAudioDualARRuntime() = default;

engine::codecs::FishDacCodes FishAudioDualARRuntime::generate(
    const FishAudioPrompt & prompt,
    const FishAudioGenerationOptions & options,
    const std::function<void(const std::vector<int32_t> &)> & on_frame) {
    return impl_->generate(prompt, options, on_frame);
}

void FishAudioDualARRuntime::release_runtime_graphs() {
    impl_->release_runtime_graphs();
}

void FishAudioDualARRuntime::set_max_batch(int64_t max_batch) {
    impl_->set_max_batch(max_batch);
}

int64_t FishAudioDualARRuntime::max_batch() const noexcept {
    return impl_->max_batch();
}

void FishAudioDualARRuntime::set_kv_cache_type(ggml_type type) {
    impl_->set_kv_cache_type(type);
}

void FishAudioDualARRuntime::set_shared_prefix(bool enabled) {
    impl_->set_shared_prefix(enabled);
}

void FishAudioDualARRuntime::set_group_prefill(bool enabled) {
    impl_->set_group_prefill(enabled);
}

bool FishAudioDualARRuntime::supports_batch(const FishAudioGenerationOptions & options) const {
    return impl_->supports_batch(options);
}

std::vector<engine::codecs::FishDacCodes> FishAudioDualARRuntime::generate_batch(
    const std::vector<FishAudioPrompt> & prompts,
    const std::vector<FishAudioGenerationOptions> & options,
    const std::function<void(size_t, const engine::codecs::FishDacCodes &)> & on_done) {
    return impl_->generate_batch(prompts, options, on_done);
}

}  // namespace engine::models::fish_audio
