#include "engine/models/fish_audio/generator.h"

#include "engine/framework/debug/profiler.h"
#include "engine/framework/runtime/session.h"

#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace engine::models::fish_audio {
namespace {

using Clock = std::chrono::steady_clock;

}  // namespace

FishAudioGenerator::FishAudioGenerator(
    std::shared_ptr<const FishAudioAssets> assets,
    std::unique_ptr<FishAudioDualARRuntime> ar,
    std::unique_ptr<engine::codecs::FishDacCodecRuntime> codec)
    : assets_(std::move(assets)),
      tokenizer_(assets_),
      prompt_builder_(assets_, tokenizer_),
      ar_(std::move(ar)),
      codec_(std::move(codec)) {
    if (assets_ == nullptr || ar_ == nullptr || codec_ == nullptr) {
        throw std::runtime_error("Fish Audio generator requires assets, AR runtime, and codec runtime");
    }
}

FishAudioGenerator::~FishAudioGenerator() = default;

engine::codecs::FishDacCodes FishAudioGenerator::encode_reference(const runtime::AudioBuffer & audio) {
    auto codes = codec_->encode_codes(audio);
    codec_->release_encode_graph();
    return codes;
}

FishAudioGenerationResult FishAudioGenerator::generate(
    const FishAudioRequest & request,
    const std::vector<engine::codecs::FishDacCodes> & reference_codes,
    const std::optional<FishAudioConversationTurn> & previous_turn,
    bool mem_saver,
    bool streaming,
    const std::function<void(const runtime::AudioBuffer &)> & on_audio) {
    engine::debug::trace_log_scalar("fish_audio.request.has_reference", !request.references.empty());
    engine::debug::trace_log_scalar("fish_audio.request.reference_count", static_cast<int64_t>(request.references.size()));
    engine::debug::trace_log_scalar("fish_audio.request.text_chars", static_cast<int64_t>(request.text.size()));
    engine::debug::trace_log_scalar("fish_audio.request.has_previous_turn", previous_turn.has_value());
    engine::debug::trace_log_scalar("fish_audio.sampler.seed", request.generation.seed);
    const auto prompt_start = Clock::now();
    const auto prompt = prompt_builder_.build(request, reference_codes, previous_turn);
    engine::debug::timing_log_scalar(
        "fish_audio.prompt_build_ms",
        engine::debug::elapsed_ms(prompt_start, Clock::now()));

    const auto ar_start = Clock::now();
    FishAudioGenerationResult result;
    double decode_ms = 0.0;
    double callback_ms = 0.0;
    std::function<void(const std::vector<int32_t> &)> on_frame;
    const bool windowed = codec_window_frames_ > 0;
    std::unique_ptr<engine::codecs::FishDacOverlappedDecode> overlapped;
    if (!streaming && windowed && codec_overlap_) {
        // Decode each window on a worker as soon as the AR model has produced it.
        overlapped = std::make_unique<engine::codecs::FishDacOverlappedDecode>(
            *codec_, assets_->config.fast.num_codebooks, codec_window_frames_);
        on_frame = [&](const std::vector<int32_t> & frame) { overlapped->push(frame.data()); };
    }
    if (streaming) {
        codec_->reset_decode_stream();
        on_frame = [&](const std::vector<int32_t> & frame) {
            const auto start = Clock::now();
            engine::codecs::FishDacCodes codes;
            codes.frames = 1;
            codes.codebooks = static_cast<int64_t>(frame.size());
            codes.codes = frame;
            auto audio = codec_->decode_stream(codes);
            decode_ms += engine::debug::elapsed_ms(start, Clock::now());
            runtime::append_audio_buffer(result.audio, audio);
            if (on_audio) on_audio(audio);
            callback_ms += engine::debug::elapsed_ms(start, Clock::now());
        };
    }
    result.codes = ar_->generate(prompt, request.generation, on_frame);
    engine::debug::trace_log_scalar("fish_audio.generated.frames", result.codes.frames);
    engine::debug::trace_log_scalar("fish_audio.generated.codebooks", result.codes.codebooks);
    engine::debug::timing_log_scalar(
        "fish_audio.ar_generate_ms",
        engine::debug::elapsed_ms(ar_start, Clock::now()) - callback_ms);

    const auto decode_start = Clock::now();
    if (overlapped) {
        // The AR model publishes exactly the frames it returns; only the last
        // windows are left to decode here.
        if (overlapped->frames() != result.codes.frames) {
            throw std::runtime_error("Fish Audio overlapped codec decode lost frames");
        }
        result.audio = overlapped->finish();
        overlapped.reset();
        decode_ms = engine::debug::elapsed_ms(decode_start, Clock::now());
    } else if (!streaming) {
        // The windowed decode keeps device memory bounded by the window; the
        // whole-generation graph grows with the frame count.
        result.audio = windowed ? codec_->decode_codes_windowed(result.codes, codec_window_frames_)
                                : codec_->decode_codes(result.codes);
        decode_ms = engine::debug::elapsed_ms(decode_start, Clock::now());
    }
    engine::debug::timing_log_scalar(
        "fish_audio.codec_decode_ms",
        decode_ms);
    // The window graph is small and reused by the next take; the whole-generation graph is not.
    if (!streaming && (!windowed || mem_saver)) codec_->release_runtime_graphs();
    if (mem_saver) {
        ar_->release_runtime_graphs();
    }
    return result;
}

bool FishAudioGenerator::supports_batch(const FishAudioGenerationOptions & options) const {
    return ar_->supports_batch(options);
}

void FishAudioGenerator::generate_batch(
    const std::vector<FishAudioBatchItem> & items,
    bool mem_saver,
    const std::function<void(size_t, FishAudioGenerationResult)> & on_result) {
    engine::debug::trace_log_scalar("fish_audio.batch.requests", static_cast<int64_t>(items.size()));
    const auto prompt_start = Clock::now();
    std::vector<FishAudioPrompt> prompts;
    std::vector<FishAudioGenerationOptions> options;
    prompts.reserve(items.size());
    options.reserve(items.size());
    for (const auto & item : items) {
        prompts.push_back(prompt_builder_.build(item.request, item.reference_codes, item.previous_turn));
        options.push_back(item.request.generation);
    }
    engine::debug::timing_log_scalar(
        "fish_audio.prompt_build_ms",
        engine::debug::elapsed_ms(prompt_start, Clock::now()));

    if (codec_overlap_) {
        generate_batch_overlapped(prompts, options, mem_saver, on_result);
        return;
    }

    // Each sequence is decoded as it ends, between batched steps, like the offline path of generate() without the
    // overlapped decode: the whole generation in one graph, or in windows when a window is set.
    const bool windowed = codec_window_frames_ > 0;
    double decode_ms = 0.0;
    double callback_ms = 0.0;
    const auto ar_start = Clock::now();
    ar_->generate_batch(prompts, options, [&](size_t index, const engine::codecs::FishDacCodes & codes) {
        const auto decode_start = Clock::now();
        FishAudioGenerationResult result;
        result.codes = codes;
        result.audio = windowed ? codec_->decode_codes_windowed(result.codes, codec_window_frames_)
                                : codec_->decode_codes(result.codes);
        // The whole-generation graph grows with the frame count; release it before the batch goes on.
        if (!windowed || mem_saver) codec_->release_runtime_graphs();
        decode_ms += engine::debug::elapsed_ms(decode_start, Clock::now());
        on_result(index, std::move(result));
        callback_ms += engine::debug::elapsed_ms(decode_start, Clock::now());
    });
    engine::debug::timing_log_scalar(
        "fish_audio.ar_generate_ms",
        engine::debug::elapsed_ms(ar_start, Clock::now()) - callback_ms);
    engine::debug::timing_log_scalar("fish_audio.codec_decode_ms", decode_ms);
    if (mem_saver) {
        ar_->release_runtime_graphs();
    }
}

// generate_batch() with codec_overlap: a sequence's codes go to a worker thread as soon as the sequence ends, and
// the batched AR steps go on while the worker decodes them. The codec runtime has its own execution context
// (backend and stream), the same split the single-sequence overlapped decode relies on, and only the worker uses
// it until the batch ends. Decoded results are handed to on_result on this thread: at the next sequence end and
// after the AR loop, so the caller's callback never runs on the worker.
void FishAudioGenerator::generate_batch_overlapped(
    const std::vector<FishAudioPrompt> & prompts,
    const std::vector<FishAudioGenerationOptions> & options,
    bool mem_saver,
    const std::function<void(size_t, FishAudioGenerationResult)> & on_result) {
    struct Shared {
        std::mutex mutex;
        std::condition_variable wake;
        std::deque<std::pair<size_t, engine::codecs::FishDacCodes>> todo;
        std::vector<std::pair<size_t, FishAudioGenerationResult>> ready;
        bool done = false;
        bool cancelled = false;
        std::exception_ptr error;
        double decode_ms = 0.0;
    } shared;

    const bool windowed = codec_window_frames_ > 0;
    const int64_t window = codec_window_frames_;
    std::thread worker([&shared, this, windowed, window, mem_saver] {
        for (;;) {
            std::pair<size_t, engine::codecs::FishDacCodes> job;
            {
                std::unique_lock<std::mutex> lock(shared.mutex);
                shared.wake.wait(lock, [&] { return shared.cancelled || shared.done || !shared.todo.empty(); });
                if (shared.cancelled || shared.error || shared.todo.empty()) {
                    return;  // cancelled, failed, or done and drained
                }
                job = std::move(shared.todo.front());
                shared.todo.pop_front();
            }
            try {
                const auto decode_start = Clock::now();
                FishAudioGenerationResult result;
                result.codes = std::move(job.second);
                result.audio = windowed ? codec_->decode_codes_windowed(result.codes, window)
                                        : codec_->decode_codes(result.codes);
                // The whole-generation graph grows with the frame count; release it before the next sequence.
                if (!windowed || mem_saver) codec_->release_runtime_graphs();
                const double ms = engine::debug::elapsed_ms(decode_start, Clock::now());
                std::lock_guard<std::mutex> lock(shared.mutex);
                shared.ready.emplace_back(job.first, std::move(result));
                shared.decode_ms += ms;
            } catch (...) {
                std::lock_guard<std::mutex> lock(shared.mutex);
                shared.error = std::current_exception();
                shared.todo.clear();
                return;
            }
        }
    });
    // Stops and joins the worker on every exit, an exception from the AR loop included.
    struct JoinWorker {
        Shared & shared;
        std::thread & worker;
        ~JoinWorker() {
            {
                std::lock_guard<std::mutex> lock(shared.mutex);
                shared.cancelled = true;
            }
            shared.wake.notify_all();
            if (worker.joinable()) worker.join();
        }
    } join_worker{shared, worker};

    double deliver_ms = 0.0;
    const auto deliver = [&] {
        std::vector<std::pair<size_t, FishAudioGenerationResult>> ready;
        {
            std::lock_guard<std::mutex> lock(shared.mutex);
            if (shared.error) std::rethrow_exception(shared.error);
            ready.swap(shared.ready);
        }
        const auto start = Clock::now();
        for (auto & item : ready) {
            on_result(item.first, std::move(item.second));
        }
        deliver_ms += engine::debug::elapsed_ms(start, Clock::now());
    };

    const auto ar_start = Clock::now();
    ar_->generate_batch(prompts, options, [&](size_t index, const engine::codecs::FishDacCodes & codes) {
        {
            std::lock_guard<std::mutex> lock(shared.mutex);
            if (shared.error) std::rethrow_exception(shared.error);
            shared.todo.emplace_back(index, codes);
        }
        shared.wake.notify_one();
        deliver();
    });
    const double ar_ms = engine::debug::elapsed_ms(ar_start, Clock::now()) - deliver_ms;

    // The AR loop is done: let the worker drain the queue, then hand over what is left.
    const auto wait_start = Clock::now();
    {
        std::lock_guard<std::mutex> lock(shared.mutex);
        shared.done = true;
    }
    shared.wake.notify_all();
    worker.join();
    const double wait_ms = engine::debug::elapsed_ms(wait_start, Clock::now());
    deliver();

    engine::debug::timing_log_scalar("fish_audio.ar_generate_ms", ar_ms);
    // Worker time, mostly hidden behind the AR steps; codec_wait_ms is what was left after the AR loop.
    engine::debug::timing_log_scalar("fish_audio.codec_decode_ms", shared.decode_ms);
    engine::debug::timing_log_scalar("fish_audio.codec_wait_ms", wait_ms);
    if (mem_saver) {
        ar_->release_runtime_graphs();
    }
}

void FishAudioGenerator::set_max_batch(int64_t max_batch) {
    ar_->set_max_batch(max_batch);
}

void FishAudioGenerator::set_kv_cache_type(ggml_type type) {
    ar_->set_kv_cache_type(type);
}

void FishAudioGenerator::set_shared_prefix(bool enabled) {
    ar_->set_shared_prefix(enabled);
}

void FishAudioGenerator::set_group_prefill(bool enabled) {
    ar_->set_group_prefill(enabled);
}

void FishAudioGenerator::set_codec_window_frames(int64_t frames) {
    if (frames < 0) {
        throw std::runtime_error("Fish Audio codec_window_frames must be zero or positive");
    }
    codec_window_frames_ = frames;
}

}  // namespace engine::models::fish_audio
