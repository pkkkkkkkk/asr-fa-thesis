#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

struct mtmd_input_chunk;

// Direct zero-copy POSIX SharedMemory + AF_UNIX socket client to the
// eight-process resident midpoint NPU worker pool (frames 100..800).
class mtmd_npu_bridge {
public:
    struct worker_handle {
        int      frames     = 0;
        int      tokens     = 0;
        int      sock_fd    = -1;
        int      shm_fd     = -1;
        void   * shm_ptr    = nullptr;
        size_t   shm_size   = 0;
        size_t   in_bytes   = 0;
        size_t   out_offset = 0;
        size_t   out_bytes  = 0;
        bool     failed     = false;
        uint64_t next_seq   = 1;
        int      pid        = 0;
    };

    mtmd_npu_bridge() = default;
    ~mtmd_npu_bridge();

    mtmd_npu_bridge(const mtmd_npu_bridge &) = delete;
    mtmd_npu_bridge & operator=(const mtmd_npu_bridge &) = delete;

    // Load manifest.json, mmap all worker SHM segments, and connect all worker UNIX sockets.
    // Returns true on success; populates err_out on failure.
    bool init(const std::string & manifest_path, const std::string & mmproj_path, std::string & err_out);

    void close();
    // Called only when destroying the prefetcher, before closing any handles.
    void interrupt();
    std::chrono::milliseconds timeout() const { return timeout_; }

    bool   is_ready()     const { return ready_; }
    int    n_mel()        const { return n_mel_; }
    int    n_embd()       const { return n_embd_; }
    size_t worker_count() const { return workers_.size(); }

    // Synchronous encode of one padded [1, 128, frames] FP32 Mel window into out_embd ([tokens, 2048]).
    // Thread-safe: serializes access to the NPU hardware pool via internal mutex.
    bool encode_window(int                  frames,
                       const float        * mel_data,
                       size_t               mel_floats,
                       std::vector<float> & out_embd,
                       double             * wall_ms_out = nullptr,
                       std::string        * err_out     = nullptr);

private:
    void close_locked();
    bool ready_  = false;
    int  n_mel_  = 128;
    int  n_embd_ = 2048;
    std::timed_mutex io_mtx_;
    std::chrono::milliseconds timeout_{5000};
    std::atomic<bool> interrupted_{false};
    std::unordered_map<int, worker_handle> workers_;
};

// Single-slot asynchronous cross-device audio prefetcher backed by one persistent worker thread.
// Owns its own input copy and output buffer so the main thread's image_embd_v and llama_decode()
// on GPU never race with background NPU execution.
class mtmd_audio_prefetcher {
public:
    explicit mtmd_audio_prefetcher(mtmd_npu_bridge * bridge);
    ~mtmd_audio_prefetcher();

    mtmd_audio_prefetcher(const mtmd_audio_prefetcher &) = delete;
    mtmd_audio_prefetcher & operator=(const mtmd_audio_prefetcher &) = delete;

    // Submit one audio window asynchronously. Copies mel_data into private slot buffer
    // before returning so the caller's chunk memory is never touched by the worker thread.
    // If the same chunk_key is already in-flight or ready, this is a no-op returning true.
    bool submit(const mtmd_input_chunk * chunk_key,
                int                      frames,
                const float            * mel_data,
                size_t                   mel_floats,
                size_t                   expected_tokens,
                uint64_t                 generation);

    // Retrieve prefetched embedding if chunk_key and generation match the active slot.
    // Returns:
    //   1 : prefetch hit and succeeded (out_embd swapped in O(1); wait_ms_out & npu_ms_out set)
    //   0 : prefetch miss (no active slot or different chunk_key/generation)
    //  -1 : prefetch hit but NPU encode failed
    int take(const mtmd_input_chunk * chunk_key,
             uint64_t                 generation,
             std::vector<float>     & out_embd,
             double                 & wait_ms_out,
             double                 & npu_ms_out);

    // Invalidate immediately. A running job retains its buffers until it returns.
    void cancel(uint64_t generation = 0);

private:
    enum class slot_state {
        IDLE,
        PENDING,
        RUNNING,
        READY,
    };

    void worker_loop();

    mtmd_npu_bridge * bridge_ = nullptr;
    std::mutex mtx_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    bool stop_ = false;
    std::thread thread_;

    slot_state               state_           = slot_state::IDLE;
    const mtmd_input_chunk * key_             = nullptr;
    uint64_t                 generation_     = 0;
    int                      frames_          = 0;
    size_t                   expected_tokens_ = 0;
    std::vector<float>       in_mel_;
    std::vector<float>       out_embd_;
    bool                     ok_              = false;
    double                   npu_ms_          = 0.0;
    std::string              err_;
};
