#include "mtmd-npu-bridge.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>

#if defined(__linux__)
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#endif

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

static double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

#if defined(__linux__)
static bool write_all(int fd, const void * buf, size_t n) {
    const uint8_t * p = static_cast<const uint8_t *>(buf);
    size_t sent = 0;
    while (sent < n) {
        ssize_t r = ::send(fd, p + sent, n - sent, MSG_NOSIGNAL);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (r == 0) {
            return false;
        }
        sent += static_cast<size_t>(r);
    }
    return true;
}

static bool read_all(int fd, void * buf, size_t n) {
    uint8_t * p = static_cast<uint8_t *>(buf);
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::read(fd, p + got, n - got);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (r == 0) {
            return false;
        }
        got += static_cast<size_t>(r);
    }
    return true;
}
#endif

mtmd_npu_bridge::~mtmd_npu_bridge() {
    close();
}

void mtmd_npu_bridge::close() {
    std::lock_guard<std::mutex> lock(io_mtx_);
#if defined(__linux__)
    for (auto & kv : workers_) {
        auto & w = kv.second;
        if (w.sock_fd >= 0) {
            ::close(w.sock_fd);
            w.sock_fd = -1;
        }
        if (w.shm_ptr != nullptr && w.shm_ptr != MAP_FAILED) {
            ::munmap(w.shm_ptr, w.shm_size);
            w.shm_ptr = nullptr;
        }
        if (w.shm_fd >= 0) {
            ::close(w.shm_fd);
            w.shm_fd = -1;
        }
    }
#endif
    workers_.clear();
    ready_ = false;
}

bool mtmd_npu_bridge::init(const std::string & manifest_path, std::string & err_out) {
#if !defined(__linux__)
    (void)manifest_path;
    err_out = "mtmd_npu_bridge is only supported on Linux";
    return false;
#else
    close();
    std::lock_guard<std::mutex> lock(io_mtx_);

    std::ifstream f(manifest_path);
    if (!f) {
        err_out = "failed to open NPU manifest: " + manifest_path;
        return false;
    }

    json j;
    try {
        f >> j;
    } catch (const std::exception & e) {
        err_out = std::string("failed to parse NPU manifest JSON: ") + e.what();
        return false;
    }

    if (j.value("status", "") != "ready") {
        err_out = "NPU manifest status is not ready";
        return false;
    }
    n_mel_  = j.value("n_mel", 128);
    n_embd_ = j.value("n_embd", 2048);
    if (n_mel_ != 128 || n_embd_ != 2048) {
        err_out = "unexpected NPU manifest dimensions";
        return false;
    }

    if (!j.contains("workers") || !j["workers"].is_object()) {
        err_out = "NPU manifest missing workers table";
        return false;
    }

    for (auto it = j["workers"].begin(); it != j["workers"].end(); ++it) {
        const auto & item = it.value();
        worker_handle w;
        w.frames     = item.at("frames").get<int>();
        w.tokens     = item.at("tokens").get<int>();
        w.in_bytes   = item.at("in_bytes").get<size_t>();
        w.out_offset = item.at("out_offset").get<size_t>();
        w.out_bytes  = item.at("out_bytes").get<size_t>();
        w.shm_size   = w.out_offset + w.out_bytes;
        w.pid        = item.value("pid", 0);

        const size_t exp_in  = static_cast<size_t>(n_mel_) * static_cast<size_t>(w.frames) * sizeof(float);
        const size_t exp_out = static_cast<size_t>(w.tokens) * static_cast<size_t>(n_embd_) * sizeof(float);
        if (w.in_bytes != exp_in || w.out_bytes != exp_out || w.out_offset < w.in_bytes) {
            err_out = "invalid buffer geometry for shape " + std::to_string(w.frames);
            goto fail;
        }

        std::string shm_name = item.at("shm").get<std::string>();
        if (shm_name.empty()) {
            err_out = "empty shm name for shape " + std::to_string(w.frames);
            goto fail;
        }
        if (shm_name[0] != '/') {
            shm_name = "/" + shm_name;
        }

        w.shm_fd = ::shm_open(shm_name.c_str(), O_RDWR, 0);
        if (w.shm_fd < 0) {
            err_out = "shm_open failed for " + shm_name + ": " + std::strerror(errno);
            goto fail;
        }
        w.shm_ptr = ::mmap(nullptr, w.shm_size, PROT_READ | PROT_WRITE, MAP_SHARED, w.shm_fd, 0);
        if (w.shm_ptr == MAP_FAILED) {
            w.shm_ptr = nullptr;
            err_out = "mmap failed for " + shm_name + ": " + std::strerror(errno);
            ::close(w.shm_fd);
            w.shm_fd = -1;
            goto fail;
        }

        const std::string sock_path = item.at("sock").get<std::string>();
        w.sock_fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (w.sock_fd < 0) {
            err_out = std::string("socket(AF_UNIX) failed: ") + std::strerror(errno);
            ::munmap(w.shm_ptr, w.shm_size);
            w.shm_ptr = nullptr;
            ::close(w.shm_fd);
            w.shm_fd = -1;
            goto fail;
        }
        struct sockaddr_un addr;
        std::memset(&addr, 0, sizeof(addr));
        addr.sun_family = AF_UNIX;
        if (sock_path.size() >= sizeof(addr.sun_path)) {
            err_out = "socket path too long: " + sock_path;
            ::close(w.sock_fd);
            ::munmap(w.shm_ptr, w.shm_size);
            ::close(w.shm_fd);
            goto fail;
        }
        std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);

        if (::connect(w.sock_fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) != 0) {
            err_out = "connect failed for " + sock_path + ": " + std::strerror(errno);
            ::close(w.sock_fd);
            ::munmap(w.shm_ptr, w.shm_size);
            ::close(w.shm_fd);
            goto fail;
        }

        workers_[w.frames] = w;
    }

    if (workers_.empty()) {
        err_out = "NPU manifest contains zero workers";
        return false;
    }

    ready_ = true;
    return true;

fail:
    for (auto & kv : workers_) {
        auto & w = kv.second;
        if (w.sock_fd >= 0) ::close(w.sock_fd);
        if (w.shm_ptr != nullptr && w.shm_ptr != MAP_FAILED) ::munmap(w.shm_ptr, w.shm_size);
        if (w.shm_fd >= 0) ::close(w.shm_fd);
    }
    workers_.clear();
    ready_ = false;
    return false;
#endif
}

bool mtmd_npu_bridge::encode_window(int                  frames,
                                    const float        * mel_data,
                                    size_t               mel_floats,
                                    std::vector<float> & out_embd,
                                    double             * wall_ms_out,
                                    std::string        * err_out) {
#if !defined(__linux__)
    (void)frames; (void)mel_data; (void)mel_floats; (void)out_embd; (void)wall_ms_out;
    if (err_out) *err_out = "unsupported platform";
    return false;
#else
    std::lock_guard<std::mutex> lock(io_mtx_);
    if (!ready_) {
        if (err_out) *err_out = "NPU bridge not initialized";
        return false;
    }
    auto it = workers_.find(frames);
    if (it == workers_.end()) {
        if (err_out) *err_out = "unsupported NPU audio frame count: " + std::to_string(frames);
        return false;
    }
    worker_handle & w = it->second;
    const size_t expected_floats = static_cast<size_t>(n_mel_) * static_cast<size_t>(frames);
    if (mel_floats != expected_floats || mel_data == nullptr) {
        if (err_out) *err_out = "invalid Mel input length for shape " + std::to_string(frames);
        return false;
    }

    const auto t0 = Clock::now();
    std::memcpy(w.shm_ptr, mel_data, w.in_bytes);

    const uint64_t seq = w.next_seq++;
    if (!write_all(w.sock_fd, &seq, sizeof(seq))) {
        if (err_out) *err_out = "failed writing seq to NPU worker " + std::to_string(frames);
        return false;
    }

    uint64_t ack = 0;
    if (!read_all(w.sock_fd, &ack, sizeof(ack)) || ack != seq) {
        if (err_out) *err_out = "invalid ack from NPU worker " + std::to_string(frames);
        return false;
    }

    const size_t out_floats = w.out_bytes / sizeof(float);
    out_embd.resize(out_floats);
    const uint8_t * out_src = static_cast<const uint8_t *>(w.shm_ptr) + w.out_offset;
    std::memcpy(out_embd.data(), out_src, w.out_bytes);

    if (wall_ms_out) {
        *wall_ms_out = elapsed_ms(t0);
    }

    for (float v : out_embd) {
        if (!std::isfinite(v)) {
            if (err_out) *err_out = "non-finite embedding returned by NPU worker " + std::to_string(frames);
            return false;
        }
    }
    return true;
#endif
}

// ============================================================================
// mtmd_audio_prefetcher
// ============================================================================

mtmd_audio_prefetcher::mtmd_audio_prefetcher(mtmd_npu_bridge * bridge) : bridge_(bridge) {
    thread_ = std::thread(&mtmd_audio_prefetcher::worker_loop, this);
}

mtmd_audio_prefetcher::~mtmd_audio_prefetcher() {
    {
        std::lock_guard<std::mutex> lock(mtx_);
        stop_ = true;
    }
    cv_work_.notify_one();
    if (thread_.joinable()) {
        thread_.join();
    }
}

void mtmd_audio_prefetcher::worker_loop() {
    std::unique_lock<std::mutex> lock(mtx_);
    while (true) {
        cv_work_.wait(lock, [this]() {
            return stop_ || state_ == slot_state::PENDING;
        });
        if (stop_) {
            break;
        }

        state_ = slot_state::RUNNING;
        const int frames = frames_;
        const size_t expected_tokens = expected_tokens_;
        lock.unlock();

        double wall_ms = 0.0;
        std::string err;
        bool ok = bridge_ && bridge_->encode_window(frames, in_mel_.data(), in_mel_.size(), out_embd_, &wall_ms, &err);
        if (ok && expected_tokens > 0 && out_embd_.size() != expected_tokens * static_cast<size_t>(bridge_->n_embd())) {
            ok = false;
            err = "output token count mismatch from NPU worker";
        }

        lock.lock();
        ok_     = ok;
        npu_ms_ = wall_ms;
        err_    = std::move(err);
        state_  = slot_state::READY;
        cv_done_.notify_all();
    }
}

bool mtmd_audio_prefetcher::submit(const mtmd_input_chunk * chunk_key,
                                   int                      frames,
                                   const float            * mel_data,
                                   size_t                   mel_floats,
                                   size_t                   expected_tokens,
                                   uint64_t                 fingerprint) {
    if (!bridge_ || !bridge_->is_ready() || chunk_key == nullptr || mel_data == nullptr || mel_floats == 0) {
        return false;
    }

    std::unique_lock<std::mutex> lock(mtx_);
    if ((state_ == slot_state::PENDING || state_ == slot_state::RUNNING || state_ == slot_state::READY)
        && key_ == chunk_key && fingerprint_ == fingerprint) {
        return true;
    }
    // Wait for any previous unconsumed job to finish before reusing the private slot buffers.
    cv_done_.wait(lock, [this]() {
        return state_ == slot_state::IDLE || state_ == slot_state::READY;
    });

    key_             = chunk_key;
    fingerprint_     = fingerprint;
    frames_          = frames;
    expected_tokens_ = expected_tokens;
    in_mel_.assign(mel_data, mel_data + mel_floats);
    ok_              = false;
    npu_ms_          = 0.0;
    err_.clear();
    state_           = slot_state::PENDING;

    lock.unlock();
    cv_work_.notify_one();
    return true;
}

int mtmd_audio_prefetcher::take(const mtmd_input_chunk * chunk_key,
                                uint64_t                 fingerprint,
                                std::vector<float>     & out_embd,
                                double                 & wait_ms_out,
                                double                 & npu_ms_out) {
    wait_ms_out = 0.0;
    npu_ms_out  = 0.0;
    if (chunk_key == nullptr) {
        return 0;
    }

    const auto t0 = Clock::now();
    std::unique_lock<std::mutex> lock(mtx_);
    if (state_ == slot_state::IDLE || key_ != chunk_key || fingerprint_ != fingerprint) {
        return 0;
    }
    if (state_ != slot_state::READY) {
        cv_done_.wait(lock, [this]() {
            return state_ == slot_state::READY;
        });
    }
    wait_ms_out = elapsed_ms(t0);
    npu_ms_out  = npu_ms_;

    const bool ok = ok_;
    if (ok) {
        out_embd.swap(out_embd_);
    } else if (!err_.empty()) {
        std::fprintf(stderr, "[mtmd-npu-prefetch] error: %s\n", err_.c_str());
    }

    key_         = nullptr;
    fingerprint_ = 0;
    state_       = slot_state::IDLE;
    cv_done_.notify_all();
    return ok ? 1 : -1;
}

void mtmd_audio_prefetcher::cancel() {
    std::unique_lock<std::mutex> lock(mtx_);
    if (state_ == slot_state::PENDING || state_ == slot_state::RUNNING) {
        cv_done_.wait(lock, [this]() {
            return state_ == slot_state::READY;
        });
    }
    key_         = nullptr;
    fingerprint_ = 0;
    state_       = slot_state::IDLE;
    cv_done_.notify_all();
}
