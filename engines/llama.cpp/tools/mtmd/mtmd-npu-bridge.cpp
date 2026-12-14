#include "mtmd-npu-bridge.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>

#if defined(__linux__)
#include <cerrno>
#include <poll.h>
#include <cstdlib>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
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
// One monotonic deadline covers serialization, send and the complete reply.
static bool exchange_bytes(int fd, void * data, size_t size, bool sending, Clock::time_point deadline) {
    auto * p = static_cast<uint8_t *>(data);
    while (size) {
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
        if (left <= 0) {
            return false;
        }
        pollfd poll_fd{ fd, static_cast<short>(sending ? POLLOUT : POLLIN), 0 };
        int rc = ::poll(&poll_fd, 1, static_cast<int>(left));
        if (rc < 0 && errno == EINTR) {
            continue;
        }
        if (rc <= 0 || !(poll_fd.revents & poll_fd.events)) {
            return false;
        }
        ssize_t n = sending ? ::send(fd, p, size, MSG_NOSIGNAL) : ::recv(fd, p, size, 0);
        if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) {
            continue;
        }
        if (n <= 0) {
            return false;
        }
        p += n;
        size -= static_cast<size_t>(n);
    }
    return true;
}
#endif

mtmd_npu_bridge::~mtmd_npu_bridge() {
    close();
}

void mtmd_npu_bridge::interrupt() {
    interrupted_ = true;
#if defined(__linux__)
    // Descriptor ownership remains with close() until the worker has joined.
    for (const auto & kv : workers_) {
        ::shutdown(kv.second.sock_fd, SHUT_RDWR);
    }
#endif
}

void mtmd_npu_bridge::close() {
    std::lock_guard<std::timed_mutex> lock(io_mtx_);
    close_locked();
}

void mtmd_npu_bridge::close_locked() {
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

bool mtmd_npu_bridge::init(const std::string & manifest_path, const std::string & mmproj_path, std::string & err_out) {
#if !defined(__linux__)
    (void)manifest_path;
    (void)mmproj_path;
    err_out = "mtmd_npu_bridge is only supported on Linux";
    return false;
#else
    close();
    std::lock_guard<std::timed_mutex> lock(io_mtx_);
    interrupted_ = false;
    if (const char * val = std::getenv("MTMD_AUDIO_NPU_TIMEOUT_MS")) {
        char * end = nullptr;
        long ms = std::strtol(val, &end, 10);
        if (*end || ms < 10 || ms > 60000) {
            err_out = "invalid MTMD_AUDIO_NPU_TIMEOUT_MS (10..60000)";
            return false;
        }
        timeout_ = std::chrono::milliseconds(ms);
    }

    std::ifstream f(manifest_path);
    if (!f) {
        err_out = "failed to open NPU manifest: " + manifest_path;
        return false;
    }

    try {
        json j;
        f >> j;
        if (j.at("status") != "ready" || j.at("protocol_version") != 2 ||
            j.at("dtype") != "float32-le" || j.at("n_mel") != 128 || j.at("n_embd") != 2048 ||
            !j.at("workers").is_object() || j.at("workers").size() != 8) {
            throw std::runtime_error("incompatible or incomplete midpoint manifest");
        }
        const uint16_t endian = 1;
        if (*reinterpret_cast<const unsigned char *>(&endian) != 1 || sizeof(float) != 4) {
            throw std::runtime_error("midpoint requires little-endian FP32");
        }
        struct stat model {};
        const auto & id = j.at("mmproj");
        if (::stat(mmproj_path.c_str(), &model) || id.at("dev") != model.st_dev ||
            id.at("ino") != model.st_ino || id.at("size") != model.st_size ||
            id.at("mtime_ns") != model.st_mtim.tv_sec * 1000000000LL + model.st_mtim.tv_nsec) {
            throw std::runtime_error("audio projector does not match verified midpoint source");
        }
        const auto deadline = Clock::now() + timeout_;
        for (int frames = 100; frames <= 800; frames += 100) {
            const auto & item = j.at("workers").at(std::to_string(frames));
            // Register before acquiring resources so every exception unwinds the whole pool.
            worker_handle & w = workers_[frames];
            w.frames = frames;
            w.tokens = frames / 100 * 13;
            w.in_bytes = w.out_offset = static_cast<size_t>(frames) * n_mel_ * sizeof(float);
            w.out_bytes = static_cast<size_t>(w.tokens) * n_embd_ * sizeof(float);
            w.shm_size = w.in_bytes + w.out_bytes;
            w.pid = item.at("pid").get<int>();
            if (w.pid <= 0 || item.at("frames") != frames || item.at("tokens") != w.tokens ||
                item.at("in_bytes") != w.in_bytes || item.at("out_offset") != w.out_offset ||
                item.at("out_bytes") != w.out_bytes) {
                throw std::runtime_error("invalid geometry for shape " + std::to_string(frames));
            }
            const std::string name = item.at("shm_v2").get<std::string>();
            const std::string path = item.at("sock").get<std::string>();
            sockaddr_un addr {};
            addr.sun_family = AF_UNIX;
            if (name.empty() || name.find('/') != std::string::npos || name.find('\0') != std::string::npos ||
                path.empty() || path.size() >= sizeof(addr.sun_path) || path.find('\0') != std::string::npos) {
                throw std::runtime_error("invalid midpoint IPC name");
            }
            w.shm_fd = ::shm_open(("/" + name).c_str(), O_RDWR | O_CLOEXEC, 0);
            struct stat st {};
            if (w.shm_fd < 0 || ::fstat(w.shm_fd, &st) ||
                st.st_size != static_cast<off_t>(w.shm_size) || st.st_uid != ::geteuid()) {
                throw std::runtime_error("invalid midpoint SHM backing");
            }
            // Each open description owns a lock until the bridge closes. Acquire
            // in shape order so a competing client fails before touching SHM.
            if (::flock(w.shm_fd, LOCK_EX | LOCK_NB) != 0) {
                throw std::runtime_error("midpoint worker pool already in use");
            }
            w.sock_fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
            std::memcpy(addr.sun_path, path.c_str(), path.size()+1);
            if (w.sock_fd < 0 || ::connect(w.sock_fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr))) {
                throw std::runtime_error("cannot connect to midpoint worker");
            }
            struct ucred peer {};
            socklen_t len = sizeof(peer);
            uint64_t hello = 0;
            if (::getsockopt(w.sock_fd, SOL_SOCKET, SO_PEERCRED, &peer, &len) ||
                peer.pid != w.pid || peer.uid != ::geteuid() ||
                !exchange_bytes(w.sock_fd, &hello, sizeof(hello), false, deadline) ||
                hello == 0 || item.at("nonce") != hello) {
                throw std::runtime_error("midpoint worker identity or handover failed");
            }
            w.shm_ptr = ::mmap(nullptr, w.shm_size, PROT_READ | PROT_WRITE, MAP_SHARED, w.shm_fd, 0);
            if (w.shm_ptr == MAP_FAILED) {
                throw std::runtime_error("cannot map midpoint worker buffer");
            }
        }
    } catch (const std::exception & e) {
        err_out = e.what();
        close_locked();
        return false;
    }
    ready_ = true;
    return true;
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
    const auto deadline = Clock::now() + timeout_;
    std::unique_lock<std::timed_mutex> lock(io_mtx_, std::defer_lock);
    if (!lock.try_lock_until(deadline)) {
        if (err_out) *err_out = "NPU dispatch deadline exceeded";
        return false;
    }
    if (!ready_ || interrupted_) {
        if (err_out) *err_out = "NPU bridge not initialized";
        return false;
    }
    auto it = workers_.find(frames);
    if (it == workers_.end()) {
        if (err_out) *err_out = "unsupported NPU audio frame count: " + std::to_string(frames);
        return false;
    }
    worker_handle & w = it->second;
    if (w.failed) {
        if (err_out) *err_out = "NPU channel disabled until bridge restart";
        return false;
    }
    const size_t expected_floats = static_cast<size_t>(n_mel_) * static_cast<size_t>(frames);
    if (mel_floats != expected_floats || mel_data == nullptr) {
        if (err_out) *err_out = "invalid Mel input length for shape " + std::to_string(frames);
        return false;
    }

    const auto t0 = Clock::now();
    std::memcpy(w.shm_ptr, mel_data, w.in_bytes);

    uint64_t seq = w.next_seq++;
    uint64_t ack = 0;
    if (!exchange_bytes(w.sock_fd, &seq, sizeof(seq), true, deadline) ||
        !exchange_bytes(w.sock_fd, &ack, sizeof(ack), false, deadline) || ack != seq) {
        // Never write this SHM again while the previous inference may still be active.
        w.failed = true;
        ::shutdown(w.sock_fd, SHUT_RDWR);
        if (err_out) *err_out = "NPU worker timeout, disconnect or invalid ACK: " + std::to_string(frames);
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
    if (bridge_) bridge_->interrupt();
    cv_work_.notify_one();
    cv_done_.notify_all();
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
        if (!key_) {
            state_ = slot_state::IDLE;
            cv_done_.notify_all();
            continue;
        }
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
                                   uint64_t                 generation) {
    if (!bridge_ || !bridge_->is_ready() || chunk_key == nullptr || mel_data == nullptr || mel_floats == 0) {
        return false;
    }

    std::unique_lock<std::mutex> lock(mtx_);
    if ((state_ == slot_state::PENDING || state_ == slot_state::RUNNING || state_ == slot_state::READY)
        && key_ == chunk_key && generation_ == generation) {
        return true;
    }
    // A busy slot is a speculative miss. Never wait on another request here.
    if (stop_ || state_ != slot_state::IDLE) {
        return false;
    }

    key_             = chunk_key;
    generation_     = generation;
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
                                uint64_t                 generation,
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
    if (state_ == slot_state::IDLE || key_ != chunk_key || generation_ != generation) {
        return 0;
    }
    if (!cv_done_.wait_for(lock, bridge_->timeout(), [this, chunk_key, generation]() {
            return stop_ || key_ != chunk_key || generation_ != generation || state_ == slot_state::READY;
        })) {
        key_ = nullptr;
        if (state_ == slot_state::PENDING) state_ = slot_state::IDLE;
        cv_done_.notify_all();
        return -1;
    }
    if (stop_ || key_ != chunk_key || generation_ != generation) {
        return -1;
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
    generation_ = 0;
    state_       = slot_state::IDLE;
    cv_done_.notify_all();
    return ok ? 1 : -1;
}

void mtmd_audio_prefetcher::cancel(uint64_t generation) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (generation && generation != generation_) return;
    key_ = nullptr;
    generation_ = 0;
    if (state_ != slot_state::RUNNING) state_ = slot_state::IDLE;
    cv_done_.notify_all();
}
