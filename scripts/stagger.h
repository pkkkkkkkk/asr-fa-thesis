// Linux-only, isolated measurement builds. CLOCK_MONOTONIC matches Python.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace stagger {
inline long long now() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000000000LL + t.tv_nsec;
}

inline void event(char kind, const char * key, long long a, long long b = 0) {
    static FILE * f = std::fopen(std::getenv("STAGGER_TRACE"), "a");
    if (!f || std::fprintf(f, "%c %s %lld %lld\n", kind, key, a, b) < 0 || std::fflush(f)) {
        std::abort(); // never silently lose a request or time boundary
    }
}

inline void first(const std::string & key, long long timestamp) {
    event('F', key.c_str(), timestamp);
    if (std::strcmp(std::getenv("STAGGER_POLICY"), "first") != 0) return;
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    const std::string name = "fa-start-" + key;
    if (name.size() >= sizeof(addr.sun_path)) return;
    std::memcpy(addr.sun_path + 1, name.data(), name.size());
    int fd = socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    if (fd >= 0) {
        // Missing notification is fatal to the receiver's timed wait.
        (void) sendto(fd, key.data(), key.size(), MSG_DONTWAIT,
            reinterpret_cast<sockaddr *>(&addr), offsetof(sockaddr_un, sun_path) + 1 + name.size());
        close(fd);
    }
}
} // namespace stagger
