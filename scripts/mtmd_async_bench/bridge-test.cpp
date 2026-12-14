// Linux integration regression. A second open must fail before any SHM write.
#include "mtmd-npu-bridge.h"
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 4) return 2;
    const std::string dir = argv[1], model = argv[2], manifest = argv[3];
    std::string error;
    mtmd_npu_bridge a, b;
    for (auto name : { "short", "protocol", "wrong", "truncated", "nonce" }) {
        if (b.init(dir + "/" + name + ".json", model, error) || b.worker_count() != 0) {
            throw std::runtime_error("invalid manifest accepted or leaked handles");
        }
    }
    if (b.init(manifest, manifest, error)) throw std::runtime_error("wrong projector accepted");
    if (!a.init(manifest, model, error)) throw std::runtime_error(error);
    if (b.init(manifest, model, error) || error.find("already in use") == std::string::npos) {
        throw std::runtime_error("expected exclusive ownership failure: " + error);
    }
    for (int pass = 0; pass < 2; ++pass) {
        auto & bridge = pass == 0 ? a : b;
        for (int f = 100; f <= 800; f += 100) {
            std::vector<float> mel(128*f, 0.0f), y;
            if (!bridge.encode_window(f, mel.data(), mel.size(), y, nullptr, &error) ||
                y.size() != static_cast<size_t>(13*(f/100)*2048)) throw std::runtime_error(error);
            std::ofstream out(dir + "/" + std::to_string(pass) + "-" + std::to_string(f), std::ios::binary);
            out.write(reinterpret_cast<const char *>(y.data()), y.size()*sizeof(float));
            if (!out) throw std::runtime_error("write failed");
        }
        bridge.close();
        if (pass == 0 && !b.init(manifest, model, error)) throw std::runtime_error(error);
    }
}
