// M2 synthetic padded-window reference; no edits to the engine or M1 tool.
#include "clip.h"
#include "ggml-backend.h"
#include "json.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>
using json=nlohmann::ordered_json;
namespace fs=std::filesystem;
struct Context {
    clip_init_result value{nullptr,nullptr};
    ~Context() { if(value.ctx_a) clip_free(value.ctx_a); if(value.ctx_v) clip_free(value.ctx_v); }
};
int main(int argc,char **argv) {
    try {
        if(argc!=3) throw std::runtime_error("usage: asr-boundary-reference MODEL REQUEST.json");
        std::ifstream file(argv[2]); json request; file>>request;
        ggml_backend_load_all();
        clip_context_params params{false,CLIP_FLASH_ATTN_TYPE_AUTO,-1,-1,false,nullptr,nullptr,false};
        Context context; context.value=clip_init(argv[1],params);
        auto *ctx=context.value.ctx_a;
        if(!ctx || context.value.ctx_v || clip_n_mmproj_embd(ctx)!=2048) throw std::runtime_error("expected ASR audio context");
        for(auto &item:request) {
            int frames=item.at("frames");
            if(frames<100 || frames>800 || frames%100) throw std::runtime_error("invalid padded window");
            fs::path input=item.at("input").get<std::string>(),output=item.at("output").get<std::string>();
            if(fs::exists(output)) throw std::runtime_error("output exists");
            if(fs::file_size(input)!=size_t(128*frames*4)) throw std::runtime_error("bad input size");
            std::vector<float> mel(128*frames);
            std::ifstream stream(input,std::ios::binary);
            stream.read(reinterpret_cast<char*>(mel.data()),mel.size()*sizeof(float));
            if(!stream) throw std::runtime_error("input read failed");
            for(float x:mel) if(!std::isfinite(x)) throw std::runtime_error("nonfinite input");
            std::unique_ptr<clip_image_f32_batch,decltype(&clip_image_f32_batch_free)> batch(clip_image_f32_batch_init(),clip_image_f32_batch_free);
            clip_image_f32_batch_add_mel(batch.get(),128,frames,mel.data());
            int tokens=clip_n_output_tokens(ctx,clip_image_f32_get_img(batch.get(),0));
            if(tokens!=frames/100*13) throw std::runtime_error("token count mismatch");
            std::vector<float> values(tokens*2048);
            if(!clip_image_batch_encode(ctx,2,batch.get(),values.data())) throw std::runtime_error("forward failed");
            for(float x:values) if(!std::isfinite(x)) throw std::runtime_error("nonfinite output");
            std::ofstream out(output,std::ios::binary);
            out.write(reinterpret_cast<const char*>(values.data()),values.size()*sizeof(float));
            if(!out) throw std::runtime_error("output write failed");
            item["output_shape"]={tokens,2048};
        }
        for(auto &[dev,bytes]:clip_get_mem_usage(ctx)) {
            if(ggml_backend_dev_type(dev)!=GGML_BACKEND_DEVICE_TYPE_CPU && bytes>0) throw std::runtime_error("unexpected device allocation");
        }
        std::cout<<json({{"status","passed"},{"use_gpu",false},{"windows",request}}).dump(2)<<'\n';
        return 0;
    } catch(const std::exception &e) { std::cerr<<e.what()<<'\n'; return 1; }
}
