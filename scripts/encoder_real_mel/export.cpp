// Server-local native Mel export. No Encoder forward or transcription.
#include "clip.h"
#include "mtmd-audio.h"
#include "ggml-backend.h"
#include "json.hpp"
#include <algorithm>
#include <cmath>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include <sys/prctl.h>
namespace fs=std::filesystem;
using json=nlohmann::ordered_json;
static void sync(const fs::path & p) {
    int fd=open(p.c_str(),O_RDONLY);if(fd<0)throw std::runtime_error("Open failed");
    int result=fsync(fd);close(fd);if(result)throw std::runtime_error("fsync failed");
}
static void report(const fs::path & p,const json & value) {
    auto tmp=fs::path(p.string()+".tmp");
    {std::ofstream f(tmp);f<<value.dump(2)<<'\n';if(!f)throw std::runtime_error("Report write failed");}
    sync(tmp);fs::rename(tmp,p);sync(p.parent_path());
}
struct Context {clip_init_result value{nullptr,nullptr};~Context(){if(value.ctx_a)clip_free(value.ctx_a);if(value.ctx_v)clip_free(value.ctx_v);}};
int main(int argc,char ** argv) {
    fs::path out;json result={{"status","failed"},{"encoder_forward",false}};
    try {
        if(argc!=2)throw std::runtime_error("Expected request JSON");
        std::ifstream request(argv[1]);auto req=json::parse(request);
        out=req.at("output").get<std::string>();
        if(fs::exists(out))throw std::runtime_error("Output must be new");
        fs::create_directories(out);
        if(prctl(PR_SET_DUMPABLE,0,0,0,0)||prctl(PR_SET_PDEATHSIG,SIGTERM))throw std::runtime_error("Process isolation failed");
        ggml_backend_load_all();
        clip_context_params params{false,CLIP_FLASH_ATTN_TYPE_AUTO,-1,-1,false,nullptr,nullptr,false};
        Context model;model.value=clip_init(req.at("model").get<std::string>().c_str(),params);
        if(!model.value.ctx_a||model.value.ctx_v)throw std::runtime_error("Expected audio-only model");
        mtmd_audio_preprocessor_qwen3a preprocessor(model.value.ctx_a);preprocessor.initialize();
        result["cases"]=json::array();
        for(const auto & item:req.at("cases")) {
            auto id=item.at("id").get<std::string>();
            if(id.empty()||id.size()>16||id.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")!=std::string::npos)
                throw std::runtime_error("Invalid anonymous case ID");
            size_t n=item.at("n_samples");if(n<400||n>16*16000)throw std::runtime_error("PCM outside bounded sample range");
            fs::path pcm_path=item.at("pcm").get<std::string>();
            if(fs::file_size(pcm_path)!=n*sizeof(float))throw std::runtime_error("PCM byte count mismatch");
            std::vector<float> pcm(n);std::ifstream f(pcm_path,std::ios::binary);
            f.read(reinterpret_cast<char *>(pcm.data()),n*sizeof(float));
            if(!f||!std::all_of(pcm.begin(),pcm.end(),[](float v){return std::isfinite(v);}))throw std::runtime_error("Invalid PCM");
            std::vector<mtmd_audio_mel> windows;
            // Legacy requests are dual-window. New manifests declare their expected count.
            size_t expected = item.value("expected_windows", size_t{2});
            if(expected < 1 || expected > 2 || !preprocessor.preprocess(pcm.data(),pcm.size(),windows)
                    || windows.size()!=expected)throw std::runtime_error("Native preprocessing failed");
            json row={{"id",id},{"n_samples",n},{"windows",json::array()}};int effective=0;
            for(size_t i=0;i<windows.size();++i) {
                auto & m=windows[i];effective+=m.n_len_org;
                if(m.n_mel!=128||m.n_len<100||m.n_len>800||m.n_len%100||m.n_len!=100*((m.n_len_org+99)/100)||
                   m.data.size()!=size_t(128*m.n_len)||!std::all_of(m.data.begin(),m.data.end(),[](float v){return std::isfinite(v);}))
                    throw std::runtime_error("Invalid native Mel window");
                std::string name=id+"-w"+std::to_string(i)+".mel.f32";
                {std::ofstream stream(out/name,std::ios::binary);stream.write(reinterpret_cast<const char *>(m.data.data()),m.data.size()*sizeof(float));
                    if(!stream)throw std::runtime_error("Mel write failed");}
                sync(out/name);
                row["windows"].push_back({{"window_index",i},{"frames_effective",m.n_len_org},{"frames_padded",m.n_len},
                    {"input_shape",{1,128,m.n_len}},{"output_shape",{13*m.n_len/100,2048}},{"mel_file",name}});
            }
            if(effective!=int(n/160+1))throw std::runtime_error("Effective frame coverage mismatch");
            result["cases"].push_back(row);report(out/"native.json",result);
        }
        result["status"]="completed_native_mel_export";
    }catch(const std::exception & e){result["error"]=e.what();}
    if(!out.empty()&&fs::exists(out))report(out/"native.json",result);
    std::cout<<json({{"status",result["status"]}}).dump()<<'\n';
    return result["status"]=="completed_native_mel_export"?0:1;
}
