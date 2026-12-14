// Complete host-Mel -> host-embedding GPU calls, without checkpoint callbacks.
#include "clip.h"
#include "ggml-backend.h"
#include "json.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>
#include <sys/prctl.h>
using json=nlohmann::ordered_json;
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
static double elapsed(Clock::time_point start){return std::chrono::duration<double,std::milli>(Clock::now()-start).count();}
struct Context{clip_init_result c{nullptr,nullptr};~Context(){if(c.ctx_a)clip_free(c.ctx_a);if(c.ctx_v)clip_free(c.ctx_v);}};
static std::vector<float> load(const std::string & p){std::vector<float> a(fs::file_size(p)/4);std::ifstream f(p,std::ios::binary);f.read(reinterpret_cast<char *>(a.data()),a.size()*4);if(!f)throw std::runtime_error("Read failed");return a;}
static void write(const fs::path & p,const std::vector<float> & a){std::ofstream f(p,std::ios::binary);f.write(reinterpret_cast<const char *>(a.data()),a.size()*4);if(!f)throw std::runtime_error("Write failed");}
int main(int argc,char ** argv){
    fs::path out;json result={{"status","failed"}};
    try{
        if(argc!=2)throw std::runtime_error("Expected request JSON");
        std::ifstream stream(argv[1]);auto req=json::parse(stream);out=req.at("output").get<std::string>();
        if(fs::exists(out))throw std::runtime_error("Output must be new");fs::create_directories(out);
        if(prctl(PR_SET_DUMPABLE,0,0,0,0)||prctl(PR_SET_PDEATHSIG,SIGTERM))throw std::runtime_error("Isolation failed");
        const bool capture = req.value("capture_windows", false);
        struct Window{int frames;std::vector<float> mel,expected;};
        std::vector<std::vector<Window>> inputs;
        for(const auto & item:req.at("cases")){
            inputs.emplace_back();for(const auto & w:item.at("windows")){
                Window row{w.at("frames"),load(w.at("mel")),{}};
                if(!capture) row.expected=load(w.at("expected"));
                if(row.frames<100 || row.frames>800 || row.frames%100 ||
                   row.mel.size()!=size_t(128*row.frames) ||
                   (!capture && row.expected.size()!=size_t(13*row.frames/100*2048)))throw std::runtime_error("Shape mismatch");
                inputs.back().push_back(std::move(row));
            }
        }
        auto start=Clock::now();ggml_backend_load_all();double library_ms=elapsed(start);
        clip_context_params params{true,CLIP_FLASH_ATTN_TYPE_AUTO,-1,-1,false,nullptr,nullptr,false};
        start=Clock::now();Context model;model.c=clip_init(req.at("model").get<std::string>().c_str(),params);double load_ms=elapsed(start);
        if(!model.c.ctx_a||model.c.ctx_v)throw std::runtime_error("Expected audio model");
        json placement=json::array();bool gpu=false;
        for(auto & allocation:clip_get_mem_usage(model.c.ctx_a)){
            auto type=ggml_backend_dev_type(allocation.first);gpu|=type!=GGML_BACKEND_DEVICE_TYPE_CPU&&allocation.second>0;
            placement.push_back({{"name",ggml_backend_dev_name(allocation.first)},{"type",int(type)},{"bytes",allocation.second}});
        }
        if(!gpu)throw std::runtime_error("Missing GPU placement");
        auto call=[&](const std::vector<Window> & windows,bool validate){
            json timing;double prepare_ms=0,encode_ms=0,join_ms=0;std::vector<float> joined;
            auto begun=Clock::now();size_t total=0;for(auto & w:windows)total+=13*w.frames/100*2048;
            auto stage=Clock::now();joined.reserve(total);prepare_ms+=elapsed(stage);
            for(auto & w:windows){
                stage=Clock::now();std::unique_ptr<clip_image_f32_batch,decltype(&clip_image_f32_batch_free)> batch(clip_image_f32_batch_init(),clip_image_f32_batch_free);
                // The existing API takes float*, but its implementation only
                // memcpy's the source into the batch's owned input buffer.
                clip_image_f32_batch_add_mel(batch.get(),128,w.frames,const_cast<float *>(w.mel.data()));
                std::vector<float> y(13*w.frames/100*2048);prepare_ms+=elapsed(stage);
                stage=Clock::now();bool ok=clip_image_batch_encode(model.c.ctx_a,8,batch.get(),y.data());encode_ms+=elapsed(stage);
                if(!ok)throw std::runtime_error("GPU encode failed");
                stage=Clock::now();joined.insert(joined.end(),y.begin(),y.end());join_ms+=elapsed(stage);
            }
            double total_ms=elapsed(begun); // All validation and file IO are outside the measured interval.
            if(!std::all_of(joined.begin(),joined.end(),[](float x){return std::isfinite(x);}))throw std::runtime_error("Nonfinite output");
            if(validate){size_t offset=0;for(auto & w:windows){if(!std::equal(w.expected.begin(),w.expected.end(),joined.begin()+offset))throw std::runtime_error("GPU output changed from baseline");offset+=w.expected.size();}}
            timing={{"total_ms",total_ms},{"prepare_ms",prepare_ms},{"backend_ms",encode_ms},{"join_ms",join_ms}};
            return std::make_pair(timing,joined);
        };
        json first=json::array(),warm=json::array();std::vector<int> shapes;
        for(int frames:{800,400,500,700,100,200,300,600})for(auto & record:inputs)for(auto & w:record)if(w.frames==frames&&std::find(shapes.begin(),shapes.end(),w.frames)==shapes.end()){
            shapes.push_back(w.frames);first.push_back({{"frames",w.frames},{"timing",call({w},!capture).first}});
            for(int i=0;i<3;++i)warm.push_back({{"frames",w.frames},{"timing",call({w},!capture).first}});
        }
        result={{"status","running"},{"library_init_ms",library_ms},{"model_load_ms",load_ms},{"placement",placement},{"first_by_shape",first},{"warmup",warm},{"calls",json::array()}};
        for(size_t i=0;i<inputs.size();++i){auto value=call(inputs[i],!capture);auto name=std::to_string(i)+".f32";write(out/name,value.second);
            result["calls"].push_back({{"id",req["cases"][i]["id"]},{"timing",value.first},{"output_file",name},{"elements",value.second.size()}});
        }
        result["status"]="completed";
    }catch(const std::exception & e){result["error"]=e.what();}
    if(!out.empty()&&fs::exists(out)){std::ofstream f(out/"native.json");f<<result.dump(2)<<'\n';}
    std::cout<<json({{"status",result["status"]}}).dump()<<'\n';return result["status"]=="completed"?0:1;
}
