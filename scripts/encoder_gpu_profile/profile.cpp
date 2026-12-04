// Pinned clip.h consumer. Uses existing libraries and synthetic Mel only.
#include "clip.h"
#include "ggml-backend.h"
#include "json.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/prctl.h>

using json = nlohmann::ordered_json;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;
static double ms(Clock::time_point a, Clock::time_point b = Clock::now()) {
    return std::chrono::duration<double, std::milli>(b-a).count();
}
static json read_json(const fs::path & p) { std::ifstream f(p); return json::parse(f); }
static std::vector<float> read_array(const fs::path & p, size_t n) {
    if (fs::file_size(p) != n*sizeof(float)) throw std::runtime_error("Unexpected input byte count");
    std::vector<float> a(n); std::ifstream f(p, std::ios::binary);
    f.read(reinterpret_cast<char *>(a.data()), n*sizeof(float));
    if (!f || !std::all_of(a.begin(), a.end(), [](float x){return std::isfinite(x);})) throw std::runtime_error("Invalid input");
    return a;
}
static void save_array(const fs::path & p, const std::vector<float> & a) {
    if (fs::exists(p)) throw std::runtime_error("Refusing array overwrite");
    std::ofstream f(p, std::ios::binary); f.write(reinterpret_cast<const char *>(a.data()), a.size()*sizeof(float));
    if (!f) throw std::runtime_error("Array write failed");
}
static json difference(const std::vector<float> & a, const std::vector<float> & b) {
    double maximum=0, total=0, square=0, ref=0;
    for (size_t i=0;i<a.size();++i) {
        double d=double(a[i])-b[i]; maximum=std::max(maximum,std::abs(d)); total+=std::abs(d); square+=d*d; ref+=double(b[i])*b[i];
    }
    return {{"bitwise_equal",std::memcmp(a.data(),b.data(),a.size()*sizeof(float))==0},
            {"max_abs",maximum},{"mean_abs",total/a.size()},{"relative_l2",std::sqrt(square/std::max(ref,1e-300))}};
}
static json tensor_info(const ggml_tensor * t) {
    json dims=json::array(), strides=json::array(), sources=json::array();
    for (int d=0;d<4;++d) { dims.push_back(t->ne[d]); strides.push_back(t->nb[d]); }
    for (auto * s:t->src) if (s) sources.push_back({{"name",s->name},{"type",ggml_type_name(s->type)},
        {"ne",{s->ne[0],s->ne[1],s->ne[2],s->ne[3]}},{"span_bytes",ggml_nbytes(s)}});
    std::string buffer="none",device="none"; int device_type=-1;
    if (t->buffer) {
        auto bt=ggml_backend_buffer_get_type(t->buffer); buffer=ggml_backend_buft_name(bt);
        auto dev=ggml_backend_buft_get_device(bt);
        if (dev) { device=ggml_backend_dev_name(dev); device_type=int(ggml_backend_dev_type(dev)); }
    }
    return {{"name",t->name},{"op",ggml_op_name(t->op)},{"type",ggml_type_name(t->type)},
        {"ne",dims},{"nb",strides},{"span_bytes",ggml_nbytes(t)},{"elements",ggml_nelements(t)},
        {"contiguous",ggml_is_contiguous(t)},{"buffer",buffer},{"device",device},{"device_type",device_type},{"sources",sources}};
}
struct Probe {
    std::string mode; bool active=false, inventory=false;
    Clock::time_point start;
    json events=json::array(), transfers=json::array(), nodes=json::array();
    std::set<std::string> seen;
    bool selected(const std::string & name) const {
        static const std::set<std::string> coarse={"inp_chunks","after_conv_blocks","after_conv_out","after_transformer","projected"};
        if (coarse.count(name)) return true;
        if (mode=="detail" && (name.rfind("ffn_inp-",0)==0 || name.rfind("layer_out-",0)==0)) return true;
        return mode=="transfer" && (name=="ffn_inp_normed-0" || name=="ffn_out-0" || name=="layer_out-0");
    }
    static bool callback(ggml_tensor * t, bool ask, void * user) {
        auto & p=*static_cast<Probe *>(user);
        if (!p.active) return false;
        if (ask) {
            if (p.inventory) p.nodes.push_back(tensor_info(t));
            return p.selected(t->name);
        }
        auto now=Clock::now();
        p.events.push_back({{"name",t->name},{"since_call_start_ms",ms(p.start,now)},{"tensor",tensor_info(t)}});
        p.seen.insert(t->name);
        if (p.mode=="transfer") {
            size_t bytes=ggml_nbytes(t); std::vector<uint8_t> data(bytes);
            json reads=json::array(),writes=json::array();
            for (int i=0;i<3;++i) {
                auto begun=Clock::now(); ggml_backend_tensor_get(t,data.data(),0,bytes); reads.push_back(ms(begun));
                begun=Clock::now(); ggml_backend_tensor_set(t,data.data(),0,bytes); writes.push_back(ms(begun));
            }
            p.transfers.push_back({{"name",t->name},{"bytes",bytes},{"get_ms",reads},{"set_ms",writes},{"tensor",tensor_info(t)}});
        }
        return true;
    }
};
struct Context {
    clip_init_result value{nullptr,nullptr};
    ~Context(){if(value.ctx_a)clip_free(value.ctx_a);if(value.ctx_v)clip_free(value.ctx_v);}
};
static json placement(clip_ctx * ctx) {
    json rows=json::array(); bool gpu=false;
    for (const auto & item:clip_get_mem_usage(ctx)) {
        auto type=ggml_backend_dev_type(item.first);
        rows.push_back({{"name",ggml_backend_dev_name(item.first)},{"type",int(type)},{"bytes",item.second}});
        gpu|=type!=GGML_BACKEND_DEVICE_TYPE_CPU && item.second>0;
    }
    if (!gpu) throw std::runtime_error("Expected GPU model allocation");
    return rows;
}
int main(int argc,char ** argv) {
    fs::path out; json report={{"status","failed"}};
    try {
        if (argc!=2) throw std::runtime_error("Usage: asr-encoder-gpu-profile REQUEST.json");
        auto request=read_json(argv[1]); out=request.at("output").get<std::string>();
        if (fs::exists(out)) throw std::runtime_error("Output directory must be new");
        fs::create_directories(out);
        if(prctl(PR_SET_DUMPABLE,0,0,0,0)!=0)throw std::runtime_error("Cannot disable dumps");
        const int frames=request.at("frames"), threads=request.at("threads"), repeats=request.at("repeats"), warmups=request.at("warmups");
        if ((frames!=100 && frames!=800)||threads<1||threads>8||repeats<1||repeats>8||warmups<1||warmups>2) throw std::runtime_error("Invalid limits/shape");
        std::string mode=request.at("mode");
        if(std::set<std::string>{"plain","coarse","detail","transfer","perf"}.count(mode)==0)throw std::runtime_error("Invalid mode");
        Probe probe; probe.mode=mode;
        bool callback=mode!="plain" && mode!="perf";
        report={{"status","running"},{"mode",mode},{"frames",frames},{"threads",threads},{"warmups",warmups},{"repeats",repeats},
                {"scope","synthetic native audio tower only; no text/FA/server/NPU"},{"cases",json::array()}};
        ggml_backend_load_all();
        std::string flash=request.value("flash_attention",std::string("auto"));
        if(flash!="auto" && flash!="disabled")throw std::runtime_error("Invalid flash attention request");
        report["flash_attention_request"]=flash;
        clip_context_params params{true,flash=="disabled"?CLIP_FLASH_ATTN_TYPE_DISABLED:CLIP_FLASH_ATTN_TYPE_AUTO,
                                   -1,-1,false,callback?Probe::callback:nullptr,&probe,false};
        auto begun=Clock::now(); Context model; model.value=clip_init(request.at("model").get<std::string>().c_str(),params);
        report["load_ms"]=ms(begun);
        if(!model.value.ctx_a||model.value.ctx_v)throw std::runtime_error("Expected audio-only context");
        report["placement_before"]=placement(model.value.ctx_a);
        bool stable=true; size_t case_index=0;
        for (const auto & item:request.at("cases")) {
            std::string name=item.at("name");
            auto input=read_array(item.at("input").get<std::string>(),128*frames);
            std::unique_ptr<clip_image_f32_batch,decltype(&clip_image_f32_batch_free)> batch(clip_image_f32_batch_init(),clip_image_f32_batch_free);
            begun=Clock::now(); clip_image_f32_batch_add_mel(batch.get(),128,frames,input.data()); double batch_ms=ms(begun);
            auto * image=clip_image_f32_get_img(batch.get(),0); int tokens=clip_n_output_tokens(model.value.ctx_a,image),width=clip_n_mmproj_embd(model.value.ctx_a);
            if(tokens!=13*frames/100||width!=2048)throw std::runtime_error("Output shape mismatch");
            std::vector<float> values(tokens*width),first;
            json c={{"name",name},{"input",item.at("input")},{"output_shape",{tokens,width}},{"batch_prepare_ms",batch_ms},
                    {"warmup_ms",json::array()},{"runs",json::array()}};
            for(int i=0;i<warmups+repeats;++i) {
                probe.active=callback; probe.inventory=callback && case_index==0 && i==0;
                probe.events=json::array(); probe.transfers=json::array(); probe.seen.clear();
                if(mode=="perf")std::cerr<<"PROFILE_CALL case="<<name<<" iteration="<<i<<" measured="<<(i>=warmups)<<'\n';
                probe.start=Clock::now();
                bool ok=clip_image_batch_encode(model.value.ctx_a,threads,batch.get(),values.data()); double wall=ms(probe.start);
                if(!ok||!std::all_of(values.begin(),values.end(),[](float x){return std::isfinite(x);}))throw std::runtime_error("Invalid GPU output");
                if(callback)for(const char * required:{"inp_chunks","after_conv_blocks","after_conv_out","after_transformer","projected"})
                    if(!probe.seen.count(required))throw std::runtime_error(std::string("Missing checkpoint: ")+required);
                if(mode=="detail")for(int layer=0;layer<24;++layer)
                    for(const auto & key:{"ffn_inp-"+std::to_string(layer),"layer_out-"+std::to_string(layer)})
                        if(!probe.seen.count(key))throw std::runtime_error("Missing layer checkpoint");
                if(i<warmups){c["warmup_ms"].push_back(wall);continue;}
                if(first.empty()){first=values;save_array(out/(name+".output.f32"),values);}
                auto diff=difference(values,first); stable&=diff["bitwise_equal"].get<bool>();
                c["runs"].push_back({{"wall_ms",wall},{"checkpoints",probe.events},{"transfers",probe.transfers},{"vs_first",diff}});
            }
            report["cases"].push_back(c); ++case_index;
        }
        report["graph_node_inventory"]=probe.nodes;
        report["placement_after"]=placement(model.value.ctx_a);
        report["repeat_bitwise_stable"]=stable;
        report["status"]=stable?"passed":"unstable";
    }catch(const std::exception & e){report["status"]="failed";report["error"]=e.what();}
    if(!out.empty()&&fs::exists(out)&&!fs::exists(out/"native.json")){std::ofstream f(out/"native.json");f<<report.dump(2)<<'\n';}
    std::cout<<json({{"status",report["status"]},{"output",out.string()}}).dump()<<'\n';
    return report["status"]=="passed"?0:1;
}
