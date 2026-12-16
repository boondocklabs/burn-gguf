// External llama.cpp reference probe for comparison with benches/gguf.rs.
// Uses the installed llama.cpp C API and dynamically loaded ggml Metal backend.
// Build and run as described in GGUF-COMPATIBILITY.md.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "gguf.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
using Clock=std::chrono::steady_clock;
static double elapsed(Clock::time_point t) {
 return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
static double median(std::vector<double> v) {
 std::sort(v.begin(),v.end());return v[v.size()/2];
}
static void check(bool ok,const char*stage) {
 if(!ok){std::cerr<<stage<<" failed\n";std::exit(4);}
}
static int kernels(const char *file) {
 auto * be=ggml_backend_init_by_name("MTL0",nullptr);
 check(be,"Metal device");
 auto *g=gguf_init_from_file(file,{.no_alloc=true,.ctx=nullptr});
 check(g,"read GGUF");
 std::ifstream f(file,std::ios::binary);
 struct Case {const char*name;int cols,rows,experts,n;};
 for(const auto &[name,cols,rows,e,n]: {
  Case{"blk.0.attn_v.weight",2048,512,1,1}, Case{"blk.0.attn_v.weight",2048,512,1,32},
  Case{"token_embd.weight",2048,262144,1,1}, Case{"blk.2.ffn_gate_exps.weight",2048,768,128,1},
  Case{"blk.2.ffn_gate_exps.weight",2048,768,128,32}}) {
  auto *c=ggml_init({.mem_size=1024*1024,.mem_buffer=nullptr,.no_alloc=true});
  auto idx=gguf_find_tensor(g,name);
  check(idx>=0,"tensor index");
  const auto type=gguf_get_tensor_type(g,idx);
  auto *w=ggml_new_tensor_3d(c,type,cols,rows,e);
  auto *x=e==1?ggml_new_tensor_2d(c,GGML_TYPE_F32,cols,n):ggml_new_tensor_3d(c,GGML_TYPE_F32,cols,1,n);
  auto *ids=e==1?nullptr:ggml_new_tensor_2d(c,GGML_TYPE_I32,8,n);
  auto *out=e==1?ggml_mul_mat(c,w,x):ggml_mul_mat_id(c,w,x,ids);
  auto *graph=ggml_new_graph_custom(c,16,false);
  ggml_build_forward_expand(graph,out);
  auto * buf=ggml_backend_alloc_ctx_tensors(c,be);
  check(buf,"alloc Metal buffers");check(ggml_backend_supports_op(be,out),"supports op");
  {
   std::vector<char> raw(ggml_nbytes(w));
   f.seekg(gguf_get_data_offset(g)+gguf_get_tensor_offset(g,idx));
   check(bool(f.read(raw.data(),raw.size())),"read tensor");
   ggml_backend_tensor_set(w,raw.data(),0,raw.size());
  }
  std::vector<float>xv(n*cols);
  for(int i=0;i<(int)xv.size();i++)xv[i]=float((i*17+11)%101)/53.f-50.f/53.f;
  ggml_backend_tensor_set(x,xv.data(),0,xv.size()*4);
  if(ids) {
   std::vector<int32_t> v(n*8);
   for(int i=0;i<(int)v.size();i++)v[i]=(i*13+7)%e;
   ggml_backend_tensor_set(ids,v.data(),0,v.size()*4);
  }
  std::vector<double> times;
  for(int i=0;i<24;i++) {
   auto t=Clock::now();
   check(ggml_backend_graph_compute(be,graph)==GGML_STATUS_SUCCESS,"Metal graph");
   if(i>=4) times.push_back(elapsed(t));
  }
  printf("%s batch=%d %.4f ms\n",name,n,median(times));
  ggml_backend_buffer_free(buf); ggml_free(c);
 }
 gguf_free(g);ggml_backend_free(be);return 0;
}
static std::vector<llama_token> tokens(std::string file) {
 std::ifstream f(file,std::ios::binary);
 llama_token i; std::vector<llama_token> v;
 while(f.read((char*)&i,sizeof(i)))v.push_back(i);
 return v;
}
int main(int argc,char **argv) {
 if(argc<3)return 2;
 ggml_backend_load_all();
 if(std::string(argv[2])=="kernels")return kernels(argv[1]);
 if(argc<4)return 3;
 std::string dir=argv[3]; auto p=tokens(dir+"/prompt.bin"), g=tokens(dir+"/generated.bin");
 check(p.size()>0 && g.size()>=16,"token file");
 auto mp=llama_model_default_params();mp.n_gpu_layers=99;
 auto ti=Clock::now(); auto *m=llama_model_load_from_file(argv[1],mp);
 check(m,"load model");printf("load %.3f ms\n",elapsed(ti));std::fflush(stdout);
 auto cp=llama_context_default_params(); cp.n_ctx=256;cp.n_batch=256;cp.n_ubatch=256;
 const size_t chunk=argc>4?std::stoul(argv[4]):32;
 check(chunk>0 && chunk<=256,"chunk 1..256");
 cp.type_k=GGML_TYPE_F16;cp.type_v=GGML_TYPE_F16;
 auto *ctx=llama_init_from_model(m,cp);check(ctx,"context");
 std::vector<int8_t> skip_logits(chunk, 0);
 auto run=[&](llama_token * ids,int n,bool logits) {
  auto batch=llama_batch_get_one(ids,n);
  if(!logits) batch.logits=skip_logits.data();
  check(llama_decode(ctx,batch)==0,"llama_decode");
  if(logits) check(llama_get_logits_ith(ctx,-1),"logits");
 };
 for(int i=0;i<3;i++) {
  llama_memory_clear(llama_get_memory(ctx),false);
  auto t=Clock::now();
  for(size_t j=0;j<p.size();j+=chunk)run(p.data()+j,std::min(chunk,p.size()-j),j+chunk>=p.size());
  auto prefill=elapsed(t);std::vector<double> decode;
  for(size_t j=0;j<16;j++){auto start=Clock::now();run(g.data()+j,1,true);decode.push_back(elapsed(start));}
  double total=0; for(auto step:decode) total+=step;
  printf("run=%d prefill_ms=%.3f decode_window_ms=%.3f first_decode_ms=%.3f warm_decode_median_ms=%.3f\n",i,prefill,total,decode[0],median({decode.begin()+3,decode.end()})); std::fflush(stdout);
 }
 llama_free(ctx);llama_model_free(m);
}
