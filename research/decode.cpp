// llama.cpp aa16847, greedy-free CPU inference. stdout is a token stream.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "llama.h"
int main(int argc,char** argv){
    if(argc!=6) return 2;
    llama_backend_init();
    auto opts=llama_model_default_params();
    opts.n_gpu_layers=0;
    opts.use_extra_bufts=false;
    ggml_backend_dev_t cpu_only[] = { nullptr };
    opts.devices = cpu_only;
    auto model=llama_model_load_from_file(argv[1],opts);
    if(!model)return 3;
    auto v=llama_model_get_vocab(model);
    auto params=llama_context_default_params();
    params.n_ctx=512;
    params.n_threads=params.n_threads_batch=1;
    auto ctx=llama_init_from_model(model,params);
    if(!ctx)return 4;
    auto s=llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(s,llama_sampler_init_penalties(llama_vocab_n_tokens(v),512,1,0,atof(argv[4])));
    llama_sampler_chain_add(s,llama_sampler_init_top_k(20));
    llama_sampler_chain_add(s,llama_sampler_init_top_p(.95f,1));
    llama_sampler_chain_add(s,llama_sampler_init_temp(.6f));
    llama_sampler_chain_add(s,llama_sampler_init_dist(atoi(argv[3])));
    std::vector<llama_token> ids(256);
    int n=llama_tokenize(v,argv[5],strlen(argv[5]),ids.data(),256,true,true);
    if(n<=0)return 5;
    auto batch=llama_batch_ext_init(ctx);
    int pos=0, i=0;
    for(;i<atoi(argv[2]);i++){
        llama_batch_ext_clear(batch);
        for(int j=0;j<n;++j){
            int k=llama_batch_ext_add_token(batch,0,ids[j]);
            llama_batch_ext_set_pos(batch,k,&pos);
            ++pos;
        }
        llama_batch_ext_set_output_logits(batch,n-1,true);
        if(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch))return 6;
        auto token=llama_sampler_sample(s,ctx,-1);
        if(llama_vocab_is_eog(v,token))break;
        char buf[8192];
        int bytes=llama_token_to_piece(v,token,buf,sizeof(buf),0,true);
        if(bytes<0)return 7;
        fwrite(buf,1,bytes,stdout);
        ids[0]=token;
        n=1;
    }
    printf("\n%d\n",i);
    llama_batch_ext_free(batch);
    llama_sampler_free(s);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
