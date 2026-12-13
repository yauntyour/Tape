#include "Tape.hpp"
#include <iostream>
#include <random>
#include <cmath>
#include <string>
namespace tp=Tape; using TF=float; using TT=tp::Tape<TF>;
static std::mt19937 rng(7);
static TensorN::Tensor<TF> randt(std::vector<size_t> sh, float s=0.5f){
    return tp::util::randn<TF>(sh, s, rng);
}
static double fwd_loss(TT& t){ t.forward(); return (double)t.tensor("loss").raw_data()[0]; }
static double gcheck(TT& t,const std::string& p,double eps=1e-2){
    auto& P=t.tensor(p); float* d=P.raw_data(); double mr=0;
    for(size_t i=0;i<P.size();++i){ float o=d[i];
        d[i]=o+(float)eps; double lp=fwd_loss(t);
        d[i]=o-(float)eps; double lm=fwd_loss(t); d[i]=o;
        double num=(lp-lm)/(2*eps), ana=t.grad(p).raw_data()[i];
        double den=std::max(1e-3,std::abs(num)+std::abs(ana));
        mr=std::max(mr,std::abs(num-ana)/den);
    } return mr;
}
static bool report(const char* n,std::initializer_list<double> e,double tol=3e-2){
    double m=0; for(double x:e) m=std::max(m,x);
    std::cout<<n<<" maxrel="<<m<<(m<tol?"  PASS":"  FAIL")<<std::endl; return m<tol;
}
int main(){
    bool ok=true;
    // diamond: shared input consumed by two linears (concurrent grad accumulation)
    {
        TT t; t.set("x",randt({3,2})); t.set("Wa",randt({2,2})); t.set("Wb",randt({2,2}));
        t.add(tp::make_linear_nobias<TF>("la","x","Wa","ha"));
        t.add(tp::make_linear_nobias<TF>("lb","x","Wb","hb"));
        t.add(tp::make_add<TF>("add","ha","hb","s"));
        t.add(tp::make_sum_all<TF>("sum","s","loss"));
        t.forward(); t.backward("loss");
        ok&=report("diamond",{gcheck(t,"x"),gcheck(t,"Wa"),gcheck(t,"Wb")});
    }
    // swiglu
    {
        TT t; t.set("gu",randt({2,4}));
        t.add(tp::make_swiglu<TF>("sg","gu","hid",2));
        t.add(tp::make_sum_all<TF>("sum","hid","loss"));
        t.forward(); t.backward("loss");
        ok&=report("swiglu",{gcheck(t,"gu")});
    }
    // rope
    {
        TT t; t.set("x",randt({2,2}));
        t.add(tp::make_rope<TF>("rope","x","y",1,2,1,2,2,0));
        t.add(tp::make_sum_all<TF>("sum","y","loss"));
        t.forward(); t.backward("loss");
        ok&=report("rope",{gcheck(t,"x")});
    }
    // topk_norm
    {
        TT t;
        t.set("gs",TensorN::Tensor<TF>({3,4},{0.1f,0.5f,0.2f,0.9f, 0.7f,0.2f,0.6f,0.1f, 0.3f,0.8f,0.4f,0.5f}));
        t.add(tp::make_topk_norm<TF>("topk","gs","w",2));
        t.add(tp::make_sum_all<TF>("sum","w","loss"));
        t.forward(); t.backward("loss");
        ok&=report("topk_norm",{gcheck(t,"gs")});
    }
    // bias + permute + sum_axis
    {
        TT t; t.set("x",randt({2,3})); t.set("b",randt({3},0.2f));
        t.add(tp::make_bias_add<TF>("bias","x","b","y"));
        t.add(tp::make_permute<TF>("perm","y","p",{1,0}));
        t.add(tp::make_sum_axis<TF>("sa","p","s",1));
        t.add(tp::make_sum_all<TF>("sum","s","loss"));
        t.forward(); t.backward("loss");
        ok&=report("bias+permute+sum_axis",{gcheck(t,"x"),gcheck(t,"b")});
    }
    // chain: gelu_tanh -> tanh -> scale -> clamp -> l2norm -> log_softmax
    {
        TT t; t.set("x",randt({2,3}));
        t.add(tp::make_gelu_tanh<TF>("g","x","a"));
        t.add(tp::make_tanh<TF>("th","a","b"));
        t.add(tp::make_scale<TF>("sc","b","c",0.5f));
        t.add(tp::make_clamp<TF>("cl","c","d",-2.0f,2.0f));
        t.add(tp::make_l2norm_rows<TF>("l2","d","e",1e-6f));
        t.add(tp::make_log_softmax<TF>("lsm","e","loss_"));
        t.add(tp::make_sum_all<TF>("sum","loss_","loss"));
        t.forward(); t.backward("loss");
        ok&=report("unary chain",{gcheck(t,"x")});
    }
    // mse
    {
        TT t; t.set("p",randt({2,3})); t.set("q",randt({2,3}));
        t.add(tp::make_mse<TF>("mse","p","q","loss"));
        t.forward(); t.backward("loss");
        ok&=report("mse",{gcheck(t,"p"),gcheck(t,"q")});
    }
    // kl
    {
        TT t; t.set("mu",randt({4},0.3f)); t.set("lv",randt({4},0.3f));
        t.add(tp::make_kl<TF>("kl","mu","lv","loss",0.5f));
        t.forward(); t.backward("loss");
        ok&=report("kl",{gcheck(t,"mu"),gcheck(t,"lv")});
    }
    // scatter (combine) with per-row gate
    {
        TT t; t.set("delta",randt({2,2})); t.set("gate",randt({2},0.2f));
        t.add(tp::make_scatter<TF>("scat","delta","gate","y",{0,2},3));
        t.add(tp::make_sum_all<TF>("sum","y","loss"));
        t.forward(); t.backward("loss");
        ok&=report("scatter",{gcheck(t,"delta"),gcheck(t,"gate")});
    }
    std::cout<<(ok?"ALL PASS":"SOME FAIL")<<std::endl;
    return ok?0:1;
}
