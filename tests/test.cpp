#include "Tape.hpp"
#include <iostream>
#include <random>
#include <cmath>
#include <string>
namespace tp = Tape;
using TF = float;
using TT = tp::Tape<TF>;

static std::mt19937 rng(1234);
static TensorN::Tensor<TF> randt(std::vector<size_t> sh, float s=0.5f){
    return tp::util::randn<TF>(sh, s, rng);
}
static double fwd_loss(TT& t){ t.forward(); return (double)t.tensor("loss").raw_data()[0]; }
static double gcheck(TT& t, const std::string& p, double eps=1e-2){
    auto& P=t.tensor(p); float* d=P.raw_data(); size_t n=P.size();
    double mr=0;
    for(size_t i=0;i<n;i++){
        float o=d[i];
        d[i]=o+(float)eps; double lp=fwd_loss(t);
        d[i]=o-(float)eps; double lm=fwd_loss(t);
        d[i]=o;
        double num=(lp-lm)/(2*eps);
        double ana=t.grad(p).raw_data()[i];
        double den=std::max(1e-3, std::abs(num)+std::abs(ana));
        mr=std::max(mr, std::abs(num-ana)/den);
    }
    return mr;
}
static bool report(const char* name, std::initializer_list<double> errs, double tol=2e-2){
    double m=0; for(double e:errs) m=std::max(m,e);
    std::cout << name << " maxrel=" << m << (m<tol?"  PASS":"  FAIL") << "\n";
    return m<tol;
}
int main(){
    bool ok=true;
    {
        TT t;
        t.set("x", randt({4,3})); t.set("W1", randt({5,3})); t.set("b1", randt({5},0.1f));
        t.set("W2", randt({2,5})); t.set("b2", randt({2},0.1f));
        t.add(tp::make_linear<TF>("lin1","x","W1","b1","h"));
        t.add(tp::make_silu<TF>("act","h","a"));
        t.add(tp::make_linear<TF>("lin2","a","W2","b2","z"));
        t.add(tp::make_cross_entropy<TF>("ce","z","loss","dz",{0,1,0,1}));
        t.forward(); t.backward("loss");
        ok &= report("mlp+ce", {gcheck(t,"W1"),gcheck(t,"b1"),gcheck(t,"W2"),gcheck(t,"x")});
    }
    {
        TT t;
        t.set("x", randt({2,3})); t.set("W", randt({3,4}));
        t.set("g", TensorN::Tensor<TF>({2},{1.1f,0.9f}));
        t.add(tp::make_matmul<TF>("mm","x","W","m"));
        t.add(tp::make_transpose<TF>("tr","m","mt"));
        t.add(tp::make_rmsnorm<TF>("rn","mt","g","r"));
        t.add(tp::make_mul<TF>("sq","r","r","r2"));
        t.add(tp::make_sum_all<TF>("sum","r2","loss"));
        t.forward(); t.backward("loss");
        ok &= report("matmul+tr+rms", {gcheck(t,"W"),gcheck(t,"g"),gcheck(t,"x")});
    }
    {
        TT t;
        t.set("Q", randt({3,4})); t.set("K", randt({3,4})); t.set("V", randt({3,4}));
        t.add(tp::make_dense_mha<TF>("mha","Q","K","V","o",1,3,2,2,true));
        t.add(tp::make_sum_all<TF>("sum","o","loss"));
        t.forward(); t.backward("loss");
        ok &= report("dense_mha", {gcheck(t,"Q"),gcheck(t,"K"),gcheck(t,"V")});
    }
    {
        TT t;
        t.set("Q", randt({3,2})); t.set("K", randt({3,2})); t.set("V", randt({3,2}));
        t.add(tp::make_linear_attn<TF>("la","Q","K","V","o",1,3,2,2));
        t.add(tp::make_sum_all<TF>("sum","o","loss"));
        t.forward(); t.backward("loss");
        ok &= report("linear_attn", {gcheck(t,"Q"),gcheck(t,"K"),gcheck(t,"V")});
    }
    {
        TT t;
        t.set("x", randt({2,4}));
        t.set("gm", TensorN::Tensor<TF>({4},{1.f,1.2f,0.8f,1.1f}));
        t.set("bt", TensorN::Tensor<TF>({4},{0.1f,-0.2f,0.05f,0.0f}));
        t.add(tp::make_layernorm<TF>("ln","x","gm","bt","y"));
        t.add(tp::make_softmax<TF>("soft","y","p"));
        t.add(tp::make_sum_all<TF>("sum","p","loss"));
        t.forward(); t.backward("loss");
        ok &= report("layernorm+softmax", {gcheck(t,"gm"),gcheck(t,"bt"),gcheck(t,"x")});
    }
    {
        TT t;
        t.set("E", randt({5,3}));
        t.add(tp::make_embedding<TF>("emb","E","y",{0,2,2,4}));
        t.add(tp::make_sum_all<TF>("sum","y","loss"));
        t.forward(); t.backward("loss");
        ok &= report("embedding", {gcheck(t,"E")});
    }
    {
        using Net = tp::static_graph<TF,
            tp::node<"h", tp::tags::linear, "x","W","b">,
            tp::node<"a", tp::tags::silu, "h">,
            tp::node<"loss", tp::tags::sum_all, "a">>;
        Net net;
        TT t;
        t.set("x", randt({2,3})); t.set("W", randt({4,3})); t.set("b", randt({4},0.1f));
        net.forward(t); net.backward(t);
        auto ana = t.grad("W");
        auto& P=t.tensor("W"); float* d=P.raw_data();
        double eps=1e-2, mr=0; size_t n=P.size();
        for(size_t i=0;i<n;i++){
            float o=d[i];
            d[i]=o+(float)eps; net.forward(t); double lp=t.tensor("loss").raw_data()[0];
            d[i]=o-(float)eps; net.forward(t); double lm=t.tensor("loss").raw_data()[0];
            d[i]=o;
            double num=(lp-lm)/(2*eps); double a=ana.raw_data()[i];
            double den=std::max(1e-3,std::abs(num)+std::abs(a));
            mr=std::max(mr,std::abs(num-a)/den);
        }
        ok &= report("static_graph", {mr});
    }
    std::cout << (ok? "ALL PASS":"SOME FAIL") << "\n";
    return ok?0:1;
}
