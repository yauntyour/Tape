#include "Tape.hpp"
#include <iostream>
#include <random>
#include <cmath>
#include <string>
namespace tp=Tape; using TF=float; using TT=tp::Tape<TF>;
static std::mt19937 rng(42);
static TensorN::Tensor<TF> randt(std::vector<size_t> sh, float s=0.4f){
    return tp::util::randn<TF>(sh, s, rng);
}
static TensorN::Tensor<TF> urandt(std::vector<size_t> sh, float lo, float hi){
    return tp::util::urand<TF>(sh, lo, hi, rng);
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
    bool ok=true; const int B=1,H=1,L=3,Dk=2,Dv=2;
    // GLA (scalar alpha)
    {
        TT t;
        t.set("q",randt({B,H,L,Dk})); t.set("k",randt({B,H,L,Dk})); t.set("v",randt({B,H,L,Dv}));
        t.set("a",urandt({B,H,L,1},0.6f,0.95f));
        t.add(tp::make_gla<TF>("gla","q","k","v","a","o",B,H,L,Dk,Dv));
        t.add(tp::make_sum_all<TF>("sum","o","loss"));
        t.forward(); t.backward("loss");
        ok&=report("GLA",{gcheck(t,"q"),gcheck(t,"k"),gcheck(t,"v"),gcheck(t,"a")});
    }
    // Retention (constant gamma)
    {
        TT t;
        t.set("q",randt({B,H,L,Dk})); t.set("k",randt({B,H,L,Dk})); t.set("v",randt({B,H,L,Dv}));
        t.add(tp::make_retention<TF>("ret","q","k","v","o",B,H,L,Dk,Dv,0.8f));
        t.add(tp::make_sum_all<TF>("sum","o","loss"));
        t.forward(); t.backward("loss");
        ok&=report("Retention",{gcheck(t,"q"),gcheck(t,"k"),gcheck(t,"v")});
    }
    // DeltaNet
    {
        TT t;
        t.set("q",randt({B,H,L,Dk})); t.set("k",randt({B,H,L,Dk})); t.set("v",randt({B,H,L,Dv}));
        t.set("b",urandt({B,H,L,1},0.1f,0.6f));
        t.add(tp::make_deltanet<TF>("dn","q","k","v","b","o",B,H,L,Dk,Dv));
        t.add(tp::make_sum_all<TF>("sum","o","loss"));
        t.forward(); t.backward("loss");
        ok&=report("DeltaNet",{gcheck(t,"q"),gcheck(t,"k"),gcheck(t,"v"),gcheck(t,"b")});
    }
    // GDN (scalar alpha + beta)
    {
        TT t;
        t.set("q",randt({B,H,L,Dk})); t.set("k",randt({B,H,L,Dk})); t.set("v",randt({B,H,L,Dv}));
        t.set("a",urandt({B,H,L,1},0.6f,0.95f)); t.set("b",urandt({B,H,L,1},0.1f,0.6f));
        t.add(tp::make_gdn<TF>("gdn","q","k","v","a","b","o",B,H,L,Dk,Dv));
        t.add(tp::make_sum_all<TF>("sum","o","loss"));
        t.forward(); t.backward("loss");
        ok&=report("GDN",{gcheck(t,"q"),gcheck(t,"k"),gcheck(t,"v"),gcheck(t,"a"),gcheck(t,"b")});
    }
    // KDA (per-channel alpha + beta)
    {
        TT t;
        t.set("q",randt({B,H,L,Dk})); t.set("k",randt({B,H,L,Dk})); t.set("v",randt({B,H,L,Dv}));
        t.set("a",urandt({B,H,L,Dk},0.6f,0.95f)); t.set("b",urandt({B,H,L,1},0.1f,0.6f));
        t.add(tp::make_kda<TF>("kda","q","k","v","a","b","o",B,H,L,Dk,Dv));
        t.add(tp::make_sum_all<TF>("sum","o","loss"));
        t.forward(); t.backward("loss");
        ok&=report("KDA",{gcheck(t,"q"),gcheck(t,"k"),gcheck(t,"v"),gcheck(t,"a"),gcheck(t,"b")});
    }
    // FCDA (q,k,v,b,w,alpha,s,gamma)
    {
        TT t;
        t.set("q",randt({B,H,L,Dk})); t.set("k",randt({B,H,L,Dk}));
        t.set("v",randt({B,H,L,Dv})); t.set("b",randt({B,H,L,Dk},0.3f));
        t.set("w",randt({B,H,L,Dv},0.3f)); t.set("a",urandt({B,H,L,Dk},0.6f,0.95f));
        t.set("s",urandt({B,H,L,2},0.1f,0.6f)); t.set("g",urandt({B,H,L,1},0.3f,0.8f));
        t.add(tp::make_fcda<TF>("fcda","q","k","v","b","w","a","s","g","o",B,H,L,Dk,Dv,2));
        t.add(tp::make_sum_all<TF>("sum","o","loss"));
        t.forward(); t.backward("loss");
        ok&=report("FCDA",{gcheck(t,"q"),gcheck(t,"k"),gcheck(t,"v"),gcheck(t,"b"),
                           gcheck(t,"w"),gcheck(t,"a"),gcheck(t,"s"),gcheck(t,"g")});
    }
    std::cout<<(ok?"ALL PASS":"SOME FAIL")<<std::endl;
    return ok?0:1;
}
