#include "Tape.hpp"
#include <iostream>
#include <random>
#include <cmath>
#include <string>
#include <vector>
namespace tp=Tape; using TF=float; using TT=tp::Tape<TF>;
static std::mt19937 rng(99);
static TensorN::Tensor<TF> randt(std::vector<size_t> sh, float s=0.4f){
    return tp::util::randn<TF>(sh, s, rng);
}
static bool near(const TensorN::Tensor<TF>&a, const TensorN::Tensor<TF>&b, float tol=1e-5f){
    if (a.size() != b.size()) return false;
    return tp::util::max_abs_diff(a, b) <= (double)tol;
}
static double gcheck(TT& t,const std::string& p,const std::string& lk,double eps=1e-2){
    auto& P=t.tensor(p); float* d=P.raw_data(); double mr=0;
    for(size_t i=0;i<P.size();++i){ float o=d[i];
        d[i]=o+(float)eps; t.forward(); double lp=t.tensor(lk).raw_data()[0];
        d[i]=o-(float)eps; t.forward(); double lm=t.tensor(lk).raw_data()[0];
        d[i]=o;
        double num=(lp-lm)/(2*eps), ana=t.grad(p).raw_data()[i];
        double den=std::max(1e-3,std::abs(num)+std::abs(ana));
        mr=std::max(mr,std::abs(num-ana)/den);
    } return mr;
}
template <typename TapeT>
void build_mlp(TapeT& t, const std::vector<TensorN::Tensor<TF>>& d, std::string& ykey, std::string& lkey){
    auto x = t.input("x", d[0]);
    auto W1 = t.param("W1", d[1]); auto b1 = t.param("b1", d[2]);
    auto W2 = t.param("W2", d[3]); auto b2 = t.param("b2", d[4]);
    auto y = x | tp::flow::linear(W1, b1) | tp::flow::silu() | tp::flow::linear(W2, b2);
    auto loss = tp::flow::cross_entropy(y, {0,1,0,1});
    ykey = y.key(); lkey = loss.key();
}
int main(){
    bool ok=true;
    std::vector<TensorN::Tensor<TF>> d = {randt({4,3}), randt({5,3}), randt({5},0.1f),
                                          randt({2,5}), randt({2},0.1f)};

    // 1) eager flow MLP: numerical gradient check
    {
        TT t; // default = Eager
        std::string yk, lk; build_mlp(t, d, yk, lk);
        std::cout << "eager ops=" << t.num_ops() << " (built+run eagerly)\n";
        t.backward(lk);
        double e1=gcheck(t,"W1",lk), e2=gcheck(t,"x",lk), e3=gcheck(t,"W2",lk);
        double m=std::max({e1,e2,e3});
        std::cout << "flow eager gradcheck maxrel=" << m << (m<3e-2?"  PASS":"  FAIL") << std::endl;
        ok &= (m<3e-2);
    }

    // 2) same graph: Eager vs Async must match exactly
    {
        TT e;                    // eager
        TT a(4);                 // async
        std::string ey, el, ay, al;
        build_mlp(e, d, ey, el);
        build_mlp(a, d, ay, al);
        a.forward();
        e.backward(el); a.backward(al);
        bool same = near(e.tensor(ey), a.tensor(ay), 1e-6f)
                 && near(e.grad("W1"), a.grad("W1"), 1e-6f)
                 && near(e.grad("W2"), a.grad("W2"), 1e-6f)
                 && near(e.grad("x"),  a.grad("x"),  1e-6f);
        std::cout << "eager/async same graph=" << (same?"PASS":"FAIL") << std::endl;
        ok &= same;
    }

    // 3) lambda map / zip_with gradient check
    {
        TT t;
        auto x = t.input("x", randt({2,3}));
        auto y = t.input("yy", randt({2,3}));
        auto h = x | tp::flow::map([](float v){ return std::tanh(v); },
                                   [](float, float yv){ return 1.f - yv*yv; });
        auto z = h | tp::flow::zip_with(y.key(),
                     [](float a, float b){ return a*b + a; },
                     [](float a, float b){ return b + 1.f; },
                     [](float a, float b){ return a; });
        auto loss = z | tp::flow::sum_all();
        std::string lk = loss.key();
        t.backward(lk);
        double m=std::max({gcheck(t,"x",lk), gcheck(t,"yy",lk)});
        std::cout << "lambda map/zip gradcheck maxrel=" << m << (m<3e-2?"  PASS":"  FAIL") << std::endl;
        ok &= (m<3e-2);
    }

    // 4) std::ranges interop on Var
    {
        TT t;
        auto x = t.input("r", TensorN::Tensor<TF>({8},{0,1,2,3,4,5,6,7}));
        auto evens = x | std::views::filter([](float v){ return ((int)v % 2) == 0; });
        auto evec = tp::flow::to_vector(evens);
        auto sq = x | std::views::transform([](float v){ return v*v; }) | std::views::take(3);
        auto svec = tp::flow::to_vector(sq);
        auto host = tp::flow::from_range(t, "sqT", {3}, sq);
        bool okr = (evec == std::vector<float>({0,2,4,6}))
                && (svec == std::vector<float>({0,1,4}))
                && near(host.tensor(), TensorN::Tensor<TF>({3},{0,1,4}));
        std::cout << "std::views interop=" << (okr?"PASS":"FAIL") << std::endl;
        ok &= okr;

        // 5) adaptor composition:  x | (linear | silu)
        auto block = tp::flow::linear("W9","b9") | tp::flow::silu();
        t.set("W9", randt({3,8})); t.set("b9", randt({3},0.1f));
        auto x2 = t.input("x2", randt({2,8}));
        auto yc = x2 | block;
        (void)yc;
        std::cout << "adaptor composition ops=" << t.num_ops() << " (expect 2)\n";
        ok &= (t.num_ops() == 2);
    }

    // 6) runtime loop builds the same graph as an unrolled chain
    {
        TT a, b;
        auto build_loop = [](TT& t, const std::vector<TensorN::Tensor<TF>>& ws){
            auto h = t.input("x", ws[0]);
            t.set("L0.W", ws[1]); t.set("L0.b", ws[2]);
            t.set("L1.W", ws[3]); t.set("L1.b", ws[4]);
            for(int i=0;i<2;++i){
                std::string w="L"+std::to_string(i)+".W", bb="L"+std::to_string(i)+".b";
                h = h | tp::flow::linear(w, bb) | tp::flow::silu();
            }
            auto loss = h | tp::flow::sum_all();
            return std::pair<std::string,std::string>(h.key(), loss.key());
        };
        std::vector<TensorN::Tensor<TF>> ws = {randt({2,2}), randt({3,2}), randt({3},0.1f),
                                               randt({2,3}), randt({2},0.1f)};
        auto ra = build_loop(a, ws);
        // unrolled equivalent on b
        auto x = b.input("x", ws[0]);
        b.set("L0.W", ws[1]); b.set("L0.b", ws[2]);
        b.set("L1.W", ws[3]); b.set("L1.b", ws[4]);
        auto y = x | tp::flow::linear("L0.W","L0.b") | tp::flow::silu()
                   | tp::flow::linear("L1.W","L1.b") | tp::flow::silu();
        auto loss = y | tp::flow::sum_all();
        bool sameg = near(a.tensor(ra.first), b.tensor(y.key()), 1e-6f);
        a.backward(ra.second); b.backward(loss.key());
        sameg = sameg && near(a.grad("L0.W"), b.grad("L0.W"), 1e-6f);
        std::cout << "runtime-loop == unrolled=" << (sameg?"PASS":"FAIL") << std::endl;
        ok &= sameg;
    }

    std::cout << (ok?"ALL PASS":"SOME FAIL") << std::endl;
    return ok?0:1;
}
