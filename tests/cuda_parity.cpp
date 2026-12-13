#include "Tape.hpp"
#include <cstdio>
#include <iostream>
#include <cmath>
#include <random>
namespace tp = Tape;
using TF = float;
using TT = tp::Tape<TF>;

static TensorN::Tensor<TF> rt(std::vector<size_t> sh, float s, std::mt19937 &g){
    return tp::util::randn<TF>(sh, s, g);
}
static double maxdiff(const TensorN::Tensor<TF>&a,const TensorN::Tensor<TF>&b){
    return tp::util::max_abs_diff(a, b);
}
int main(){
    std::mt19937 g(7);
    const int B=8, D=16, H=24, V=32;
    auto W1=rt({(size_t)H,(size_t)D},0.3f,g), b1=rt({(size_t)H},0.1f,g);
    auto W2=rt({(size_t)V,(size_t)H},0.2f,g);
    auto X=rt({(size_t)B,(size_t)D},0.5f,g);
    std::vector<int64_t> tgt(B); for(int i=0;i<B;++i) tgt[i]=i%V;

    TT cpu;
    cpu.set("W1",W1); cpu.mark_param("W1");
    cpu.set("b1",b1); cpu.mark_param("b1");
    cpu.set("W2",W2); cpu.mark_param("W2");
    cpu.set("x",X);
    auto h_cpu = cpu.var("x") | tp::flow::linear("W1","b1") | tp::flow::silu; auto loss_cpu = tp::flow::ce_head<TF>(h_cpu, cpu.var("W2"), tgt, 4096);
    double lc = cpu.tensor(loss_cpu.key()).raw_data()[0];
    cpu.backward(loss_cpu.key());

    TT gpu;
    gpu.set_device(TT::Device::CUDA);
    printf("cuda ok=%d sm=%d.%d peakalloc=%.1f MB\n",(int)gpu.cuda_ready(),
           tp::cuda_be::backend().sm_major(), tp::cuda_be::backend().sm_minor(),
           gpu.cuda_peak_bytes()/1048576.0);
    gpu.set("W1",W1); gpu.mark_param("W1");
    gpu.set("b1",b1); gpu.mark_param("b1");
    gpu.set("W2",W2); gpu.mark_param("W2");
    gpu.set("x",X);
    auto h_gpu = gpu.var("x") | tp::flow::linear("W1","b1") | tp::flow::silu; auto loss_gpu = tp::flow::ce_head<TF>(h_gpu, gpu.var("W2"), tgt, 4096);
    gpu.sync();
    double lg = gpu.tensor(loss_gpu.key()).raw_data()[0];
    printf("loss cpu=%.6f gpu=%.6f diff=%.3g\n",lc,lg,std::fabs(lc-lg));
    gpu.backward(loss_gpu.key());
    gpu.sync();
    double worst = 0;
    std::string worst_name;
    for (auto &kv : cpu.grads) {
        auto &gb = gpu.grad(kv.first); // downloads the device mirror
        double na = 0, nb = 0, d = maxdiff(kv.second, gb);
        for (size_t i = 0; i < kv.second.size(); ++i) {
            na += (double)kv.second.raw_data()[i] * kv.second.raw_data()[i];
            nb += (double)gb.raw_data()[i] * gb.raw_data()[i];
        }
        if (d > worst) { worst = d; worst_name = kv.first; }
        std::cout << "grad " << kv.first << " maxdiff=" << d
                  << " |cpu|=" << std::sqrt(na) << " |gpu|=" << std::sqrt(nb) << std::endl;
    }
    bool ok = std::fabs(lc - lg) < 2e-5 && worst < 5e-4;
    printf("loss diff=%.3g  worst grad '%s' diff=%.3g\n", std::fabs(lc - lg),
           worst_name.c_str(), worst);
    printf("%s\n", ok ? "CUDA PASS" : "CUDA FAIL");
    return ok ? 0 : 1;
}
