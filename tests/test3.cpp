#include "Tape.hpp"
#include <cstdio>
#include <cmath>
namespace tp=Tape;
int main(){
  using BF = TensorN::bfloat16;
  tp::Tape<BF> t(2);
  t.set("x", TensorN::Tensor<BF>({2,2}, {BF(1),BF(2),BF(3),BF(4)}));
  t.set("y", TensorN::Tensor<BF>({2,2}, {BF(1),BF(1),BF(1),BF(1)}));
  t.set("W", TensorN::Tensor<BF>({2,2}, {BF(0.5f),BF(0.1f),BF(-0.2f),BF(0.3f)}));
  t.add(tp::make_add<BF>("add","x","y","z"));
  t.add(tp::make_matmul<BF>("mm","z","W","o"));
  t.forward();
  printf("bf16 o=%f %f %f %f\n",(float)t.tensor("o").raw_data()[0],(float)t.tensor("o").raw_data()[1],(float)t.tensor("o").raw_data()[2],(float)t.tensor("o").raw_data()[3]);
  t.backward("o");
  bool fin=true;
  for(auto& nm:{"x","y","W"}){ auto&g=t.grad(nm); for(size_t i=0;i<g.size();++i) if(!std::isfinite((float)g.raw_data()[i])) fin=false; }
  printf("bf16 grads finite=%d dx00=%f\n",(int)fin,(float)t.grad("x").raw_data()[0]);
  bool threw=false;
  try { t.add(tp::make_layernorm<BF>("ln","x","x","x","ly")); }
  catch(const std::exception& e){ threw=true; printf("gate ok: %s\n", e.what()); }
  return (threw&&fin)?0:1;
}
