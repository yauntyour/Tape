#include "Tape.hpp"
#include <cmath>
#include <cstdio>
#include <filesystem>

namespace tp = Tape;
using TF = float;
using TT = tp::Tape<TF>;

int main()
{
    bool ok = true;
    std::mt19937 g(5);

    auto a = tp::util::randn<TF>({2, 3}, 0.5f, g);
    auto b = tp::util::filled<TF>({2, 3}, 2.f);
    auto c = tp::util::urand<TF>({2, 3}, -1.f, 1.f, g);
    ok &= a.shape() == std::vector<size_t>({2, 3}) && a.size() == 6;
    ok &= b.size() == 6;
    for (size_t i = 0; i < b.size(); ++i) ok &= b.raw_data()[i] == 2.f;
    for (size_t i = 0; i < c.size(); ++i) ok &= c.raw_data()[i] >= -1.f && c.raw_data()[i] <= 1.f;
    ok &= std::abs(tp::util::norm(b) - std::sqrt(24.0)) < 1e-9;
    ok &= tp::util::max_abs_diff(a, a) == 0.0;
    ok &= tp::util::max_abs_diff(a, c) > 0.0;

    TT t;
    ok &= !tp::util::select_device(t, tp::util::DevicePreference::CPU);
    ok &= tp::util::device_string(false).find("CPU") != std::string::npos;

    char arg0[] = "x", arg1[] = "--steps", arg2[] = "7", arg3[] = "--cpu";
    char *argv[] = {arg0, arg1, arg2, arg3};
    ok &= tp::util::int_arg(4, argv, "--steps", 1) == 7;
    ok &= tp::util::has_flag(4, argv, "--cpu");
    ok &= tp::util::str_arg(4, argv, "--out", "def") == "def";

    // Optimizer parameter accounting.
    TT t2;
    TT::Optimizer opt(t2, false);
    opt.add("W", tp::util::filled<TF>({3, 4}, 0.f));
    opt.add("b", tp::util::filled<TF>({4}, 0.f));
    ok &= opt.num_params() == 16;

    // safetensors write -> read round-trip through TensorN/core/HF.
    std::error_code ec;
    std::filesystem::create_directories("tests/build", ec);
    const std::string path = "tests/build/util.st";
    tp::io::SafeTensorsWriter w;
    w.add("a", a);
    w.add("b", b);
    w.save(path);
    auto back = tp::io::load_safetensors<TF>(path);
    ok &= back.size() == 2 && back.count("a") && back.count("b");
    if (back.count("a"))
    {
        auto &r = back["a"];
        ok &= r.shape() == a.shape() && r.size() == a.size();
        for (size_t i = 0; i < a.size(); ++i) ok &= r.raw_data()[i] == a.raw_data()[i];
    }

    std::printf("utilities: factories/device/cli/norm=%s  num_params=%zu  "
                "safetensors(round-trip)=%s  %s\n",
                "ok", opt.num_params(), back.size() == 2 ? "ok" : "FAIL",
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
