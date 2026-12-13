#!/usr/bin/env python
# PyTorch side of the Tape-vs-PyTorch benchmark.
# Saves a shared safetensors file so the C++ Tape engine runs the *same* model.
import argparse, time, threading
import torch
import torch.nn.functional as F
import psutil
from safetensors.torch import save_file, load_file

# ---- config (must match bench_tape.cpp) -----------------------------------
B, D, H, V = 64, 256, 512, 4096
STEPS, WARMUP, CHUNK = 30, 3, 1024
LR, WD = 1e-3, 0.01


class PeakRSS:
    """Background sampler: peak working set (RSS) during a measured region."""
    def __init__(self):
        self.peak = 0; self.stop = False

    def _run(self):
        p = psutil.Process()
        while not self.stop:
            self.peak = max(self.peak, p.memory_info().rss)
            time.sleep(0.002)

    def start(self):
        self.peak = psutil.Process().memory_info().rss
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def finish(self):
        self.stop = True; self.thread.join()
        return self.peak / (1024.0 * 1024.0)


def save_weights(path, params, x, y):
    d = {k: v.detach().to("cpu", torch.float32).contiguous() for k, v in params.items()}
    d["x"] = x.detach().to("cpu", torch.float32).contiguous()
    d["targets"] = y.detach().to("cpu").to(torch.int64).contiguous()
    save_file(d, path)


def load_weights(path):
    d = load_file(path)
    y = d.pop("targets")
    return d, y


def make_model(params, device):
    class MLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.W1 = torch.nn.Parameter(params["W1"].to(device))
            self.b1 = torch.nn.Parameter(params["b1"].to(device))
            self.W2 = torch.nn.Parameter(params["W2"].to(device))
            self.b2 = torch.nn.Parameter(params["b2"].to(device))
            self.W3 = torch.nn.Parameter(params["W3"].to(device))

        def forward(self, x):
            h = F.silu(F.linear(x, self.W1, self.b1))
            h = F.silu(F.linear(h, self.W2, self.b2))
            return F.linear(h, self.W3, None)

    return MLP()


def state_parts(model, opt):
    p = g = 0
    for q in model.parameters():
        p += q.numel() * q.element_size()
        if q.grad is not None:
            g += q.grad.numel() * q.grad.element_size()
    a = 0
    for q in model.parameters():
        st = opt.state.get(q, {})
        for k in ("exp_avg", "exp_avg_sq"):
            if k in st:
                a += st[k].numel() * st[k].element_size()
    return p, g, a


def state_bytes(model):
    n = 0
    for p in model.parameters():
        n += p.numel() * p.element_size()
        if p.grad is not None:
            n += p.grad.numel() * p.grad.element_size()
    return n


def run_cpu(weights_path, bf16, threads):
    torch.set_num_threads(threads)
    params, y = load_weights(weights_path)
    model = make_model(params, "cpu")
    x = params["x"]
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD,
                            betas=(0.9, 0.999), eps=1e-8)
    losses, times, fwt, bwt, optt = [], [], [], [], []
    sampler = PeakRSS(); sampler.start()
    ctx = (torch.autocast("cpu", dtype=torch.bfloat16) if bf16
           else torch.autocast("cpu", enabled=False))
    for step in range(STEPS + WARMUP):
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with ctx:
            logits = model(x)
            loss = F.cross_entropy(logits, y)
        t1 = time.perf_counter()
        loss.backward()
        t2 = time.perf_counter()
        opt.step()
        t3 = time.perf_counter()
        if step >= WARMUP:
            times.append(t3 - t0); fwt.append(t1 - t0); bwt.append(t2 - t1); optt.append(t3 - t2)
            losses.append(float(loss.detach()))
    peak = sampler.finish()
    ob = 0
    for p in model.parameters():
        st = opt.state.get(p, {})
        for k in ("exp_avg", "exp_avg_sq"):
            if k in st:
                ob += st[k].numel() * st[k].element_size()
    pp, gg, aa = state_parts(model, opt)
    return dict(ms=1000 * sum(times) / len(times), first=losses[0], last=losses[-1],
                peak=peak, state=state_bytes(model) + ob, dtype="bf16" if bf16 else "fp32",
                params=pp, grads=gg, adam=aa,
                fw=1000 * sum(fwt) / len(fwt), bw=1000 * sum(bwt) / len(bwt),
                opt=1000 * sum(optt) / len(optt), losses=losses)


def run_cuda(weights_path, bf16):
    params, y = load_weights(weights_path)
    model = make_model(params, "cuda")
    x = params["x"].cuda(); y = y.cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD,
                            betas=(0.9, 0.999), eps=1e-8)
    torch.cuda.reset_peak_memory_stats()
    sampler = PeakRSS(); sampler.start()
    times, losses, fwt, bwt, optt = [], [], [], [], []
    ctx = (torch.autocast("cuda", dtype=torch.bfloat16) if bf16
           else torch.autocast("cuda", enabled=False))
    for step in range(STEPS + WARMUP):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with ctx:
            logits = model(x)
            loss = F.cross_entropy(logits, y)
        t1 = time.perf_counter()
        loss.backward()
        t2 = time.perf_counter()
        opt.step()
        torch.cuda.synchronize(); t3 = time.perf_counter()
        if step >= WARMUP:
            times.append(t3 - t0); fwt.append(t1 - t0); bwt.append(t2 - t1); optt.append(t3 - t2)
            losses.append(float(loss.detach()))
    peak_rss = sampler.finish()
    ob = 0
    for p in model.parameters():
        st = opt.state.get(p, {})
        for k in ("exp_avg", "exp_avg_sq"):
            if k in st:
                ob += st[k].numel() * st[k].element_size()
    pp, gg, aa = state_parts(model, opt)
    return dict(ms=1000 * sum(times) / len(times), first=losses[0], last=losses[-1],
                peak=torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), peak_rss=peak_rss,
                state=state_bytes(model) + ob, dtype="bf16" if bf16 else "fp32",
                params=pp, grads=gg, adam=aa,
                fw=1000 * sum(fwt) / len(fwt), bw=1000 * sum(bwt) / len(bwt),
                opt=1000 * sum(optt) / len(optt), losses=losses)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights.safetensors")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    base_rss = psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    torch.manual_seed(1234)
    if a.save:
        params = {
            "W1": torch.randn(H, D) * (1.0 / D ** 0.5),
            "b1": torch.zeros(H),
            "W2": torch.randn(H, H) * (1.0 / H ** 0.5),
            "b2": torch.zeros(H),
            "W3": torch.randn(V, H) * (1.0 / H ** 0.5),
            "x": torch.randn(B, D),
        }
        y = torch.randint(0, V, (B,), dtype=torch.int64)
        save_weights(a.weights, params, params["x"], y)
        print(f"saved {a.weights}")
    if a.device == "cuda":
        if not torch.cuda.is_available():
            print("cuda unavailable"); return
        r = run_cuda(a.weights, a.dtype == "bf16")
        print(f"torch-cuda {r['dtype']}: {r['ms']:.2f} ms/step  "
              f"loss {r['first']:.4f}->{r['last']:.4f}  "
              f"peak_gpu {r['peak']:.1f} MB  (threads n/a)")
        print(f"  breakdown: fwd {r['fw']:.2f} + bwd {r['bw']:.2f} + opt {r['opt']:.2f} ms")
        if a.json:
            import json
            r2 = dict(impl="torch", device="cuda", dtype=r["dtype"], threads=0,
                      ms=r["ms"], fwd=r["fw"], bwd=r["bw"], opt=r["opt"],
                      peak_rss=r.get("peak_rss", 0.0), base_rss=base_rss, state=r["state"] / 1048576.0,
                      params=r["params"] / 1048576.0, grads=r["grads"] / 1048576.0,
                      adam=r["adam"] / 1048576.0, device_peak=r["peak"],
                      loss_first=r["first"], loss_last=r["last"], losses=r["losses"])
            print("JSON " + json.dumps(r2))
    else:
        r = run_cpu(a.weights, a.dtype == "bf16", a.threads)
        print(f"torch-cpu {r['dtype']}: {r['ms']:.2f} ms/step  "
              f"loss {r['first']:.4f}->{r['last']:.4f}  "
              f"peak_rss {r['peak']:.1f} MB  state {r['state']/(1024*1024):.1f} MB  "
              f"(threads {a.threads})")
        print(f"  breakdown: fwd {r['fw']:.2f} + bwd {r['bw']:.2f} + opt {r['opt']:.2f} ms")
        if a.json:
            import json
            r2 = dict(impl="torch", device="cpu", dtype=r["dtype"], threads=a.threads,
                      ms=r["ms"], fwd=r["fw"], bwd=r["bw"], opt=r["opt"],
                      peak_rss=r["peak"], base_rss=base_rss, state=r["state"] / 1048576.0,
                      params=r["params"] / 1048576.0, grads=r["grads"] / 1048576.0,
                      adam=r["adam"] / 1048576.0, device_peak=0.0,
                      loss_first=r["first"], loss_last=r["last"], losses=r["losses"])
            print("JSON " + json.dumps(r2))


if __name__ == "__main__":
    main()
