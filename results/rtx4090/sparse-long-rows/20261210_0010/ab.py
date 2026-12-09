"""A/B of unchanged entry points on masks without long rows; works on main and on the branch."""
import csv, json, sys, time, random
from statistics import median, quantiles
import numpy as np, torch
from torch_gpu_optimization.sparse.attention.sparse_row_softmax import make_row_buckets, sampled_csr_attention
from torch_gpu_optimization.sparse.attention.sparse_attention_hybrid import make_attention_window_plan, sampled_csr_attention_hybrid
label, out_csv = sys.argv[1], sys.argv[2]
rows = []
with torch.inference_mode():
  for path in sys.argv[3:]:
    d = np.load(path); n = int(d["num_nodes"])
    keys = np.unique(d["src_li"].astype(np.int64) * n + d["dst_li"].astype(np.int64))
    off = np.zeros(n + 1, dtype=np.int64); np.cumsum(np.bincount(keys // n, minlength=n), out=off[1:])
    offsets, cols = torch.from_numpy(off.astype(np.int32)), torch.from_numpy((keys % n).astype(np.int32))
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randint(-64, 65, (n, 64), generator=g).float().div(64).to("cuda", torch.bfloat16) for _ in range(3))
    plan = make_row_buckets(offsets).to("cuda"); o, c = offsets.cuda(), cols.cuda()
    hybrid = make_attention_window_plan(offsets, cols, (n, n)).to("cuda")
    out = torch.empty((n, 64), device="cuda")
    runs = {"default": lambda: sampled_csr_attention(q, k, v, o, c, plan, out=out),
            "online": lambda: sampled_csr_attention(q, k, v, o, c, plan, out=out, rows_per_cta=4, pack_degree=32, online_edges=32, block_qk=16),
            "hybrid": lambda: sampled_csr_attention_hybrid(q, k, v, hybrid, single_launch=True, remainder_schedule="online", out=out)}
    graphs = {}
    for name, run in runs.items():
        for _ in range(3): run()
        graphs[name] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[name]): run()
    wall = {name: [] for name in runs}; rep = {name: [] for name in runs}; order = list(runs)
    for _ in range(15):
        random.shuffle(order)
        for name in order:
            torch.cuda.synchronize(); t = time.perf_counter()
            for _ in range(20): runs[name]()
            torch.cuda.synchronize(); wall[name].append((time.perf_counter() - t) * 1e6 / 20)
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(20): graphs[name].replay()
            b.record(); b.synchronize(); rep[name].append(a.elapsed_time(b) * 1000 / 20)
    for name in runs:
        q1, _, q3 = quantiles(rep[name], n=4); w1, _, w3 = quantiles(wall[name], n=4)
        rows.append(dict(source=label, graph=path.split("/")[-1].split(".")[0], route=name, graph_median_us=round(median(rep[name]), 3), graph_q1_us=round(q1, 3), graph_q3_us=round(q3, 3),
                         wall_median_us=round(median(wall[name]), 3), wall_q1_us=round(w1, 3), wall_q3_us=round(w3, 3)))
        print(rows[-1], flush=True)
with open(out_csv, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); 
    if f.tell() == 0: w.writeheader()
    w.writerows(rows)
