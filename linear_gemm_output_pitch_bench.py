"""Compare writing an aligned inter-layer activation with a separate copy."""

import argparse
import csv
import random
import statistics

import torch

from linear_splitk import linear_splitk, pack_linear_rows
from sparse_weight_residual_tune import capture, measure


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out")
    parser.add_argument("--profile", choices=("copy", "direct"))
    parser.add_argument("--profile-splits", type=int, default=1, choices=(1, 4))
    parser.add_argument("--gelu", action="store_true")
    args = parser.parse_args()
    if (args.out is None) == (args.profile is None):
        parser.error("select exactly one of --out and --profile")
    torch.manual_seed(args.seed)
    order = random.Random(args.seed)
    rows = []
    cases = ((65, 257, 1025, 2049),) if args.profile else (
        (65, 257, 1025, 2049), (129, 513, 2049, 4096),
    )
    for m, k, hidden, n in cases:
        x, first, second = [pack_linear_rows(torch.randn(r, c, device="cuda", dtype=torch.float16))
                            for r, c in ((m, k), (hidden, k), (n, hidden))]
        mid = x.new_empty((m, hidden))
        pitch = ((hidden + 127) // 128) * 128
        backing = x.new_full((m, pitch), float("nan"))
        pitched = backing[:, :hidden]
        out = x.new_empty((m, n))
        tile = 32 if m == 65 else 64

        def produce(destination, splits, gelu=None):
            return linear_splitk(x, first, tile_m=tile, group_m=4, full_k=True,
                                 splits=splits, gelu=gelu, out=destination)

        def consume(activation):
            return linear_splitk(activation, second, tile_m=tile, group_m=4, full_k=True, out=out)

        for splits in ((args.profile_splits,) if args.profile else (1, 4)):
            def copied():
                produce(mid, splits)
                if args.gelu:
                    torch.ops.aten.gelu.out(mid, approximate="tanh", out=pitched)
                else:
                    pitched.copy_(mid)
                return consume(pitched)

            def direct():
                return consume(produce(pitched, splits, gelu="tanh" if args.gelu else None))

            methods = {"copy": copied, "direct": direct}
            if not args.gelu:
                methods["contiguous"] = lambda: consume(produce(mid, splits))
            if args.profile:
                fn = methods[args.profile]
                fn()
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
                try:
                    for _ in range(32):
                        fn()
                    torch.cuda.synchronize()
                finally:
                    torch.cuda.cudart().cudaProfilerStop()
                return

            # The producer must round to FP16 before its result is consumed.
            expected = copied().clone()
            before = pitched.clone()
            tol = dict(atol=.5, rtol=.005) if args.gelu else dict(atol=0, rtol=0)
            torch.testing.assert_close(direct(), expected, **tol)
            torch.testing.assert_close(pitched, before, atol=.0625 if args.gelu else 0,
                                       rtol=.002 if args.gelu else 0)
            assert torch.isnan(backing[:, hidden:]).all().item()
            graphs = {}
            for name, fn in methods.items():
                torch.testing.assert_close(fn(), expected, atol=.5, rtol=.005)
                graphs[name], _ = capture(fn)
            x.neg_()
            replay_reference = copied().clone() if args.gelu else -expected
            for name, graph in graphs.items():
                graph.replay()
                if name == "contiguous":
                    torch.testing.assert_close(out, replay_reference, atol=.5, rtol=.005)
                else:
                    torch.testing.assert_close(out, replay_reference, **tol)
                for _ in range(10):
                    graph.replay()
            torch.cuda.synchronize()
            names = list(graphs)
            timings = {name: [] for name in names}
            for _ in range(9):
                order.shuffle(names)
                for name in names:
                    timings[name].append(measure(graphs[name]))
            for name, times in timings.items():
                rows.append(dict(m=m, k=k, hidden=hidden, n=n, seed=args.seed, producer_splits=splits,
                                 method=name, graph_us=statistics.median(times),
                                 intermediate_bytes=(mid.nbytes + backing.nbytes if name == "copy" else
                                                     backing.nbytes if name == "direct" else mid.nbytes),
                                 rounds_us=" ".join(f"{v:.5f}" for v in times)))
            x.neg_()
    with open(args.out, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
