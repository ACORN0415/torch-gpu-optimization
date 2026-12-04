# RTX 3080 GEMV tile sweep

Two projection sweeps used the Granite gate/up and down dimensions, top-8 assignments, 24 independent packed INT8 weight sets, and nine CUDA Graph timing samples per combination. The synthetic candidate used four output columns, four warps for gate/up and two for down. The existing path uses eight columns and four warps for both projections.

The down projection improved in both sweeps, while gate/up differences changed direction. In a full-model comparison across separate processes, pooled GEMV decode medians for the existing and candidate configurations were 31.70/31.22, 33.08/31.67, and 31.94/31.88 ms/token at 128, 512, and 2,048 prompt tokens, respectively. The grouped W8A16 control also moved between processes. These runs leave the existing tile in place.

[First sweep](tile-sweep.csv) · [Second sweep](tile-sweep-repeat.csv) · [Existing tile](control-latency.csv) · [Candidate tile](candidate-latency.csv)
