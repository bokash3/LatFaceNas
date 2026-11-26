# Stage 13 — competitors under the unified protocol

## Phone-GPU

quality: noise_limited | rounds: 15 | anchor CV: 1.9400606903446778

| Model | Role | Median (ms) | CV (%) | Competitor ÷ fastest control | GPU delegation |
|---|---|---|---|---|---|
| control_fastest_newconv_534deaf9a404 | control_newconv_fastest | 0.919 | 5.60 | 1.00× | full |
| control_fastest_534deaf9a404 | control_fastest | 0.919 | 6.50 | 1.00× | full |
| MobileFaceNet | competitor | 1.744 | 0.69 | 1.90× | full |
| control_most_accurate_newconv_d9f3b2c7ec8d | control_newconv_most_accurate | 2.809 | 1.74 | 3.06× | full |
| control_most_accurate_d9f3b2c7ec8d | control_most_accurate | 2.810 | 2.31 | 3.06× | full |
| EdgeFace-XXS | competitor | 2.939 | 0.37 | 3.20× | partial 156/511 nodes, 3 partitions |
| PocketNetM-128 | competitor | 4.157 | 0.56 | 4.52× | full |
| PocketNetM-256 | competitor | 4.165 | 4.54 | 4.53× | full |
| PocketNetS-128 | competitor | 5.067 | 0.94 | 5.51× | full |
| PocketNetS-256 | competitor | 5.075 | 0.61 | 5.52× | full |

Session check — control_fastest_534deaf9a404: in-run 0.919 ms vs Stage-11 0.914 ms (ratio 1.006)

Session check — control_most_accurate_d9f3b2c7ec8d: in-run 2.810 ms vs Stage-11 2.786 ms (ratio 1.008)
Converter check — control_fastest_newconv_534deaf9a404: 0.919 ms vs original export 0.919 ms (ratio 1.000)
Converter check — control_most_accurate_newconv_d9f3b2c7ec8d: 2.809 ms vs original export 2.810 ms (ratio 1.000)

**EdgeFace-XS did not run on the GPU delegate:** benchmark failed for competitor_EdgeFace_XS.tflite (exit=1) INFO: Initialized TensorFlow Lite runtime. INFO: STARTING! INFO: Log parameter values verbosely: [0] INFO: Min num runs: [200] INFO: Min runs duration (seconds): [5] INFO: Min warmup runs: [20] INFO: Min warmup runs duration (seconds): [0.5] INFO: Graph: [/data/local/tmp/latfacenas_final_validation_competitors/competitor_EdgeFace_XS.tflite] INFO: Signature to run: [] INFO: Use gpu: [1] INFO: Loaded model /data/local/tmp/latfacenas_final_validation_competitors/competitor_EdgeFace_XS.tflite INFO: GPU delegate created. INFO: Loaded OpenCL library with dlopen. INFO: Created TensorFlow Lite delegate for GPU. ERROR: Following operations are not supported by GPU delegate: CONCATENATION: OP is supported, but tensor type/shape isn't compatible. FLOOR_DIV: Op can only handle 1 or 2 operand(s). GATHER_ND: Operation is not supported. MUL: Doesn't support broadcasting - input0: [196,64], input1: [1,1,64] MUL: Doesn't support broadcasting - input0: [49,100], input1: [1,1,100] MUL: Doesn't support broadcasting - input0: [9,192], input1: [1,1,192] RESHAPE: OP is supported, but tensor type/shape isn't compatible. SLICE: Max version supported: 2. Requested version 5. TRANSPOSE: OP is supported, but tensor type/shape isn't compatible. 241 operations will run on the GPU, and the remaining 508 operations will run on the CPU. VERBOSE: Replacing 241 out of 749 node(s) with delegate (TfLiteGpuDelegateV2) node, yielding 3 partitions for subgraph 0. ERROR: Unrecognized Write selector ERROR: Falling back to OpenGL ERROR: TfLiteGpuDelegate Init: Batch size mismatch, expected 1 but got 196 INFO: Created 0 GPU delegate kernels. ERROR: TfLiteGpuDelegate Prepare: delegate is not initialized ERROR: Node number 749 (TfLiteGpuDelegateV2) failed to prepare. ERROR: Restored original execution plan after delegate application failure. ERROR: Failed to apply GPU delegate. ERROR: Benchmarking failed.

**EdgeFace-S did not run on the GPU delegate:** benchmark failed for competitor_EdgeFace_S.tflite (exit=1) INFO: STARTING! INFO: Log parameter values verbosely: [0] INFO: Min num runs: [200] INFO: Min runs duration (seconds): [5] INFO: Min warmup runs: [20] INFO: Min warmup runs duration (seconds): [0.5] INFO: Graph: [/data/local/tmp/latfacenas_final_validation_competitors/competitor_EdgeFace_S.tflite] INFO: Signature to run: [] INFO: Use gpu: [1] INFO: Loaded model /data/local/tmp/latfacenas_final_validation_competitors/competitor_EdgeFace_S.tflite INFO: Initialized TensorFlow Lite runtime. INFO: Created TensorFlow Lite delegate for GPU. INFO: GPU delegate created. INFO: Loaded OpenCL library with dlopen. ERROR: Following operations are not supported by GPU delegate: CONCATENATION: OP is supported, but tensor type/shape isn't compatible. FLOOR_DIV: Op can only handle 1 or 2 operand(s). GATHER_ND: Operation is not supported. MUL: Doesn't support broadcasting - input0: [196,96], input1: [1,1,96] MUL: Doesn't support broadcasting - input0: [49,160], input1: [1,1,160] MUL: Doesn't support broadcasting - input0: [9,304], input1: [1,1,304] RESHAPE: OP is supported, but tensor type/shape isn't compatible. SLICE: Max version supported: 2. Requested version 5. TRANSPOSE: OP is supported, but tensor type/shape isn't compatible. 241 operations will run on the GPU, and the remaining 508 operations will run on the CPU. VERBOSE: Replacing 241 out of 749 node(s) with delegate (TfLiteGpuDelegateV2) node, yielding 3 partitions for subgraph 0. ERROR: Unrecognized Write selector ERROR: Falling back to OpenGL ERROR: TfLiteGpuDelegate Init: Batch size mismatch, expected 1 but got 196 INFO: Created 0 GPU delegate kernels. ERROR: TfLiteGpuDelegate Prepare: delegate is not initialized ERROR: Node number 749 (TfLiteGpuDelegateV2) failed to prepare. ERROR: Restored original execution plan after delegate application failure. ERROR: Failed to apply GPU delegate. ERROR: Benchmarking failed.

## Phone-CPU

quality: stable | rounds: 15 | anchor CV: 0.6398468313545775

| Model | Role | Median (ms) | CV (%) | Competitor ÷ fastest control | GPU delegation |
|---|---|---|---|---|---|
| EdgeFace-XXS | competitor | 1.244 | 0.39 | 0.32× |  |
| EdgeFace-XS | competitor | 1.933 | 0.50 | 0.49× |  |
| EdgeFace-S | competitor | 3.142 | 0.86 | 0.80× |  |
| control_fastest_newconv_72760796837e | control_newconv_fastest | 3.939 | 0.46 | 1.00× |  |
| control_fastest_72760796837e | control_fastest | 3.946 | 0.42 | 1.00× |  |
| MobileFaceNet | competitor | 9.218 | 1.34 | 2.34× |  |
| control_most_accurate_newconv_0607dd9aa4c3 | control_newconv_most_accurate | 13.263 | 0.40 | 3.36× |  |
| control_most_accurate_0607dd9aa4c3 | control_most_accurate | 13.268 | 0.42 | 3.36× |  |
| PocketNetS-128 | competitor | 17.562 | 1.52 | 4.45× |  |
| PocketNetS-256 | competitor | 17.566 | 0.45 | 4.45× |  |
| PocketNetM-128 | competitor | 20.667 | 0.53 | 5.24× |  |
| PocketNetM-256 | competitor | 20.730 | 0.59 | 5.25× |  |

Session check — control_fastest_72760796837e: in-run 3.946 ms vs Stage-11 3.944 ms (ratio 1.000)

Session check — control_most_accurate_0607dd9aa4c3: in-run 13.268 ms vs Stage-11 13.260 ms (ratio 1.001)
Converter check — control_fastest_newconv_72760796837e: 3.939 ms vs original export 3.946 ms (ratio 0.998)
Converter check — control_most_accurate_newconv_0607dd9aa4c3: 13.263 ms vs original export 13.268 ms (ratio 1.000)

## PC-CPU

quality: noise_limited | rounds: 15 | anchor CV: see anchor.csv

| Model | Role | Median (ms) | CV (%) | Competitor ÷ fastest control | GPU delegation |
|---|---|---|---|---|---|
| control_fastest_b4d202d3f9d1 | control_fastest | 8.571 | 4.68 | 1.00× |  |
| EdgeFace-XXS | competitor | 9.551 | 4.74 | 1.11× |  |
| EdgeFace-XS | competitor | 15.534 | 6.63 | 1.81× |  |
| EdgeFace-S | competitor | 17.656 | 3.91 | 2.06× |  |
| MobileFaceNet | competitor | 18.694 | 3.94 | 2.18× |  |
| control_most_accurate_843df9c2f2e2 | control_most_accurate | 31.109 | 1.95 | 3.63× |  |
| PocketNetM-128 | competitor | 58.707 | 7.88 | 6.85× |  |
| PocketNetM-256 | competitor | 59.673 | 4.30 | 6.96× |  |
| PocketNetS-128 | competitor | 92.499 | 2.54 | 10.79× |  |
| PocketNetS-256 | competitor | 92.872 | 2.75 | 10.84× |  |

Session check — control_fastest_b4d202d3f9d1: in-run 8.571 ms vs Stage-11 9.034 ms (ratio 0.949)

Session check — control_most_accurate_843df9c2f2e2: in-run 31.109 ms vs Stage-11 31.833 ms (ratio 0.977)

## PC-CUDA

quality: noise_limited | rounds: 15 | anchor CV: see anchor.csv

| Model | Role | Median (ms) | CV (%) | Competitor ÷ fastest control | GPU delegation |
|---|---|---|---|---|---|
| control_fastest_a595ef75f5dd | control_fastest | 2.346 | 11.18 | 1.00× |  |
| control_most_accurate_2dd8d4f4a216 | control_most_accurate | 3.893 | 9.07 | 1.66× |  |
| MobileFaceNet | competitor | 4.708 | 13.85 | 2.01× |  |
| EdgeFace-XXS | competitor | 6.359 | 6.94 | 2.71× |  |
| EdgeFace-XS | competitor | 9.258 | 11.12 | 3.95× |  |
| EdgeFace-S | competitor | 9.325 | 8.83 | 3.98× |  |
| PocketNetM-128 | competitor | 11.913 | 5.68 | 5.08× |  |
| PocketNetM-256 | competitor | 12.520 | 8.07 | 5.34× |  |
| PocketNetS-128 | competitor | 22.961 | 4.77 | 9.79× |  |
| PocketNetS-256 | competitor | 23.567 | 9.57 | 10.05× |  |

Session check — control_fastest_a595ef75f5dd: in-run 2.346 ms vs Stage-11 2.298 ms (ratio 1.021)

Session check — control_most_accurate_2dd8d4f4a216: in-run 3.893 ms vs Stage-11 3.995 ms (ratio 0.974)
