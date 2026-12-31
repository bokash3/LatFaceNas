# LAT-FaceNAS: latency session on the second GPU (RTX 4060)

This package times 99 architectures on the second GPU under five execution paths, with the protocol of the full session on the RTX 3080 Ti.
It needs no face data and no trained weights: the weights are random, and latency does not depend on them.

## 1. Requirements

- Windows with a recent NVIDIA driver. The following command must report CUDA 12.4 or later:

```
nvidia-smi
```

- Anaconda or Miniconda.
- About 15 GB of free disk space (torch, TensorRT, ONNX files and engines).
- Copy the folder to a short path without spaces or non-Latin characters, for example:

```
D:\LATFaceNAS_portable_rtx4060
```

## 2. Create the environment (once, from Anaconda Prompt)

The same environment as on the first laptop:

```
conda create -n latort python=3.11 -y
conda activate latort
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
pip install onnxruntime-gpu==1.20.2 numpy onnx
pip install tensorrt-cu12==10.4.0
```

Notes from the first installation:

- onnxruntime-gpu 1.20.1 is not on PyPI; the right version is 1.20.2.
- The torch download is large (about 2.5 GB); pip resumes it if it is interrupted.
- Building tensorrt-cu12 takes several minutes because it downloads NVIDIA libraries; do not stop it.
- If TensorRT cannot be installed, continue without it and add this option to every command of step 4:

```
-NoTrt
```

The Python path of this environment is usually:

```
C:\Users\<user>\anaconda3\envs\latort\python.exe
```

## 3. Prepare the laptop

- Keep it on mains power for the whole session.
- Power mode: best performance.
- Turn off sleep, hibernation and the screen saver during the session.
- Close the browser and any program that uses the GPU.
- Do not use the laptop while it is measuring.

## 4. Run (from PowerShell or Anaconda Prompt)

Replace the path with the Python path of your environment.

```
powershell -ExecutionPolicy Bypass -File D:\LATFaceNAS_portable_rtx4060\run_rtx4060.ps1 -Check -Python C:\Users\<user>\anaconda3\envs\latort\python.exe
```

Expected output:

```
torch 2.5.1+cu124 CUDA 12.4 available True
GPU NVIDIA GeForce RTX 4060 Laptop GPU
onnxruntime 1.20.2 [... 'TensorrtExecutionProvider', 'CUDAExecutionProvider' ...]
```

Then the smoke test (3 to 5 minutes). Check its output before the full session:

```
powershell -ExecutionPolicy Bypass -File D:\LATFaceNAS_portable_rtx4060\run_rtx4060.ps1 -Smoke -Python C:\Users\<user>\anaconda3\envs\latort\python.exe
```

Then the full session (about 10 to 12 hours, best run overnight):

```
powershell -ExecutionPolicy Bypass -File D:\LATFaceNAS_portable_rtx4060\run_rtx4060.ps1 -Full -Python C:\Users\<user>\anaconda3\envs\latort\python.exe
```

If the session is interrupted, run the same command again; it continues from where it stopped.

Then the analysis:

```
powershell -ExecutionPolicy Bypass -File D:\LATFaceNAS_portable_rtx4060\run_rtx4060.ps1 -Analyze -Python C:\Users\<user>\anaconda3\envs\latort\python.exe
```

## 5. Results

The results are written to this folder; its subfolders onnx and trt_cache are large and not needed afterwards:

```
D:\LATFaceNAS_portable_rtx4060\results\stage2\compiled_pc_cuda_rtx4060
```

Copy it to `results\stage2\` of the main project.

## Notes

- Do not change any file of the package: how the result is read was fixed beforehand in stage2\PROTOCOL.md (section 12).
- The first (burn-in) round is slower because TensorRT builds one engine per architecture; it is excluded from the analysis.
- Check messages that start with the following mark at once, without waiting for the end of the session:

```
[!]
```
