# llama.cpp port

FastLoop for Dory1.0-4B in llama.cpp, running on CPU or CUDA with f16 or quantized GGUF weights.
It is distributed as a patch against upstream llama.cpp commit
[`98a74c97ea09ac72f6ceda1559808fc0a2f447ce`](https://github.com/ggml-org/llama.cpp/commit/98a74c97ea09ac72f6ceda1559808fc0a2f447ce).
The patch adds the Dory model, the FastLoop decoder, converter changes and validation fixtures. The upstream
archive supplies the base code and its licensing files.

## Build

From this directory:

```bash
rev=98a74c97ea09ac72f6ceda1559808fc0a2f447ce
mkdir -p llama.cpp-dory
curl -fsSL "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$rev" |
  tar -xz --strip-components=1 -C llama.cpp-dory
cd llama.cpp-dory
patch -p1 < ../llama.cpp.patch

cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF
cmake --build build-cpu --parallel 8 --target llama-bench llama-quantize llama-dory-validate llama-dory-fast
```

For CUDA, configure a separate `build-cuda` with the same options plus `-DGGML_CUDA=ON`
and build the same targets.

## Convert the checkpoint

```bash
pip install huggingface_hub
checkpoint=$(python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16", revision="f6c832e6963ddb74f62c75813a3e8c74b1af67b1"))')
python convert_hf_to_gguf.py "$checkpoint" --outtype f16 --outfile dory-f16.gguf
build-cpu/bin/llama-quantize dory-f16.gguf dory-Q4_K_M.gguf Q4_K_M 12
sha256sum -c ../models.sha256
python tests/test-dory-conversion.py
```

The checksums in `models.sha256` match the exports used in the paper. The two exports need about 11 GB of disk.

## Validate

```bash
python tests/test-dory-fast.py --model dory-f16.gguf --binary build-cpu/bin/llama-dory-fast
```

This checks greedy and coupled sampled outputs against the short fixture shipped in the patch.

For comparisons with the Python engine, use a one-loop prompt body and a single deep-tail chunk.
With full-depth prefill split across chunks, earlier chunks expose different cache entries in the two engines.
