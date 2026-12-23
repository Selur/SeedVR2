# vsseedvr2

[SeedVR2](https://github.com/ByteDance-Seed/SeedVR) one-step diffusion video restoration and upscaling as a
VapourSynth filter. NVIDIA CUDA only.

The package wraps the inference code of
[ComfyUI-SeedVR2_VideoUpscaler](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler) (Apache-2.0), which is
included unmodified in `vsseedvr2/upstream` (commit `f7362118d67db1045f4374428a0f5c814c7d0b7a`, see
`vsseedvr2/upstream/LICENSE`).

## Usage

```python
import vapoursynth as vs
import vsseedvr2

core = vs.core
clip = core.bs.VideoSource("input.mkv")
clip = clip.resize.Bicubic(format=vs.RGBS, matrix_in_s="470bg")
clip = vsseedvr2.seedvr2(clip, model="seedvr2_ema_3b-Q4_K_M.gguf", scale=2)
clip = clip.resize.Bicubic(format=vs.YUV420P10, matrix_s="709")
clip.set_output()
```

- Input: progressive RGB, 8 to 16 bit integer, RGBH or RGBS. The output has the same format. Deinterlace first.
- Size: the aspect ratio is kept. `resolution` is the short side of the output (default: `scale` times the short
  side of the input); both sides are rounded down to even numbers. `vsseedvr2.output_size(width, height, resolution)`
  returns the result without loading a model.
- The same parameters and `seed` give the same output, for linear reading and for random access.

All parameters are described in the docstring of `seedvr2()`.

## Models

Model files are looked up in `model_dir` (default `vsseedvr2/models`). Nothing is downloaded unless asked for:

```
python -m vsseedvr2 models
python -m vsseedvr2 download seedvr2_ema_3b-Q4_K_M.gguf --model-dir D:\models
```

or `seedvr2(..., auto_download=True)`. Every DiT model needs the VAE `ema_vae_fp16.safetensors` (0.5 GB), which
is downloaded with it. The DiT models are between 2 GB (3B GGUF Q4) and 16 GB (7B FP16).

## How frames are processed

SeedVR2 works on batches of `batch_size` frames (4n+1) and blends `temporal_overlap` frames between neighbouring
batches, so a frame cannot be computed alone. The filter cuts the clip into fixed blocks of `block_size` frames
(default: ten batches). A block is restored in one go, together with the last `temporal_overlap` source frames of
the block before it as context, and kept in memory (`cache_blocks`). Asking for any frame computes its whole block.

With `scene_split=True` (the default) a frame with `_SceneChangePrev` = 1, or one after a frame with
`_SceneChangeNext` = 1, starts a new run inside its block: no batch and no overlap blend spans a cut, and the context
from the block before is only used when no cut lies between. Set the properties beforehand, for example:

```python
clip = core.misc.SCDetect(clip, threshold=0.1)  # or any other detector that sets the two properties
clip = vsseedvr2.seedvr2(clip, resolution=704)
```

Consequences:

- Seeking is slow: the first frame of a block takes as long as the whole block.
- Cutting the clip into separately processed parts changes the block grid and therefore the output at the cuts.
- A block of float32 frames at the output size stays in system memory (40 frames of 1440x960 are about 0.7 GB).

Dotted lines show which parameter controls which step:

```mermaid
flowchart TD
    IN["Clip"] --> BLOCK["Cut into blocks<br/>and scenes"]
    BLOCK --> BATCH["Split into overlapping<br/>batches"]
    BATCH --> SIZE["Resize to the output size,<br/>add input noise"]
    SIZE --> ENC["VAE: encode"]
    ENC --> DIT["Diffusion model"]
    DIT --> DEC["VAE: decode"]
    DEC --> BLEND["Blend the overlaps"]
    BLEND --> COL["Match the colours<br/>to the input"]

    P1(["block_size, scene_split"]) -.-> BLOCK
    P2(["batch_size,<br/>uniform_batch_size"]) -.-> BATCH
    P3(["temporal_overlap"]) -.-> BATCH
    P3 -.-> BLEND
    P4(["resolution, scale,<br/>max_resolution,<br/>input_noise_scale"]) -.-> SIZE
    P5(["vae_tiled, vae_tile_size,<br/>vae_tile_overlap"]) -.-> ENC
    P5 -.-> DEC
    P6(["model, latent_noise_scale,<br/>blocks_to_swap, attention_mode"]) -.-> DIT
    P7(["color_correction"]) -.-> COL
```

## Speed and memory

Measured on an RTX 4080 (16 GB), 720x480 to 1440x960, model `seedvr2_ema_3b-Q4_K_M.gguf`, `batch_size=5`,
tiled VAE: about 0.4 fps, peak video memory about 10.7 GB. Most of the time and memory goes into the VAE, not into
the diffusion model. `batch_size=13` does not fit into 16 GB at this size.

If the output does not fit: lower `batch_size`, keep `vae_tiled=True`, lower `vae_tile_size`, use a GGUF model, or
set `blocks_to_swap`.

On import the package sets `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync` unless the variable is already set,
as the upstream command line does. Without it the VAE spills into shared memory much earlier (three times slower in
the test above). The setting applies to the whole process and only if CUDA has not been started yet.

## Attention modes and torch.compile

`attention_mode='sdpa'` needs nothing extra. A mode whose package is missing falls back with a warning
(`flash_attn_*` to SDPA, `sageattn_3` to `sageattn_2`). `sageattn_2` needs the packages `sageattention` and
`triton` (`triton-windows` on Windows); triton compiles at run time and needs a C compiler (its bundled TinyCC is
enough) and the Python headers and import libraries, which an embedded Python does not have. In the test above it
was not faster than SDPA and its output differs slightly (44 dB PSNR).

The upstream `torch.compile` options are not offered: with torch 2.14 the compiled model fails when it is reused
for the next block.

## Requirements

Python 3.12+, VapourSynth R66+, PyTorch with CUDA, torchvision, diffusers, peft, rotary_embedding_torch, gguf,
omegaconf, einops, safetensors, opencv-python, psutil, tqdm. Tested with Python 3.14, torch 2.14.1+cu130.

## License

Apache-2.0, see `LICENSE`. The included upstream code is Apache-2.0 as well (`vsseedvr2/upstream/LICENSE`). The
model files have their own licences, see their Hugging Face pages.

## Test

```
vspipe -c y4m -a "src=clip.mp4" -a "models=D:\models" test/smoke.vpy - | ffmpeg -i - out.mkv
```
