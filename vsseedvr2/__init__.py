"""vsseedvr2: SeedVR2 one-step diffusion video restoration and upscaling for VapourSynth."""

from __future__ import annotations

import os

import vapoursynth as vs

__version__ = "0.1.2"

# as the upstream command line: without it the VAE spills into shared memory far earlier (read when CUDA starts)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "backend:cudaMallocAsync")

DEFAULT_MODEL = "seedvr2_ema_3b_fp8_e4m3fn.safetensors"
COLOR_CORRECTIONS = ("lab", "wavelet", "wavelet_adaptive", "hsv", "adain", "none")
ATTENTION_MODES = ("sdpa", "flash_attn_2", "flash_attn_3", "sageattn_2", "sageattn_3")


def models() -> list[str]:
    """File names of the DiT models the SeedVR2 code knows."""
    from .engine import known_models

    return known_models()


def download(model: str = DEFAULT_MODEL, model_dir: str | None = None) -> None:
    """Download `model` and the VAE from Hugging Face into `model_dir` (default: `vsseedvr2/models`)."""
    from . import engine

    engine.download(model, model_dir)


def output_size(width: int, height: int, resolution: int, max_resolution: int = 0) -> tuple[int, int]:
    """Output (width, height) `seedvr2()` produces for a source of `width` x `height`."""
    from . import engine

    return engine.output_size(width, height, resolution, max_resolution)


def seedvr2(
    clip: vs.VideoNode,
    model: str = DEFAULT_MODEL,
    resolution: int | None = None,
    scale: float = 2.0,
    max_resolution: int = 0,
    batch_size: int = 5,
    temporal_overlap: int = 1,
    block_size: int | None = None,
    uniform_batch_size: bool = True,
    color_correction: str = "lab",
    seed: int = 42,
    input_noise_scale: float = 0.0,
    latent_noise_scale: float = 0.0,
    vae_tiled: bool = True,
    vae_tile_size: int = 1024,
    vae_tile_overlap: int = 128,
    blocks_to_swap: int = 0,
    swap_io_components: bool = False,
    attention_mode: str = "sdpa",
    device_index: int = 0,
    model_dir: str | None = None,
    auto_download: bool = False,
    cache_blocks: int = 2,
    scene_split: bool = True,
    debug: bool = False,
) -> vs.VideoNode:
    """Restore and upscale a progressive RGB clip with SeedVR2.

    The aspect ratio is kept: the short side becomes `resolution`, both sides are rounded down to even numbers.
    Use `output_size()` to learn the size beforehand.

    :param clip:                progressive RGB clip, 8 to 16 bit integer, RGBH or RGBS; the output has the same format.
    :param model:               DiT model file name, see `models()`.
    :param resolution:          short side of the output in pixels; default `scale` times the short side of `clip`.
    :param scale:               used when `resolution` is not given.
    :param max_resolution:      limit for the long side, 0 = none.
    :param batch_size:          frames per network call, 4n+1 (1, 5, 9, 13, ...). Larger batches are steadier in
                                time and need much more video memory, mostly in the VAE.
    :param temporal_overlap:    frames shared by neighbouring batches (blended) and carried over as context from
                                the block before; must be smaller than `batch_size`.
    :param block_size:          frames restored and cached together; default ten batches. A block is the unit of
                                random access: asking for one frame computes its whole block.
    :param uniform_batch_size:  pad the last batch of a block to `batch_size`.
    :param color_correction:    'lab', 'wavelet', 'wavelet_adaptive', 'hsv', 'adain' or 'none'.
    :param seed:                seed of the diffusion noise; the same seed gives the same output.
    :param input_noise_scale:   0..1, noise added to the input (can help on heavily compressed sources).
    :param latent_noise_scale:  0..1, noise added in latent space (softens over-sharp output).
    :param vae_tiled:           encode and decode in tiles; needed to fit larger outputs into video memory.
    :param vae_tile_size:       tile size in pixels.
    :param vae_tile_overlap:    tile overlap in pixels.
    :param blocks_to_swap:      transformer blocks kept in system memory (0..32 for 3B, 0..36 for 7B models);
                                lowers video memory use, costs speed.
    :param swap_io_components:  also swap the input/output layers.
    :param attention_mode:      'sdpa' (always available), 'flash_attn_2', 'flash_attn_3', 'sageattn_2', 'sageattn_3'.
                                The others need their packages (and SageAttention a C compiler with the Python
                                headers for triton); a mode that is not installed falls back with a warning.
    :param device_index:        CUDA device.
    :param model_dir:           folder with the model files; default `vsseedvr2/models` inside the package.
    :param auto_download:       download missing model files from Hugging Face on first use.
    :param cache_blocks:        finished blocks kept in system memory.
    :param scene_split:         restore each scene on its own: frames with `_SceneChangePrev` = 1 (or after a frame
                                with `_SceneChangeNext` = 1) start a new run, so no batch mixes two scenes. Set the
                                properties beforehand, e.g. with misc.SCDetect; without them nothing is split.
    :param debug:               print the upstream progress and memory log to stderr; without it the upstream
                                output is discarded.
    """
    import torch

    from .engine import MODEL_DIR, VAE_MODEL, Engine, Params, model_url
    from .engine import output_size as engine_output_size
    from .vsutil import frame_to_rgb, is_supported, rgb_to_frame

    name = "seedvr2"
    if not isinstance(clip, vs.VideoNode):
        raise vs.Error(f"{name}: clip is not a clip")
    if not is_supported(clip.format) or clip.width == 0 or clip.height == 0:
        raise vs.Error(f"{name}: only constant-format RGB clips (8 to 16 bit integer, RGBH, RGBS) are supported")
    if batch_size < 1 or batch_size % 4 != 1:
        raise vs.Error(f"{name}: batch_size must be 4n+1 (1, 5, 9, 13, ...)")
    if not 0 <= temporal_overlap < batch_size:
        raise vs.Error(f"{name}: temporal_overlap must be between 0 and batch_size - 1")
    if block_size is None:
        block_size = 10 * (batch_size - temporal_overlap)
    if block_size < batch_size:
        raise vs.Error(f"{name}: block_size must be at least batch_size")
    if resolution is None:
        if scale <= 0:
            raise vs.Error(f"{name}: scale must be greater than 0")
        resolution = round(min(clip.width, clip.height) * scale)
    if resolution < 16:
        raise vs.Error(f"{name}: resolution must be at least 16")
    if max_resolution < 0:
        raise vs.Error(f"{name}: max_resolution must be 0 or more")
    if color_correction not in COLOR_CORRECTIONS:
        raise vs.Error(f"{name}: color_correction must be one of {COLOR_CORRECTIONS}")
    if attention_mode not in ATTENTION_MODES:
        raise vs.Error(f"{name}: attention_mode must be one of {ATTENTION_MODES}")
    if not 0.0 <= input_noise_scale <= 1.0 or not 0.0 <= latent_noise_scale <= 1.0:
        raise vs.Error(f"{name}: input_noise_scale and latent_noise_scale must be between 0.0 and 1.0")
    if blocks_to_swap < 0:
        raise vs.Error(f"{name}: blocks_to_swap must be 0 or more")
    if vae_tile_size < 64 or not 0 <= vae_tile_overlap < vae_tile_size:
        raise vs.Error(f"{name}: vae_tile_size must be at least 64 and vae_tile_overlap smaller than it")
    if cache_blocks < 1:
        raise vs.Error(f"{name}: cache_blocks must be at least 1")
    if not torch.cuda.is_available():
        raise vs.Error(f"{name}: CUDA is not available")
    if not 0 <= device_index < torch.cuda.device_count():
        raise vs.Error(f"{name}: device_index {device_index} does not exist")

    model_dir = os.path.abspath(model_dir or MODEL_DIR)
    missing = [f for f in (model, VAE_MODEL) if not os.path.isfile(os.path.join(model_dir, f))]
    if missing and auto_download:
        download(model, model_dir)
    elif missing:
        hints = "; ".join(f"{f} ({model_url(f) or 'unknown model'})" for f in missing)
        raise vs.Error(f"{name}: model file not found in {model_dir!r}: {hints}. Use auto_download=True or vsseedvr2.download().")

    width, height = engine_output_size(clip.width, clip.height, resolution, max_resolution)
    params = Params(
        model=model,
        resolution=resolution,
        max_resolution=max_resolution,
        batch_size=batch_size,
        uniform_batch_size=uniform_batch_size,
        temporal_overlap=temporal_overlap,
        block_size=block_size,
        seed=seed,
        color_correction=color_correction,
        input_noise_scale=input_noise_scale,
        latent_noise_scale=latent_noise_scale,
        blocks_to_swap=blocks_to_swap,
        swap_io_components=swap_io_components,
        vae_tiled=vae_tiled,
        vae_tile_size=vae_tile_size,
        vae_tile_overlap=vae_tile_overlap,
        attention_mode=attention_mode,
        device_index=device_index,
        model_dir=model_dir,
        debug=debug,
        scene_split=scene_split,
    )
    engine = Engine(params, clip.num_frames, cache_blocks)

    out = clip.std.BlankClip(width=width, height=height, keep=True).std.CopyFrameProps(clip)

    def inference(n: int, f: vs.VideoFrame) -> vs.VideoFrame:
        def fetch(i: int):
            frame = clip.get_frame(i)
            props = frame.props
            return frame_to_rgb(frame), props.get("_SceneChangePrev", 0) == 1, props.get("_SceneChangeNext", 0) == 1

        try:
            result = engine.frame(n, fetch)
        except RuntimeError as error:
            raise vs.Error(f"{name}: {error}") from error
        if result.shape[0] != height or result.shape[1] != width:
            raise vs.Error(f"{name}: SeedVR2 returned {result.shape[1]}x{result.shape[0]}, expected {width}x{height}")
        return rgb_to_frame(result, f.copy())

    return out.std.ModifyFrame(out, inference)
