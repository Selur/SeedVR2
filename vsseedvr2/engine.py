"""The block engine: the clip is cut into fixed blocks of frames, each block is restored once and cached.

SeedVR2 works on batches of frames and blends neighbouring batches, so a single frame cannot be computed alone.
A block is a run of `block_size` frames at a fixed position of the clip. It is processed together with the last
`temporal_overlap` source frames of the block before it as temporal context; the context frames are dropped from
the result. A block therefore depends only on source frames, and the output does not depend on the order in which
frames are requested.

Scene changes split a block into segments that are restored as separate runs, so no batch and no overlap blend
spans a cut; context from the block before is only used when no cut lies between it and the block.
"""

from __future__ import annotations

import contextlib
import os
import sys
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock

import numpy as np
import torch

# frame number -> ((h, w, 3) float32 RGB frame in 0..1, cut before the frame, cut after the frame)
Fetch = Callable[[int], tuple[np.ndarray, bool, bool]]

UPSTREAM_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "upstream")
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
VAE_MODEL = "ema_vae_fp16.safetensors"


@dataclass(frozen=True)
class Params:
    model: str
    resolution: int
    max_resolution: int
    batch_size: int
    uniform_batch_size: bool
    temporal_overlap: int
    block_size: int
    seed: int
    color_correction: str
    input_noise_scale: float
    latent_noise_scale: float
    blocks_to_swap: int
    swap_io_components: bool
    vae_tiled: bool
    vae_tile_size: int
    vae_tile_overlap: int
    attention_mode: str
    device_index: int
    model_dir: str
    debug: bool
    scene_split: bool = True


@contextlib.contextmanager
def quiet_stdout(show: bool = False):
    """The upstream code prints to stdout, which belongs to the video when vspipe writes to a pipe.

    With show the output goes to stderr; otherwise stdout and stderr are discarded while the upstream code runs:
    a viewer that hands its output to a hidden console can block on these writes from a frame thread.
    """
    if show:
        with contextlib.redirect_stdout(sys.stderr):
            yield
        return
    with open(os.devnull, "w", encoding="utf-8") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        yield


def output_size(width: int, height: int, resolution: int, max_resolution: int) -> tuple[int, int]:
    """Output (width, height) for a source size, exactly as the upstream pipeline computes it."""
    with quiet_stdout():
        from torchvision.transforms import Compose, Lambda

        from .upstream.src.data.image.transforms.na_resize import NaResize

    transform = Compose(
        [
            NaResize(resolution=resolution, mode="side", downsample_only=False, max_resolution=max_resolution),
            Lambda(lambda x: torch.clamp(x, 0.0, 1.0)),
        ]
    )
    out_h, out_w = transform(torch.zeros(1, 3, height, width)).shape[-2:]
    return (out_w // 2) * 2, (out_h // 2) * 2


def model_url(name: str) -> str | None:
    with quiet_stdout():
        from .upstream.src.utils.constants import HUGGINGFACE_BASE_URL
        from .upstream.src.utils.model_registry import MODEL_REGISTRY

    info = MODEL_REGISTRY.get(name)
    return HUGGINGFACE_BASE_URL.format(repo=info.repo, filename=name) if info else None


def known_models() -> list[str]:
    with quiet_stdout():
        from .upstream.src.utils.model_registry import get_available_dit_models

        return list(get_available_dit_models())


def download(model: str, model_dir: str | None = None) -> None:
    """Download `model` and the VAE into `model_dir` and check their SHA-256."""
    with quiet_stdout(show=True):
        from .upstream.src.utils.debug import Debug
        from .upstream.src.utils.downloads import download_weight

        if not download_weight(dit_model=model, vae_model=VAE_MODEL, model_dir=model_dir or MODEL_DIR, debug=Debug(enabled=True)):
            raise RuntimeError(f"download of {model!r} failed")


class Engine:
    def __init__(self, params: Params, num_frames: int, cache_blocks: int = 2) -> None:
        self.params = params
        self.num_frames = num_frames
        self.cache_blocks = cache_blocks
        self._lock = Lock()  # one block at a time: the GPU is the bottleneck and the models are shared
        self._blocks: OrderedDict[int, torch.Tensor] = OrderedDict()
        # torch keeps a CPU heap per thread and never returns it: on the changing frame threads every new one adds gigabytes
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vsseedvr2")
        self._runner_cache: dict = {}
        self._debug = None
        self._error: RuntimeError | None = None  # the first failure; the engine is unusable after it
        self.computed = 0  # blocks computed so far (statistics)

    # ---------------------------------------------------------------- blocks

    def block_range(self, block: int) -> tuple[int, int]:
        first = block * self.params.block_size
        return first, min(self.num_frames, first + self.params.block_size)

    def frame(self, n: int, fetch: Fetch) -> np.ndarray:
        """Output frame `n` as a (h, w, 3) float32 RGB array in 0..1."""
        block = n // self.params.block_size
        with self._lock:
            if self._error is not None:
                raise self._error
            result = self._blocks.get(block)
            if result is None:
                try:
                    result = self._compute(block, fetch)
                except Exception as error:
                    # every frame of the block would repeat the failing run
                    self._error = RuntimeError(f"{type(error).__name__}: {error}")
                    raise self._error from error
                self._blocks[block] = result
                self.computed += 1
                while len(self._blocks) > self.cache_blocks:
                    self._blocks.popitem(last=False)
            else:
                self._blocks.move_to_end(block)
        return result[n - block * self.params.block_size].numpy()

    def _compute(self, block: int, fetch: Fetch) -> torch.Tensor:
        first, end = self.block_range(block)
        start = first - min(self.params.temporal_overlap, first)
        fetched = [fetch(i) for i in range(start, end)]  # on the frame thread, which knows the VapourSynth environment
        return self._worker.submit(self._restore, first, end, start, fetched).result()

    def _restore(self, first: int, end: int, start: int, fetched: list[tuple[np.ndarray, bool, bool]]) -> torch.Tensor:
        """Restore the frames `first` to `end` - 1 from `fetched`, the source frames from `start` on."""
        frames = torch.from_numpy(np.stack([f[0] for f in fetched]))
        cuts = self.cuts(fetched) if self.params.scene_split else []
        parts = []
        for s, e in zip([0, *cuts], [*cuts, len(fetched)]):
            if start + e <= first:
                continue  # context of a scene that ends before the block
            with quiet_stdout(show=self.params.debug):
                result = self._process(frames[s:e].to(torch.float16))
            if result.shape[0] != e - s:
                raise RuntimeError(f"SeedVR2 returned {result.shape[0]} frames for a run of {e - s}")
            parts.append(result[max(0, first - start - s):])
        result = torch.cat(parts) if len(parts) > 1 else parts[0]
        if result.shape[0] != end - first:
            raise RuntimeError(f"SeedVR2 returned {result.shape[0]} frames for a block of {end - first}")
        return result.to(torch.float32).clamp_(0.0, 1.0).contiguous()

    @staticmethod
    def cuts(fetched: list[tuple[np.ndarray, bool, bool]]) -> list[int]:
        """Indices i of `fetched` where a new scene starts (between i - 1 and i)."""
        return [i for i in range(1, len(fetched)) if fetched[i][1] or fetched[i - 1][2]]

    # ---------------------------------------------------------------- the upstream pipeline

    def _process(self, frames: torch.Tensor) -> torch.Tensor:
        """Encode, upscale, decode and post-process one run of frames [T, H, W, C]; returns [T, H', W', C] on the CPU."""
        from .upstream.src.core.generation_phases import (
            decode_all_batches,
            encode_all_batches,
            postprocess_all_batches,
            upscale_all_batches,
        )
        from .upstream.src.core.generation_utils import (
            compute_generation_info,
            load_text_embeddings,
            prepare_runner,
            script_directory,
            setup_generation_context,
        )
        from .upstream.src.optimization.memory_manager import clear_memory
        from .upstream.src.utils.debug import Debug

        p = self.params
        if self._debug is None:
            self._debug = Debug(enabled=p.debug)
        debug = self._debug
        cache = self._runner_cache

        if "ctx" in cache:
            ctx = cache["ctx"]
            keep = {"dit_device", "vae_device", "dit_offload_device", "vae_offload_device", "tensor_offload_device", "compute_dtype"}
            for key in list(ctx.keys()):
                if key not in keep:
                    del ctx[key]
        else:
            device = f"cuda:{p.device_index}"
            # the models stay loaded between blocks, which upstream only supports with an offload device
            ctx = cache["ctx"] = setup_generation_context(
                dit_device=device,
                vae_device=device,
                dit_offload_device="cpu",
                vae_offload_device="cpu",
                tensor_offload_device="cpu",
                debug=debug,
            )

        tile = (p.vae_tile_size, p.vae_tile_size)
        tile_overlap = (p.vae_tile_overlap, p.vae_tile_overlap)
        runner, cache_context = prepare_runner(
            dit_model=p.model,
            vae_model=VAE_MODEL,
            model_dir=p.model_dir,
            debug=debug,
            ctx=ctx,
            dit_cache=True,
            vae_cache=True,
            dit_id=f"vsseedvr2_dit_{id(self)}",
            vae_id=f"vsseedvr2_vae_{id(self)}",
            block_swap_config={
                "blocks_to_swap": p.blocks_to_swap,
                "swap_io_components": p.swap_io_components,
                "offload_device": "cpu",
            },
            encode_tiled=p.vae_tiled,
            encode_tile_size=tile,
            encode_tile_overlap=tile_overlap,
            decode_tiled=p.vae_tiled,
            decode_tile_size=tile,
            decode_tile_overlap=tile_overlap,
            tile_debug="false",
            attention_mode=p.attention_mode,
            torch_compile_args_dit=None,
            torch_compile_args_vae=None,
        )
        ctx["cache_context"] = cache_context
        cache["runner"] = runner
        ctx["text_embeds"] = load_text_embeddings(script_directory, ctx["dit_device"], ctx["compute_dtype"], debug)

        frames, _ = compute_generation_info(
            ctx=ctx,
            images=frames,
            resolution=p.resolution,
            max_resolution=p.max_resolution,
            batch_size=p.batch_size,
            uniform_batch_size=p.uniform_batch_size,
            seed=p.seed,
            prepend_frames=0,
            temporal_overlap=p.temporal_overlap,
            debug=debug,
        )
        ctx = encode_all_batches(
            runner,
            ctx=ctx,
            images=frames,
            debug=debug,
            batch_size=p.batch_size,
            uniform_batch_size=p.uniform_batch_size,
            seed=p.seed,
            progress_callback=None,
            temporal_overlap=p.temporal_overlap,
            resolution=p.resolution,
            max_resolution=p.max_resolution,
            input_noise_scale=p.input_noise_scale,
            color_correction=p.color_correction,
        )
        ctx = upscale_all_batches(
            runner,
            ctx=ctx,
            debug=debug,
            progress_callback=None,
            seed=p.seed,
            latent_noise_scale=p.latent_noise_scale,
            cache_model=True,
        )
        ctx = decode_all_batches(runner, ctx=ctx, debug=debug, progress_callback=None, cache_model=True)
        ctx = postprocess_all_batches(
            ctx=ctx,
            debug=debug,
            progress_callback=None,
            color_correction=p.color_correction,
            prepend_frames=0,
            temporal_overlap=p.temporal_overlap,
            batch_size=p.batch_size,
        )
        result = ctx["final_video"]
        if result.is_cuda:
            result = result.cpu()
        if result.dtype != torch.float32:
            result = result.to(torch.float32)
        ctx["final_video"] = None
        clear_memory(debug=debug, deep=True, force=True)
        return result
