# Smoke test: vspipe -a "src=<video>" -a "models=<dir>" [-a "pkgs=<extra site dir>"] [-a "bs=<libbestsource>"] [-a "block=20"] smoke.vpy -
import json
import os
import sys

import vapoursynth as vs

core = vs.core
here = os.path.dirname(os.path.abspath(globals().get("__file__", "smoke.vpy")))
if globals().get("pkgs"):
    sys.path.insert(0, globals()["pkgs"])
sys.path.insert(0, os.path.dirname(here))

import vsseedvr2  # noqa: E402

if globals().get("bs"):
    core.std.LoadPlugin(globals()["bs"])
clip = core.bs.VideoSource(globals()["src"], cachemode=0)
fmt = getattr(vs, globals().get("fmt", "RGBS"))
clip = clip.resize.Bicubic(format=fmt, matrix_in_s=globals().get("matrix", "470bg"))
block = globals().get("block")
# kw: further seedvr2() arguments as JSON, e.g. -a "kw={\"blocks_to_swap\": 16}"
extra = json.loads(globals().get("kw") or "{}")
clip = vsseedvr2.seedvr2(
    clip,
    model=globals().get("model", "seedvr2_ema_3b-Q4_K_M.gguf"),
    model_dir=globals()["models"],
    block_size=int(block) if block else None,
    debug=bool(globals().get("debug")),
    **extra,
)
clip = clip.resize.Bicubic(format=vs.YUV420P10, matrix_s="709")
clip.set_output()
