"""vsscale support: ``core.vsfeel.Model`` as a backend for its ``ArtCNN``.

Usage:

    from vsfeel import Backend
    from vsscale import ArtCNN

    doubled = ArtCNN.R8F64(backend=Backend.VSFEEL).supersample(clip)
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from vsscale.mlrt.backend.base import Backend
from vstools import core, vs

__all__ = ["VSFEEL"]


@dataclass(kw_only=True, frozen=True)
class VSFEEL(Backend):
    """Runs ArtCNN's networks on ``core.vsfeel.Model``. It has no settings."""

    plugin = core.lazy.vsfeel

    def inference(  # type: ignore[override]
        self,
        clips: vs.VideoNode | Sequence[vs.VideoNode],
        network_path: str | os.PathLike[str],
        /,
        overlap: tuple[int, int],
        tilesize: tuple[int, int],
        **kwargs: Any,
    ) -> vs.VideoNode | list[vs.VideoNode]:
        """Like the base class, and a CPU clip gives a CPU clip back.

        vsscale joins the result with planes of its own, and VapourSynth refuses
        to mix CPU and GPU clips there.
        """
        out = super().inference(clips, network_path, overlap, tilesize, **kwargs)
        clip = clips if isinstance(clips, vs.VideoNode) else clips[0]
        if clip.gpu_resident:
            return out
        if isinstance(out, vs.VideoNode):
            return out.std.GPUDownload()
        return [plane.std.GPUDownload() for plane in out]
