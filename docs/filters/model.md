# Model

Runs the neural networks of [ArtCNN](https://github.com/Artoriuz/ArtCNN) by Artoriuz from their ONNX files, with ideas for its speed from [ArtHIP](https://github.com/TheFeelTrain/ArtHIP).

ArtCNN doubles the size of anime, or repairs its color planes or JPEG damage at the same size. Model works like the plugins of [vs-mlrt](https://github.com/AmusementClub/vs-mlrt), so [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) can use it for its `ArtCNN` scalers. A new network works as soon as its file is there, if it is built like the others. It needs no other runtime.

`R8F64` runs at about 8 fps at 1080p on an RTX 5070 Ti Laptop, and `R16F96` at about a fifth of that. `C4F32` (about 135 fps) and `C4F16` (about 325 fps) are many times faster. See [Performance](../performance.md) for other cards.

With an NVIDIA card, TensorRT is still faster for `R8F64`.

## With vs-jetpack

```bash
vsscale onnx download ArtCNN
```

```python
import vsfeel
from vsscale import ArtCNN
from vstools import depth

doubled = ArtCNN.R8F64(backend=vsfeel.Backend.VSFEEL).supersample(depth(clip, 32))

# The upscaler in feel_aa
aa = vsfeel.feel_aa(depth(clip, 32), supersampler=ArtCNN.C4F32(backend=vsfeel.Backend.VSFEEL))
```

vs-jetpack finds the file, converts the clip, and takes float clips only. Some of its steps run on the CPU, so the result is a CPU clip for a CPU clip.

## On its own

```python
core.vsfeel.Model(
    clip[] clips,
    string network_path[,
    int[] overlap=[0, 0],
    int[] tilesize,
    string flexible_output_prop]
)
```

### Parameters

- ### `clips`
    (clip): One clip in 16-bit integer, half float, or 32-bit float.

    | Network | Clip | Result |
    |---|---|---|
    | `C4F16`, `C4F32`, `R8F64`, `R16F96`, and their `_DN` and `_DS` versions | Gray | Gray, twice the width and height |
    | `R8F64_Chroma`, `R8F64_Chroma_DN` | YUV 4:4:4 | The same clip with new U and V planes |
    | `R8F64_JPEG420`, `R8F64_JPEG444` | RGB (or YUV 4:4:4, for a network that was trained on it) | The same format |

    **Float clips go to the network as they are, with 0 to 1 in every plane.** That includes U and V, which are -0.5 to 0.5 in VapourSynth and in the other filters here: add 0.5 before and subtract it after. vs-jetpack does that itself. 16-bit integer clips need nothing: they are converted by their `_Range` property (`1` = full range, `0` or absent = limited range, except in RGB, where absent means full).
- ### `network_path`
    (string): The ONNX file. It has to be one of ArtCNN's two layouts: 3x3 convolutions with ReLU, or in residual blocks with SiLU, 16, 32, 64, or 96 channels wide. Other networks, such as Waifu2x and DPIR, give an error that says what is in the way.
- ### `overlap`, `tilesize`
    (int[], defaults: 0, the whole frame): Accepted for vs-mlrt's sake, as width and height. They change nothing, because the frame is always processed in strips that fit together without seams. The picture is that of the whole frame, where a backend that uses tiles differs along their edges. The strips also keep memory use low, so tiles aren't needed for that.
- ### `flexible_output_prop`
    (string): Return each output plane as a gray frame in the frame properties `<name>0`, `<name>1`, and so on, for `std.PropToClip`. The function then returns `clip` and `num_planes`. vs-jetpack uses it for the chroma networks.

### Examples

```python
from vsscale import get_model_path

# 2x luma upscale from an 8-bit YUV clip, recombined with upscaled chroma
clip16 = core.resize.Point(clip, format=vs.YUV420P16)
y = core.std.ShufflePlanes(clip16, 0, vs.GRAY)
y_2x = core.vsfeel.Model(y, get_model_path("ArtCNN", "ArtCNN_C4F32"))
chroma_2x = core.resize.Spline36(clip16, y_2x.width, y_2x.height)
upscaled = core.std.ShufflePlanes([core.std.GPUDownload(y_2x), chroma_2x], [0, 1, 2], vs.YUV)

# 1x chroma refinement on a 16-bit YUV 4:4:4 clip (the chroma networks expect
# bilinear-upsampled BT.709 4:2:0 chroma)
yuv444 = core.resize.Bilinear(clip, format=vs.YUV444P16)
refined = core.vsfeel.Model(yuv444, get_model_path("ArtCNN", "ArtCNN_R8F64_Chroma"))
```
