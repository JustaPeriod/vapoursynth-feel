"""Small networks in ArtCNN's layouts, as ONNX files and computed in numpy."""

import atexit
import tempfile
from pathlib import Path

import numpy as np


def _field(number: int, value: int | bytes | str) -> bytes:
    """A protobuf field: a number, or bytes with their length in front."""

    def varint(n: int) -> bytes:
        out = b""
        while n > 127:
            out, n = out + bytes([n & 127 | 128]), n >> 7
        return out + bytes([n])

    if isinstance(value, int):
        return varint(number << 3) + varint(value)
    data = value.encode() if isinstance(value, str) else value
    return varint(number << 3 | 2) + varint(len(data)) + data


def _attribute(name: str, value: int | str | list[int]) -> bytes:
    if isinstance(value, list):
        return _field(1, name) + b"".join(_field(8, x) for x in value) + _field(20, 7)
    number, kind = (3, 2) if isinstance(value, int) else (4, 3)
    return _field(1, name) + _field(number, value) + _field(20, kind)


class Network:
    """ArtCNN's layout ``C`` or ``R`` with random weights. A test may change its parts."""

    def __init__(self, layout, width, planes_in=1, planes_out=4, blocks=2, seed=1):
        rng = np.random.default_rng(seed)
        self.planes = planes_in
        self.nodes, self.weights = [], {}

        def node(op, *inputs, **attributes):
            name = f"{op}_{len(self.nodes)}"
            self.nodes.append([op, list(inputs), name, attributes])
            return name

        def conv(x, n_in, n_out, gain=1.0, bias=0.0):
            i = len(self.weights) // 2
            w = rng.normal(0, gain / np.sqrt(9 * n_in), (n_out, n_in, 3, 3))
            self.weights[f"w{i}"] = w.astype(np.float32)
            self.weights[f"b{i}"] = rng.normal(bias, 0.05, n_out).astype(np.float32)
            same = {"strides": [1, 1], "dilations": [1, 1], "auto_pad": "SAME_UPPER"}
            return node("Conv", x, f"w{i}", f"b{i}", **same)

        def silu(x):
            return node("Mul", x, node("Sigmoid", x))

        x = first = conv("input", planes_in, width)
        for _ in range(blocks):
            if layout == "C":
                x = node("Relu", conv(x, width, width))
            else:
                y = silu(conv(silu(conv(x, width, width)), width, width))
                x = node("Add", conv(y, width, width), x)
        x = node("Add", conv(x, width, width), first)
        x = conv(x, width, planes_out, 0.3, 0.5)
        if planes_out == 4:
            x = node("DepthToSpace", x, blocksize=2, mode="DCR")
        self.weights |= {"zero": np.float32(0), "one": np.float32(1)}
        node("Clip", x, "zero", "one")

    def file(self, *, half=False) -> bytes:
        graph = _field(2, "ArtCNN")
        for op, inputs, output, attributes in self.nodes:
            data = b"".join(_field(1, x) for x in inputs) + _field(2, output) + _field(4, op)
            data += b"".join(_field(5, _attribute(*x)) for x in attributes.items())
            graph += _field(1, data)
        for name, w in self.weights.items():
            w = np.asarray(w).astype(np.float16) if half else np.asarray(w)
            kind = {"f": 1, "e": 10, "d": 11}[w.dtype.char]
            shape = b"".join(_field(1, x) for x in w.shape)
            graph += _field(5, shape + _field(2, kind) + _field(8, name) + _field(9, w.tobytes()))
        dims = b"".join(_field(1, x) for x in (_field(1, 1), _field(1, self.planes), b"", b""))
        kind = _field(1, _field(1, 1) + _field(2, dims))
        graph += _field(11, _field(1, "input") + _field(2, kind))
        graph += _field(12, _field(1, self.nodes[-1][2]))
        return _field(1, 8) + _field(7, graph) + _field(8, _field(2, 19))  # version, opset

    def write(self, folder: Path, **kwargs) -> str:
        path = folder / "network.onnx"
        path.write_bytes(self.file(**kwargs))
        return str(path)

    def run(self, picture: np.ndarray) -> np.ndarray:
        """The picture that the network makes of planes in 0..1."""
        values = self.weights | {"input": picture.astype(np.float32)}
        for op, inputs, output, _ in self.nodes:
            x, *more = (values[name] for name in inputs)
            if op == "Conv":
                padded = np.pad(x, ((0, 0), (1, 1), (1, 1)))
                taps = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), (1, 2))
                x = np.einsum("oihw,iyxhw->oyx", more[0], taps, optimize=True)
                x += more[1][:, None, None]
            elif op == "Relu":
                x = np.maximum(x, 0)
            elif op == "Sigmoid":
                x = 1 / (1 + np.exp(-x))
            elif op == "Mul":
                x = x * more[0]
            elif op == "Add":
                x = x + more[0]
            elif op == "DepthToSpace":
                large = np.empty((1, x.shape[1] * 2, x.shape[2] * 2), x.dtype)
                for i, plane in enumerate(x):
                    large[0, i // 2 :: 2, i % 2 :: 2] = plane
                x = large
            elif op == "Clip":
                x = np.clip(x, 0, 1)
            values[output] = x
        return x


_FOLDER = tempfile.TemporaryDirectory(prefix="vsfeel_networks_")
atexit.register(_FOLDER.cleanup)


def network_file(*args) -> str:
    """A file with ``Network(*args)`` that stays until this process ends."""
    folder = Path(_FOLDER.name, "_".join(map(str, args)))
    folder.mkdir(exist_ok=True)
    return Network(*args).write(folder)
