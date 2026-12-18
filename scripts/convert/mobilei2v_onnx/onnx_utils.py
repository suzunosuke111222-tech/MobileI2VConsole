"""ONNX helpers: export, shared (deduplicated) external weights, quantization."""

from __future__ import annotations

import hashlib
import os
import pathlib

import numpy as np
import onnx
from onnx import numpy_helper

PAGE = 4096  # page-aligned offsets so ONNX Runtime can memory-map the weights


def _movedim_as_permute(self, source, destination):
    """Tensor.movedim via permute with non-negative indices.  The TorchScript
    ONNX exporter (torch 2.4) emits Transpose perms containing -1 for
    movedim(1, -1) (used throughout diffusers' LTX VAE), which ONNX rejects."""
    nd = self.dim()
    src = [s % nd for s in (source if isinstance(source, (list, tuple)) else [source])]
    dst = [d % nd for d in (destination if isinstance(destination, (list, tuple)) else [destination])]
    perm = [None] * nd
    for s, d in zip(src, dst):
        perm[d] = s
    rest = iter(i for i in range(nd) if i not in src)
    perm = [p if p is not None else next(rest) for p in perm]
    return self.permute(*perm)


def export(module, args, path, input_names, output_names, opset=17):
    import torch

    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    orig_method, orig_fn = torch.Tensor.movedim, torch.movedim
    torch.Tensor.movedim = _movedim_as_permute
    torch.movedim = _movedim_as_permute
    try:
      with torch.no_grad():
        torch.onnx.export(
            module, args, str(path),
            input_names=input_names, output_names=output_names,
            opset_version=opset, do_constant_folding=True,
        )
    finally:
        torch.Tensor.movedim, torch.movedim = orig_method, orig_fn
    return path


def _all_tensors(model):
    # Graph initializers only: ONNX Runtime does not reliably support external
    # data inside Constant-node attributes, so those stay inline.
    return list(model.graph.initializer)


class SharedWeights:
    """Writes the large tensors of many ONNX graphs into one blob, storing each
    distinct tensor once.  Graphs for different resolutions/frame counts share
    every weight, so N shape variants cost ~1x the weight size on disk."""

    def __init__(self, blob_path, threshold=1024):
        self.blob_path = pathlib.Path(blob_path)
        self.threshold = threshold
        self.index: dict[str, tuple[int, int]] = {}
        self.blob_path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.blob_path, "wb")

    def add_model(self, src_path, dst_path):
        model = onnx.load(str(src_path), load_external_data=True)
        for t in _all_tensors(model):
            if not t.HasField("raw_data"):
                if numpy_helper.to_array(t).nbytes < self.threshold:
                    continue
                t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(t), t.name))
            raw = t.raw_data
            if len(raw) < self.threshold:
                continue
            digest = hashlib.sha256(raw).hexdigest() + f":{t.data_type}"
            if digest not in self.index:
                pos = self._f.tell()
                pad = (-pos) % PAGE
                if pad:
                    self._f.write(b"\0" * pad)
                    pos += pad
                self._f.write(raw)
                self.index[digest] = (pos, len(raw))
            off, length = self.index[digest]
            t.ClearField("raw_data")
            del t.external_data[:]
            t.data_location = onnx.TensorProto.EXTERNAL
            for k, v in (("location", self.blob_path.name), ("offset", str(off)), ("length", str(length))):
                e = t.external_data.add()
                e.key, e.value = k, v
        dst_path = pathlib.Path(dst_path)
        if dst_path.parent.resolve() != self.blob_path.parent.resolve():
            raise ValueError("graph and blob must live in the same directory")
        onnx.save(model, str(dst_path))
        return dst_path

    def close(self):
        self._f.close()
        return self.blob_path.stat().st_size


def check(path):
    onnx.checker.check_model(str(path), full_check=False)


def quantize_int8(src, dst):
    """Dynamic int8 (weights int8, activations quantized at run time) for the
    MatMul ops, which after GLUMBConvAsLinear hold ~all transformer weights."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=str(src), model_output=str(dst),
        op_types_to_quantize=["MatMul"],
        weight_type=QuantType.QInt8,
        per_channel=False,
        reduce_range=False,
        use_external_data_format=True,
    )
    return pathlib.Path(dst)


def file_sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def psnr(ref, x):
    ref = np.asarray(ref, np.float64)
    x = np.asarray(x, np.float64)
    mse = float(np.mean((ref - x) ** 2))
    peak = float(np.max(np.abs(ref))) or 1.0
    return float("inf") if mse == 0 else 10 * np.log10(peak * peak / mse)


def cleanup(paths):
    for p in paths:
        try:
            os.remove(p)
        except FileNotFoundError:
            pass
