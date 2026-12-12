import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from torch import nn


class LandmarkOutput(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.model(image)[0]


def export_onnx(
    model: nn.Module,
    path: Path,
    size: int,
    device: torch.device,
    opset: int = 17,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = LandmarkOutput(model).to(device).eval()
    dummy = torch.zeros(1, 3, size, size, device=device)
    torch.onnx.export(
        wrapper,
        dummy,
        path,
        input_names=["imagen"],
        output_names=["landmarks"],
        dynamic_axes={"imagen": {0: "batch"}, "landmarks": {0: "batch"}},
        opset_version=opset,
        dynamo=False,
    )
    return path


class CalibrationReader(CalibrationDataReader):
    def __init__(self, loader) -> None:
        self.samples = iter(
            image.numpy().astype(np.float32) for image, _ in loader for image in [image[:1]]
        )

    def get_next(self):
        sample = next(self.samples, None)
        return None if sample is None else {"imagen": sample}


def quantize_int8(
    onnx_fp32: Path,
    onnx_int8: Path,
    calibration_loader,
) -> Path:
    quantize_static(
        str(onnx_fp32),
        str(onnx_int8),
        CalibrationReader(calibration_loader),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
    )
    return onnx_int8


def benchmark(
    path: Path,
    size: int,
    runs: int = 100,
    warmup: int = 10,
) -> dict[str, float]:
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    output = session.get_outputs()[0].name
    sample = np.random.default_rng(42).standard_normal((1, 3, size, size), dtype=np.float32)
    for _ in range(warmup):
        session.run([output], {name: sample})
    timings = np.empty(runs, dtype=np.float64)
    for index in range(runs):
        start = time.perf_counter()
        session.run([output], {name: sample})
        timings[index] = (time.perf_counter() - start) * 1000.0
    return {
        "size_mb": path.stat().st_size / 1e6,
        "p50_ms": float(np.percentile(timings, 50)),
        "p95_ms": float(np.percentile(timings, 95)),
        "mean_ms": float(timings.mean()),
        "fps": float(1000.0 / timings.mean()),
    }


@torch.no_grad()
def benchmark_torch(
    model: nn.Module,
    size: int,
    device: torch.device,
    runs: int = 100,
    warmup: int = 10,
) -> dict[str, float]:
    model.eval()
    sample = torch.randn(1, 3, size, size, device=device)
    for _ in range(warmup):
        model(sample)
    timings = np.empty(runs, dtype=np.float64)
    for index in range(runs):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize()
        timings[index] = (time.perf_counter() - start) * 1000.0
    return {
        "size_mb": float("nan"),
        "p50_ms": float(np.percentile(timings, 50)),
        "p95_ms": float(np.percentile(timings, 95)),
        "mean_ms": float(timings.mean()),
        "fps": float(1000.0 / timings.mean()),
    }
