import numpy as np
import onnx
import onnxruntime as ort
import torch

from amta.export import export_onnx


def test_exported_graph_matches_pytorch_outputs(tmp_path):
    from amta.models import LandmarkModel

    torch.manual_seed(11)
    model = LandmarkModel("mobilenet_v3_small", pretrained=False).eval()
    path = export_onnx(model, tmp_path / "model.onnx", 64, torch.device("cpu"))
    graph = onnx.load(path)
    onnx.checker.check_model(graph)

    sample = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        expected, _ = model(sample)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    output = session.run(["landmarks"], {"imagen": sample.numpy()})[0]
    assert output.shape == (1, 196)
    assert np.allclose(output, expected.numpy(), atol=1e-4, rtol=1e-4)


def test_export_creates_parent_directory(tmp_path):
    from amta.models import LandmarkModel

    model = LandmarkModel("mobilenet_v3_small", pretrained=False)
    path = export_onnx(model, tmp_path / "nested" / "dir" / "model.onnx", 64, torch.device("cpu"))
    assert path.parent.is_dir()
    assert path.stat().st_size > 0
