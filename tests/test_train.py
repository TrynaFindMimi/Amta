import torch

from amta.data import LandmarksDataset, make_loader, train_val_split
from amta.models import LandmarkModel
from amta.train import evaluate, fit, load_checkpoint, predict, save_checkpoint


def test_fit_runs_one_epoch(cache_frame):
    train, val = train_val_split(cache_frame, val_fraction=0.25, seed=0)
    train_loader = make_loader(
        LandmarksDataset(train, 64, augment=True), batch_size=4, shuffle=True
    )
    val_loader = make_loader(LandmarksDataset(val, 64), batch_size=4)
    model = LandmarkModel("mobilenet_v3_small", pretrained=False)
    history = fit(
        model,
        train_loader,
        val_loader,
        epochs=1,
        size=64,
        device=torch.device("cpu"),
        lr=1e-3,
        patience=2,
        verbose=False,
    )
    assert list(history.columns) == [
        "epoch",
        "lr",
        "train_loss",
        "val_loss",
        "train_nme",
        "val_nme",
        "train_pck",
        "val_pck",
        "seconds",
    ]
    assert history["val_nme"].notna().all()


def test_predict_and_evaluate(cache_frame):
    loader = make_loader(LandmarksDataset(cache_frame, 64), batch_size=4)
    model = LandmarkModel("mobilenet_v3_small", pretrained=False)
    predictions, targets = predict(model, loader, torch.device("cpu"))
    assert predictions.shape == (8, 196)
    assert targets.shape == (8, 196)
    metrics = evaluate(model, loader, 64, torch.device("cpu"))
    assert set(metrics) == {"nme", "pck"}
    assert metrics["nme"] > 0.0
    assert 0.0 <= metrics["pck"] <= 100.0


def test_checkpoint_roundtrip(cache_frame, tmp_path):
    model = LandmarkModel("mobilenet_v3_small", pretrained=False)
    path = tmp_path / "model.pt"
    save_checkpoint(path, model, {"size": 64})
    assert path.is_file()
    restored = LandmarkModel("mobilenet_v3_small", pretrained=False)
    meta = load_checkpoint(path, restored, torch.device("cpu"))
    assert meta == {"size": 64}
    for left, right in zip(model.state_dict().values(), restored.state_dict().values()):
        assert (left == right).all()
