import hydra
import torch
import onnx
import numpy as np
import onnxruntime as ort
from omegaconf import DictConfig
from onnxsim import simplify

from src.model import PlanetModel

OPSET_VERSION = 18
RTOL = 1e-3
ATOL = 1e-4


def to_numpy(tensor: torch.Tensor) -> np.ndarray:
    if tensor.requires_grad:
        return tensor.detach().cpu().numpy()
    return tensor.cpu().numpy()


def export_onnx(model: PlanetModel, dummy_input: torch.Tensor, onnx_path: str):
    print(f"Exporting to {onnx_path}...")
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=OPSET_VERSION,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
    )


def simplify_onnx(onnx_path: str):
    print("Simplifying ONNX model...")
    onnx_model = onnx.load(onnx_path)
    model_simp, check = simplify(onnx_model)
    if check:
        onnx.save(model_simp, onnx_path)
        print("Model simplified successfully!")
    else:
        print("Model simplification failed!")


def validate_onnx(model: PlanetModel, dummy_input: torch.Tensor, onnx_path: str):
    print("Running sanity check...")
    ort_session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    ort_inputs = {ort_session.get_inputs()[0].name: to_numpy(dummy_input)}
    ort_outs = ort_session.run(None, ort_inputs)

    torch_out = model(dummy_input)

    np.testing.assert_allclose(
        to_numpy(torch_out),
        ort_outs[0],
        rtol=RTOL,
        atol=ATOL,
    )
    print("Outputs match perfectly!")


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def convert(cfg: DictConfig):
    ckpt_path = hydra.utils.to_absolute_path(cfg.paths.best_checkpoint)
    onnx_path = hydra.utils.to_absolute_path(cfg.paths.onnx_path)

    print(f"Loading checkpoint from {ckpt_path}")
    model = PlanetModel.load_from_checkpoint(ckpt_path, map_location="cpu")
    model.eval()

    dummy_input = torch.randn(1, 3, cfg.datamodule.img_size, cfg.datamodule.img_size)

    export_onnx(model, dummy_input, onnx_path)
    #simplify_onnx(onnx_path)
    validate_onnx(model, dummy_input, onnx_path)


if __name__ == "__main__":
    convert()