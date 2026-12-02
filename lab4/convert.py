import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import torch
from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from torch import nn
from torchvision.models import resnet18

import config
from data import ImageReader


def load_model(path: Path) -> tuple[nn.Module, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["classes"] != config.CLASSES:
        raise SystemExit(f"Порядок класів у {path.name} не збігається з ЛР3: {checkpoint['classes']}")
    model = resnet18(weights=None)
    model.fc = nn.Linear(512, config.NUM_CLASSES)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    meta = {k: checkpoint[k] for k in ("regime", "seed", "classes", "img_size")}
    return model, meta


@torch.no_grad()
def torch_logits(model: nn.Module, images: np.ndarray) -> np.ndarray:
    out = [model(torch.from_numpy(images[i:i + config.EVAL_BATCH_SIZE])).numpy()
           for i in range(0, len(images), config.EVAL_BATCH_SIZE)]
    return np.concatenate(out)


def export_onnx(model: nn.Module, img_size: int, path: Path = config.FP32_PATH) -> float:
    dummy = torch.zeros(1, 3, img_size, img_size)
    start = time.perf_counter()
    torch.onnx.export(
        model, dummy, path,
        dynamo=False,
        opset_version=config.OPSET,
        input_names=[config.INPUT_NAME],
        output_names=[config.OUTPUT_NAME],
        dynamic_axes={config.INPUT_NAME: {0: "batch"}, config.OUTPUT_NAME: {0: "batch"}},
    )
    return time.perf_counter() - start


def op_counts(path: Path) -> dict[str, int]:
    return dict(Counter(node.op_type for node in onnx.load(path).graph.node))


def quantize(calib_images: np.ndarray, per_channel: bool, out_path: Path) -> dict:
    start = time.perf_counter()
    quant_pre_process(str(config.FP32_PATH), str(config.PREP_PATH), skip_symbolic_shape=True)
    prep_time = time.perf_counter() - start
    start = time.perf_counter()
    quantize_static(
        str(config.PREP_PATH), str(out_path), ImageReader(calib_images),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        calibrate_method=CalibrationMethod.MinMax,
    )
    quant_time = time.perf_counter() - start
    return {"pre_process_sec": prep_time, "quantize_sec": quant_time,
            "total_sec": prep_time + quant_time}


def file_mb(path: Path) -> float:
    return path.stat().st_size / 1e6
