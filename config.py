import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

LAB_DIR = Path(__file__).resolve().parent
FP32_PATH = LAB_DIR / "lab4_fp32.onnx"
PREP_PATH = LAB_DIR / "lab4_fp32_prep.onnx"
INT8_PATH = LAB_DIR / "lab4_int8.onnx"
INT8_PER_TENSOR_PATH = LAB_DIR / "lab4_int8_per_tensor.onnx"
RESULTS_PATH = LAB_DIR / "lab4_results.json"

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
NUM_CLASSES = len(CLASSES)
TRAIN_DIR = "seg_train"
TEST_DIR = "seg_test"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

SPLIT_CONTROL = {
    "train": (1200, 11_993_084),
    "test": (1502, 33_351_444),
}

CALIB_SEED = 0
CALIB_SIZE = 200
CALIB_CONTROL = {
    "count": 200,
    "name_sum": 1_921_470,
    "per_class": {"buildings": 40, "forest": 35, "glacier": 36, "mountain": 33, "sea": 29, "street": 27},
}

OPSET = 17
INPUT_NAME = "input"
OUTPUT_NAME = "logits"
EVAL_BATCH_SIZE = 64
EXPORT_MAX_DIFF = 1e-3

LATENCY_ROUNDS = 3
LATENCY_WARMUP = 20
LATENCY_ITERS = 100
THREADS = 1
LATENCY_BATCH = 1
