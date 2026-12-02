import math
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper
from sklearn.metrics import f1_score

import config


def make_session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = config.THREADS
    options.inter_op_num_threads = config.THREADS
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def onnx_logits(session: ort.InferenceSession, images: np.ndarray) -> np.ndarray:
    out = [session.run([config.OUTPUT_NAME], {config.INPUT_NAME: images[i:i + config.EVAL_BATCH_SIZE]})[0]
           for i in range(0, len(images), config.EVAL_BATCH_SIZE)]
    return np.concatenate(out)


def macro_f1(logits: np.ndarray, labels: np.ndarray) -> float:
    return float(f1_score(labels, logits.argmax(axis=1), average="macro",
                          labels=list(range(config.NUM_CLASSES))))


def export_check(torch_out: np.ndarray, onnx_out: np.ndarray, labels: np.ndarray,
                 ops: dict[str, int]) -> dict:
    result = {
        "max_abs_logit_diff": float(np.abs(onnx_out - torch_out).max()),
        "argmax_agreement": float((onnx_out.argmax(1) == torch_out.argmax(1)).mean()),
        "macro_f1_pytorch": macro_f1(torch_out, labels),
        "macro_f1_onnx_fp32": macro_f1(onnx_out, labels),
        "conv_nodes": ops.get("Conv", 0),
        "batchnorm_nodes": ops.get("BatchNormalization", 0),
    }
    print(f"max |z_ONNX − z_PyTorch| = {result['max_abs_logit_diff']:.3e}")
    print(f"Збіг класів (argmax): {result['argmax_agreement']:.4f}")
    print(f"macro-F1 PyTorch {result['macro_f1_pytorch']:.4f}, ONNX FP32 {result['macro_f1_onnx_fp32']:.4f}")
    print(f"Вузлів Conv: {result['conv_nodes']}, BatchNormalization: {result['batchnorm_nodes']}")
    ok = (result["max_abs_logit_diff"] < config.EXPORT_MAX_DIFF and result["argmax_agreement"] == 1.0
          and result["batchnorm_nodes"] == 0)
    if not ok:
        raise SystemExit("ONNX FP32 не відповідає моделі PyTorch")
    return result


def quality(logits: np.ndarray, ref_logits: np.ndarray, labels: np.ndarray) -> dict:
    n = len(labels)
    pred, ref = logits.argmax(1), ref_logits.argmax(1)
    correct, ref_correct = pred == labels, ref == labels
    b = int((correct & ~ref_correct).sum())
    c = int((~correct & ref_correct).sum())
    return {
        "macro_f1": macro_f1(logits, labels),
        "accuracy": float(correct.mean()),
        "agreement_with_fp32": float((pred == ref).mean()),
        "b": b,
        "c": c,
        "delta_acc": (b - c) / n,
        "se_delta_acc": math.sqrt(b + c) / n,
        "beyond_noise": abs(b - c) > 2 * math.sqrt(b + c),
        "n": n,
    }


def se_single(accuracy: float, n: int) -> float:
    return math.sqrt(accuracy * (1 - accuracy) / n)


def format_quality(rows: dict[str, dict]) -> str:
    lines = ["| Варіант | macro-F1 | accuracy | Згода з FP32 | b | c | Δacc ± SE |",
             "|---|---|---|---|---|---|---|"]
    for name, q in rows.items():
        delta = "—" if name == "FP32" else f"{q['delta_acc']:+.4f} ± {q['se_delta_acc']:.4f}"
        lines.append(f"| {name} | {q['macro_f1']:.4f} | {q['accuracy']:.4f} | {q['agreement_with_fp32']:.4f} | "
                     f"{q['b']} | {q['c']} | {delta} |")
    return "\n".join(lines)


def verdict(q: dict) -> str:
    bound = 2 * math.sqrt(q["b"] + q["c"])
    diff = q["b"] - q["c"]
    if not q["beyond_noise"]:
        return f"|b − c| = {abs(diff)} ≤ 2√(b + c) = {bound:.2f}: різниця якості не відрізняється від шуму"
    direction = "INT8 точніша" if diff > 0 else "INT8 гірша"
    return f"|b − c| = {abs(diff)} > 2√(b + c) = {bound:.2f}: різниця відрізняється від шуму, {direction}"


def channel_ranges(path: Path = config.FP32_PATH) -> dict:
    graph = onnx.load(path).graph
    weights = {init.name: numpy_helper.to_array(init) for init in graph.initializer}
    convs = []
    for node in graph.node:
        if node.op_type != "Conv":
            continue
        w = weights[node.input[1]]
        alpha = np.abs(w).reshape(w.shape[0], -1).max(axis=1)
        r = float(alpha.max() / np.median(alpha))
        convs.append({"name": node.name, "shape": list(w.shape), "r": r, "bits": math.log2(r)})
    median_r = float(np.median([c["r"] for c in convs]))
    top = sorted(convs, key=lambda c: -c["r"])[:3]
    return {"convs": convs, "top3": top, "median_r": median_r, "median_bits": math.log2(median_r)}


def format_channel_ranges(ranges: dict) -> str:
    lines = ["| Згортка | Форма ваг | r = max α / median α | log₂ r, біта |", "|---|---|---|---|"]
    for c in ranges["top3"]:
        lines.append(f"| `{c['name']}` | {tuple(c['shape'])} | {c['r']:.2f} | {c['bits']:.2f} |")
    lines.append(f"| медіана за {len(ranges['convs'])} згортками | | {ranges['median_r']:.2f} | "
                 f"{ranges['median_bits']:.2f} |")
    return "\n".join(lines)
