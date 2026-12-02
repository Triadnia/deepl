import argparse
import json
from pathlib import Path

import numpy as np

import config
import convert
import data
import evaluate
import latency


def main() -> None:
    parser = argparse.ArgumentParser(description="ЛР4: експорт у ONNX, статична квантизація INT8, якість і затримка")
    parser.add_argument("--model", type=Path, required=True, help="lab3_model.pt з ЛР3")
    parser.add_argument("--split", type=Path, required=True, help="split.csv з ЛР3")
    parser.add_argument("--data", type=Path, required=True,
                        help="тека з розпакованим набором (містить seg_train/ і seg_test/)")
    args = parser.parse_args()
    results = {"environment": latency.environment()}
    print("Середовище: " + ", ".join(f"{k}={v}" for k, v in results["environment"].items() if k != "cpu_features"))

    print("\n=== Поділ і калібрувальна вибірка ===")
    rows = data.read_split(args.split)
    results["split"] = data.check_split(rows)
    calib = data.calibration_rows(rows)
    results["calibration"] = data.check_calibration(calib)

    model, meta = convert.load_model(args.model)
    results["model"] = meta
    img_size = meta["img_size"]
    test_rows = [row for row in rows if row["part"] == "test"]
    test_images, test_labels = data.load_images(test_rows, args.data, img_size)
    calib_images, _ = data.load_images(calib, args.data, img_size)

    print("\n=== 1. Експорт і перевірка відповідності ===")
    export_sec = convert.export_onnx(model, img_size)
    print(f"Експорт: {export_sec:.2f} с")
    torch_out = convert.torch_logits(model, test_images)
    fp32_out = evaluate.onnx_logits(evaluate.make_session(config.FP32_PATH), test_images)
    results["export"] = {"time_sec": export_sec,
                         **evaluate.export_check(torch_out, fp32_out, test_labels,
                                                 convert.op_counts(config.FP32_PATH))}

    print("\n=== 4. Діапазони каналів ===")
    ranges = evaluate.channel_ranges()
    results["channel_ranges"] = ranges
    print(evaluate.format_channel_ranges(ranges))

    print("\n=== 2. Квантизація ===")
    results["quantization"] = {
        "per_channel": convert.quantize(calib_images, True, config.INT8_PATH),
        "per_tensor": convert.quantize(calib_images, False, config.INT8_PER_TENSOR_PATH),
    }
    for name, t in results["quantization"].items():
        print(f"{name}: quant_pre_process {t['pre_process_sec']:.2f} с, quantize_static {t['quantize_sec']:.2f} с")

    print("\n=== 3. Якість ===")
    int8_out = evaluate.onnx_logits(evaluate.make_session(config.INT8_PATH), test_images)
    per_tensor_out = evaluate.onnx_logits(evaluate.make_session(config.INT8_PER_TENSOR_PATH), test_images)
    quality = {
        "FP32": evaluate.quality(fp32_out, fp32_out, test_labels),
        "INT8": evaluate.quality(int8_out, fp32_out, test_labels),
        "INT8 per-tensor": evaluate.quality(per_tensor_out, fp32_out, test_labels),
    }
    se_single = evaluate.se_single(quality["FP32"]["accuracy"], len(test_labels))
    results["quality"] = quality
    results["se_single_accuracy_fp32"] = se_single
    results["verdicts"] = {name: evaluate.verdict(quality[name]) for name in ("INT8", "INT8 per-tensor")}
    print(evaluate.format_quality(quality))
    for name, text in results["verdicts"].items():
        print(f"{name}: {text}")
    print(f"SE(Δacc) INT8 = {quality['INT8']['se_delta_acc']:.4f}, SE однієї моделі √(p(1−p)/n) = {se_single:.4f}")

    print("\n=== 5. Затримка ===")
    sessions = {"FP32": evaluate.make_session(config.FP32_PATH), "INT8": evaluate.make_session(config.INT8_PATH)}
    image = np.ascontiguousarray(test_images[:config.LATENCY_BATCH])
    lat = latency.latency(sessions, image)
    sizes = {"FP32": convert.file_mb(config.FP32_PATH), "INT8": convert.file_mb(config.INT8_PATH),
             "INT8 per-tensor": convert.file_mb(config.INT8_PER_TENSOR_PATH)}
    results["latency"] = lat
    results["file_mb"] = sizes
    results["ratios"] = {
        "file_size": sizes["FP32"] / sizes["INT8"],
        "speedup_p50": lat["FP32"]["p50_ms"] / lat["INT8"]["p50_ms"],
        "speedup_p95": lat["FP32"]["p95_ms"] / lat["INT8"]["p95_ms"],
        "latency_change_measured": latency.measured(lat["FP32"], lat["INT8"]),
    }
    print(latency.format_latency(lat, sizes))
    r = results["ratios"]
    print(f"Розмір файлу менший у {r['file_size']:.2f} раза, прискорення p50 {r['speedup_p50']:.2f}, "
          f"p95 {r['speedup_p95']:.2f}; зміна затримки виміряна: {'так' if r['latency_change_measured'] else 'ні'}")

    with open(config.RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nРезультати записано в {config.RESULTS_PATH.name}")


if __name__ == "__main__":
    main()
