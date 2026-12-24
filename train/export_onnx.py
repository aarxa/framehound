"""Export a model made by framehound learn to ONNX, for checking frames in the browser (framehound live).

Writes model.onnx (weights in half precision, inputs and outputs in float32) and model.json (the glitch types and the
score threshold) into --out. It then checks the export against PyTorch on a few frames, if --frames is given.

    .venv/bin/python train/export_onnx.py --model models/hexgl --out live/dist/model [--frames watch/hexgl-wrongtex/frames]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from eval_glitchbench import prepare
from train import build_model

WIDTH, HEIGHT = 768, 448  # the training frames (768x432), padded to a multiple of 32 as check.py does


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="a folder made by framehound learn (model.pt and report.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", default=None, help="a folder of frames to compare PyTorch and ONNX on")
    args = ap.parse_args()

    import onnx
    import onnxruntime as ort
    from onnxconverter_common import float16

    model_dir, out = Path(args.model), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(model_dir / "model.pt", map_location="cpu", weights_only=False)
    report = json.loads((model_dir / "report.json").read_text())
    model = build_model(len(ck["types"]), ck["encoder"], pretrained=False)
    model.load_state_dict(ck["model"])
    model.eval()

    full = out / "model.fp32.onnx"
    torch.onnx.export(model, torch.zeros(1, 3, HEIGHT, WIDTH), str(full), input_names=["image"],
                      output_names=["mask", "type"], opset_version=17, dynamo=False)
    half = float16.convert_float_to_float16(onnx.load(str(full)), keep_io_types=True)
    onnx.save(half, str(out / "model.onnx"))
    full.unlink()
    (out / "model.json").write_text(json.dumps({
        "types": ck["types"], "encoder": ck["encoder"], "width": WIDTH, "height": HEIGHT, "frame_height": 432,
        "threshold": report["threshold_at_5pct_false_alarms"], "auroc": report["auroc"],
        "caught_at_5pct_false_alarms": report["caught_at_5pct_false_alarms"],
    }, indent=1))
    print(f"{out / 'model.onnx'}: {(out / 'model.onnx').stat().st_size / 1e6:.1f} MB")

    if args.frames:
        session = ort.InferenceSession(str(out / "model.onnx"), providers=["CPUExecutionProvider"])
        worst = 0.0
        for f in sorted(Path(args.frames).glob("*.png"))[:8]:
            x, _, _ = prepare(Image.open(f).convert("RGB"), 432)
            with torch.no_grad():
                _, type_logits = model(x[None])
            want = float(1 - type_logits.softmax(1)[0, 0])
            _, t = session.run(None, {"image": x[None].numpy()})
            p = np.exp(t[0] - t[0].max())
            got = float(1 - p[0] / p.sum())
            worst = max(worst, abs(want - got))
        print(f"largest score difference from PyTorch: {worst:.4f}")
        if worst > 0.01:
            raise SystemExit("the ONNX model does not match PyTorch")


if __name__ == "__main__":
    main()
