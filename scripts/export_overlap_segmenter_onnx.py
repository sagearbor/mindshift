#!/usr/bin/env python3
"""Export pyannote/segmentation-3.0 (MIT) to ONNX for the phone's overlap probe
(apps/mobile/src/live/overlapSegmenter.ts).

    uv run --no-project --python 3.12 --with "torch==2.8.0" --with "torchaudio==2.8.0" \
        --with "pyannote.audio>=3.3,<4" --with "numpy<2.3" --with onnx --with onnxruntime \
        python scripts/export_overlap_segmenter_onnx.py tmp/models/pyannote_segmentation_3_0.onnx

Reads the checkpoint from the local Hugging Face cache only (the repo is
gated: accept its terms on huggingface.co and download it once with your own
token; this script never downloads). Output: 5.9 MB, input ``x`` float32
[batch, 1, samples] at 16 kHz, output ``y`` [batch, frames, 7] log-probabilities
over the powerset classes (0 nobody, 1-3 one speaker, 4-6 two speakers).
The export is checked against the PyTorch model and timed on one CPU thread.
The .onnx file is NOT committed.
"""
from __future__ import annotations

import glob
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
# the official checkpoint pickles a TorchVersion object; it comes from the owner's own HF cache
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    out = sys.argv[1]
    import numpy as np
    import torch
    from pyannote.audio import Model

    found = glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--pyannote--segmentation-3.0/snapshots/*/pytorch_model.bin"))
    if not found:
        print("pyannote/segmentation-3.0 is not in the local Hugging Face cache; nothing exported.")
        return 1
    model = Model.from_pretrained(found[0])
    model.eval()
    x = torch.randn(1, 1, 5 * 16000)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.onnx.export(model, x, out, input_names=["x"], output_names=["y"],
                      dynamic_axes={"x": {0: "b", 2: "t"}, "y": {0: "b", 1: "f"}}, opset_version=17, dynamo=False)
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(out, so, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(x).numpy()
    got = sess.run(None, {"x": x.numpy()})[0]
    diff = float(np.abs(got - ref).max())
    print(f"wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB); max |onnx - torch| = {diff:.2e}; output {got.shape}")
    if diff > 1e-3:
        print("export does not match the PyTorch model")
        return 1
    for sec in (5, 10):
        xx = np.random.randn(1, 1, 16000 * sec).astype(np.float32)
        sess.run(None, {"x": xx})
        t = time.time()
        for _ in range(20):
            sess.run(None, {"x": xx})
        print(f"{sec} s chunk: {(time.time() - t) / 20 * 1000:.1f} ms per pass on one CPU thread of this machine")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
