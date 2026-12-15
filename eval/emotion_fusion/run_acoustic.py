"""Run a private int8 Whisper-encoder emotion classifier on a list of audio files.

Weights are read IN PLACE from the private weights repo (never copied into this
repo). Output: npz of per-clip 6-class probabilities. Clips longer than 6 s are
cut into non-overlapping 6 s windows (tail kept if >= 1 s) and the window
probabilities are averaged.

usage: MINDSHIFT_EMOTION_PRIVATE=/path/to/mindshift-emotion-private \
       python run_acoustic.py <tiny|base|small> <list.tsv: id<TAB>path> <out.npz>
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

LABELS = ["anger", "disgust", "fear", "happiness", "neutral", "sadness"]
WIN = 6 * 16000
WHISPER_TINY_REV = "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"


def load(path):
    import soundfile as sf
    from scipy.signal import resample_poly

    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != 16000:
        g = math.gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    return x


def windows(x):
    if len(x) <= WIN:
        return [x]
    out = [x[i:i + WIN] for i in range(0, len(x), WIN)]
    if len(out[-1]) < 16000:
        out = out[:-1]
    return out


def main():
    import onnxruntime as ort
    from transformers import WhisperFeatureExtractor

    size, lst, outp = sys.argv[1], sys.argv[2], sys.argv[3]
    priv = Path(os.environ["MINDSHIFT_EMOTION_PRIVATE"]) / "results"
    model = priv / f"{size}-finetuned-v1/export/emotion-int8.onnx"
    contract = json.loads((model.parent / "input_contract.json").read_text())
    assert contract["labels"] == LABELS
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(model), sess_options=so, providers=["CPUExecutionProvider"])
    fe_dir = (Path.home() / ".cache/huggingface/hub/models--openai--whisper-tiny/snapshots" / WHISPER_TINY_REV)
    fe = WhisperFeatureExtractor.from_pretrained(fe_dir, local_files_only=True)
    rows = [line.rstrip("\n").split("\t") for line in open(lst) if line.strip()]
    ids, probs, nwin, dur = [], [], [], []
    t0 = time.time()
    for i, (cid, path) in enumerate(rows):
        try:
            x = load(path)
            if len(x) < 1600 or not np.isfinite(x).all() or float(np.abs(x).max()) < 1e-4:
                raise ValueError("empty/silent")
            ws = windows(x)
            mel = fe(ws, sampling_rate=16000, padding="max_length", max_length=WIN,
                     truncation=False, return_tensors="np").input_features.astype(np.float32)
            lens = np.array([min(300, (len(w) + 319) // 320) for w in ws], dtype=np.int64)
            p = sess.run(None, {"log_mel": mel, "valid_frames": lens})[0].mean(axis=0)
        except Exception as exc:  # report the skip; never fabricate a row
            print("SKIP", cid, repr(exc)[:120], flush=True)
            continue
        ids.append(cid)
        probs.append(p)
        nwin.append(len(ws))
        dur.append(len(x) / 16000)
        if i % 300 == 0:
            print(i, len(rows), round(time.time() - t0, 1), flush=True)
    np.savez(outp, ids=np.array(ids), probs=np.array(probs, dtype=np.float32),
             nwin=np.array(nwin), dur=np.array(dur, dtype=np.float32))
    print("done", len(ids), "of", len(rows), round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
