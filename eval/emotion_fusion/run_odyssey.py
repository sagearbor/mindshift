"""Run the production tone backend (odyssey_dim) on a list of audio files.

Output: npz with per-clip arousal / dominance / valence. Audio is capped at
12 s (first 12 s) to bound memory. Uses server/tone_id.py unchanged.

usage (from repo root): MINDSHIFT_TONE_CACHE=... MINDSHIFT_TONE_AUDIO=dark \
       python -m eval.emotion_fusion.run_odyssey <list.tsv: id<TAB>path> <out.npz>
"""
import sys
import time

import numpy as np

from eval.emotion_fusion.run_acoustic import load
from server import tone_id


def main():
    lst, outp = sys.argv[1], sys.argv[2]
    rows = [line.rstrip("\n").split("\t") for line in open(lst) if line.strip()]
    ids, dims = [], []
    t0 = time.time()
    for i, (cid, path) in enumerate(rows):
        try:
            x = load(path)[: 12 * 16000]
            if len(x) < 1600 or float(np.abs(x).max()) < 1e-4:
                raise ValueError("empty/silent")
            s = tone_id.classify_pcm(x, 16000)["scores"]
        except Exception as exc:  # report the skip; never fabricate a row
            print("SKIP", cid, repr(exc)[:160], flush=True)
            continue
        ids.append(cid)
        dims.append([s["arousal"], s["dominance"], s["valence"]])
        if i % 200 == 0:
            print(i, len(rows), round(time.time() - t0, 1), flush=True)
    np.savez(outp, ids=np.array(ids), dims=np.array(dims, dtype=np.float32))
    print("done", len(ids), "of", len(rows), round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
