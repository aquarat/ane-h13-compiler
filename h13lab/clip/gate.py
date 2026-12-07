"""Alternate two preprocessed images; check every normalized embedding against CPU."""
import argparse

import numpy as np

from .runtime import open_visual


def gate(session, images, references, calls):
    if len(images) != 2 or len(references) != 2 or calls < 2 or calls % 2:
        raise ValueError("expected two image/reference pairs and an even call count")
    if np.array_equal(images[0].astype(np.float16), images[1].astype(np.float16)):
        raise ValueError("inputs must differ after FP16 conversion")
    refs = []
    for reference in references:
        if reference.shape not in ((1024,), (1, 1024)):
            raise ValueError("expected a 1024-element CPU embedding")
        v = reference.reshape(1024).astype(np.float64)
        norm = np.linalg.norm(v)
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("invalid CPU embedding")
        refs.append(v / norm)
    for i in range(calls):
        index = i % 2
        y, = session.run(["embedding"], {"image": images[index]})
        v = y.reshape(1024).astype(np.float64)
        if not (v @ refs[index] >= .995 and v @ refs[1-index] < .995):
            raise ValueError(f"call {i+1}: incorrect or indistinguishable embedding")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("package")
    p.add_argument("lib_dir")
    p.add_argument("image", nargs=2)
    p.add_argument("reference", nargs=2)
    p.add_argument("--calls", type=int, default=4)
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    images = [np.load(path, allow_pickle=False) for path in args.image]
    references = [np.load(path, allow_pickle=False) for path in args.reference]
    with open_visual(args.package, args.lib_dir, replay=args.replay) as session:
        gate(session, images, references, args.calls)
    print(f"Checked all {args.calls} alternating visual embeddings.")
