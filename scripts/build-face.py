"""Build a qualified buffalo_l or antelopev2 package and verify its device programs."""
import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "h13lab"))
from linked_detection import DetectorLowering, KIT_ALWAYS_ON_BOOT, KIT_D7, KIT_D10B6, KIT_DEFAULT
from real_recognition import MEASURED_LIMITS, RealRecognizer
from antelope import GLINTR100_ONNX, GLINTR100_PRESET, GLINTR100_PROGRAM, SCRFD_PRESET


DETECTOR = {
    "scrfd": SCRFD_PRESET,
    "d10b7p": KIT_DEFAULT,
    "fullsci": KIT_ALWAYS_ON_BOOT,
    "d10b6": KIT_D10B6,
    "d7": KIT_D7,
}
RECOGNIZER = {
    "glintr100": GLINTR100_PRESET,
    "v10s": {},
    "v9cw14": {"sparse_ops": ()},
    "v9cw": {"palette_ops": ("chan", "conv7", "stream")},
    "v8": {"palette_ops": ()},
    "v7r": {"palette_ops": (), "l2_window": None, "l2_stride2": False},
}
MODEL_SHA = {
    "recognizer": "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
    "detector": "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
}
PROGRAM_SHA = {
    "glintr100": GLINTR100_PROGRAM,
    "d10b7p": "fed524f3479d8666b867626f7babf8ab990bdf2f00f6ab300fbdc5ff9cb86251",
    "fullsci": "ddccfa565c5319d456a891460165e33fc290ffec69b542010c8cb4eb0076868e",
    "d10b6": "42b4cfc2a8be48d910acf7644c633e424ebe341eefb67db554a653d350564cd5",
    "d7": "8791b5bde58dc9dd63c14ebfbabcdb1fdb4f99fbc6b47bb8ba9f86533a336bfb",
    "p2": "7be9ddf4acf503251372c841316586e5cc15f792db8c40b61712f2b4273ea100",
    "v10s": "fe1de1a3a45b33e70bdcb2a56c12949fdc3b05438186947c39a4196a01bf250e",
    "v9cw14": "49de5bf56001be53b44f94834763904b557e5b22aed02628d48413bb04bc2a1e",
    "v9cw": "308a75d1fb9904bbda04f102737175cecd7bc66ab780757d020bdf2e8cf3d2c8",
    "v8": "ea4f7aa8fc27f0fcf667e8bd56ccc39d94f873cfb05fd416d7e50cedb5197554",
    "v7r": "e269762fd51c474cf1c4885246201d1778d6d566b9d9d3120a92ab0c5a5c421e",
}


def write_program(path, program, key):
    digest = hashlib.sha256(program).hexdigest()
    if digest != PROGRAM_SHA[key]:
        raise ValueError(f"{path.name}: expected {PROGRAM_SHA[key]}, built {digest}")
    path.write_bytes(program)
    print(f"{digest}  {path.name}", flush=True)
    return digest


def build(preset, model, directory):
    if preset in DETECTOR:
        (p1, p2), layout = DetectorLowering(**DETECTOR[preset]).compile(str(model))
        write_program(directory / "p1.anec", p1, "fullsci" if preset == "scrfd" else preset)
        write_program(directory / "p2.anec", p2, "p2")
        layout_text = json.dumps(layout, indent=1) + "\n"
    else:
        compiler = RealRecognizer(prelu="relu", point="native", ones="persist", split="greedy",
                                  limits=MEASURED_LIMITS, stem="fold", tiling="measured",
                                  **RECOGNIZER[preset])
        program, stats, layout = compiler.compile(str(model))
        layout["sha256"] = write_program(directory / "recognizer.anec", program, preset)
        layout["stats"] = stats
        if preset == "glintr100":
            layout["output_name"] = compiler.output_name
            layout_text = json.dumps(layout, indent=2) + "\n"
        else:
            layout["tasks_info"] = [asdict(task) for task in compiler.info]
            layout_text = json.dumps(layout, indent=1)
        np.savez(directory / "projection.npz", matrix=compiler.fc_matrix.astype(np.float32),
                 bias=compiler.fc_bias.astype(np.float32))
    (directory / "layout.json").write_text(layout_text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preset", choices=(*RECOGNIZER, *DETECTOR))
    parser.add_argument("model", type=Path, help="corresponding face model ONNX file")
    parser.add_argument("output", type=Path, help="new package directory")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    kind = "detector" if args.preset in DETECTOR else "recognizer"
    with args.model.open("rb") as f:
        expected = GLINTR100_ONNX if args.preset == "glintr100" else MODEL_SHA[kind]
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            parser.error(f"model does not match the tested {kind} ONNX file")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp) / "package"
        staged.mkdir()
        build(args.preset, args.model, staged)
        staged.rename(args.output)


if __name__ == "__main__":
    main()
