"""End-to-end smoke test: train one epoch on a tiny generated COCO dataset, then run inference.

    python tests/smoke_test.py <path/to/SemanticSegmentation-Libtorch> <work_dir>

Only needs the Python standard library. Images are written as binary PPM,
which OpenCV reads without extra codecs.
"""
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

WIDTH, HEIGHT = 160, 120
CATEGORIES = [{"id": 17, "name": "cat", "supercategory": "animal"},
              {"id": 18, "name": "dog", "supercategory": "animal"}]


def write_ppm(path: Path, boxes) -> None:
    pixels = bytearray(b"\x20\x20\x20" * (WIDTH * HEIGHT))
    for (x, y, w, h), color in boxes:
        for row in range(y, y + h):
            start = (row * WIDTH + x) * 3
            pixels[start:start + w * 3] = bytes(color) * w
    path.write_bytes(b"P6\n%d %d\n255\n" % (WIDTH, HEIGHT) + bytes(pixels))


def uncompressed_rle(x, y, w, h):
    """COCO RLE is column-major and starts with the number of background pixels."""
    counts, run, current = [], 0, 0
    for col in range(WIDTH):
        for row in range(HEIGHT):
            value = int(x <= col < x + w and y <= row < y + h)
            if value != current:
                counts.append(run)
                run, current = 0, value
            run += 1
    counts.append(run)
    return {"size": [HEIGHT, WIDTH], "counts": counts}


def make_split(root: Path, split: str, count: int, rng: random.Random) -> None:
    image_dir = root / f"{split}2017"
    image_dir.mkdir(parents=True)
    images, annotations = [], []

    for image_id in range(1, count + 1):
        boxes = []
        for category, color, x0 in ((17, (220, 40, 40), 5), (18, (40, 40, 220), 85)):
            w, h = rng.randint(40, 60), rng.randint(40, 60)
            x, y = x0 + rng.randint(0, 10), rng.randint(5, 50)
            boxes.append(((x, y, w, h), color))

            # Exercise both segmentation encodings: polygons and (crowd) RLE.
            crowd = image_id % 3 == 0 and category == 18
            segmentation = uncompressed_rle(x, y, w, h) if crowd else [[x, y, x + w, y, x + w, y + h, x, y + h]]
            annotations.append({
                "id": len(annotations) + 1, "image_id": image_id, "category_id": category,
                "segmentation": segmentation, "area": w * h, "bbox": [x, y, w, h], "iscrowd": int(crowd),
            })

        name = f"{image_id:012d}.ppm"
        write_ppm(image_dir / name, boxes)
        images.append({"id": image_id, "width": WIDTH, "height": HEIGHT, "file_name": name})

    annotation_dir = root / "annotations"
    annotation_dir.mkdir(exist_ok=True)
    (annotation_dir / f"instances_{split}2017.json").write_text(
        json.dumps({"images": images, "annotations": annotations, "categories": CATEGORIES}))


def run(*command) -> str:
    print("$", " ".join(map(str, command)), flush=True)
    result = subprocess.run(list(map(str, command)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(result.stdout, flush=True)
    if result.returncode != 0:
        sys.exit(f"command failed with exit code {result.returncode}")
    return result.stdout


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    binary, work = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()

    shutil.rmtree(work, ignore_errors=True)
    data = work / "coco"
    rng = random.Random(0)
    make_split(data, "train", 5, rng)  # odd on purpose: the incomplete last batch must be dropped
    make_split(data, "val", 2, rng)

    common = ["--cpu", "--backbone=resnet50", "--categories=17,18"]
    log = run(binary, "train", data, *common, "--epochs=1", "--batch-size=2", "--workers=2", f"--output={work / 'out'}")
    assert "train images: 5  val images: 2  classes: 3" in log, "unexpected dataset size"
    assert "iter: 2/2" in log, "training loop did not finish"
    assert "mean IoU" in log, "evaluation did not run"

    model = work / "out" / "model_final.pt"
    assert model.is_file(), "model_final.pt was not written"

    result = work / "result.png"
    run(binary, "inference", data / "val2017" / "000000000001.ppm", model, *common, f"--output={result}")
    assert result.is_file() and result.stat().st_size > 0, "inference result was not written"

    print("smoke test passed")


if __name__ == "__main__":
    main()
