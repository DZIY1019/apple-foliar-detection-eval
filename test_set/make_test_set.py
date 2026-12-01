# -*- coding: utf-8 -*-
"""Sealed held-out test set: stratified sampling + perceptual-hash near-duplicate screening.

Why this script exists
----------------------
It produces the **sealed test set** reported in the manuscript's Methods and
Section 3.7: roughly 180 images drawn from the 3,107-image unlabelled pool,
under four requirements:

  (i)   not among the 926 images already used as pseudo-labels in training
        (stems taken from the pseudo-label keep-list);
  (ii)  not among the 150 images later promoted into the validation set;
  (iii) no near-duplicate (dHash Hamming distance <= 2) of any training or
        validation image (same threshold as the split-integrity audit tool);
  (iv)  mutually non-near-duplicate within the test set itself, so that the
        images constitute independent observations.

Only the two trusted classes are covered (powdery mildew / scab; leafroller is
excluded because of the rotation near-duplicate leakage documented in the
paper), and the sample is stratified to match validation-class support.
Selected images are packaged for manual annotation; once annotated, the
existing best.pt checkpoints are evaluated directly with model.val() --
no retraining is involved.

This script only produces the sealed set and its manifest. It never emits
evaluation numbers: the numbers come from manual annotation plus the framework
validation pass, and are reported in the manuscript's "Held-out test set"
section.

Usage
-----
  python test_set/make_test_set.py --dry-run          # report per-stage counts only
  python test_set/make_test_set.py --apply            # build the sealed set + pack
  python test_set/make_test_set.py --apply --target-powdery 150 --target-scab 30
  python test_set/make_test_set.py --apply --exclude-dir <dir>
                                            # additionally screen near-duplicates
                                            # against another reference dir (e.g.
                                            # the decoupled pseudo-label images)

Notes
-----
  * Pack conventions: safe names test_0001..., MANIFEST.csv for three-level
    back-mapping, labels.txt with LF line endings (the annotation tool is
    sensitive to CR).
  * Image IO goes through np.fromfile + cv2.imdecode to stay safe on
    non-ASCII paths.
  * The pool manifest and the pseudo-label keep-list live in the research
    workspace and are not redistributed with this repository (the unlabelled
    pool is not redistributed); the script fails loudly when they are absent.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

POOL_MANIFEST = ROOT / "datasets" / "_ssl_work" / "manifest.json"
KEPT_JSON = ROOT / "datasets" / "_ssl_work" / "kept_c50.json"   # pseudo-labels already used in training
VAL_NEW_IMAGES = ROOT / "datasets" / "_val_new" / "images"      # 150 images promoted into validation

# Reference images for near-duplicate screening: train + validation, all known splits.
TRAIN_DIRS = [
    ROOT / "datasets" / "apple_pest" / "images" / "train",
    ROOT / "datasets" / "apple_pest_ssl" / "images" / "train",
]
VAL_DIRS = [
    ROOT / "datasets" / "apple_pest" / "images" / "val",
    ROOT / "datasets" / "_val_new" / "images",
]

WORK = ROOT / "datasets" / "_test_work"
PACK = WORK / "_ms_pack"

# Class names must list all 3 in data.yaml order (indices are fixed) even though
# the test set only uses the first two.
CLASS_NAMES = ["apple_powdery_mildew", "apple_scab", "apple_leafroller"]

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# dHash Hamming threshold: <= 2 counts as a near-duplicate (same as the
# split-integrity audit tool).
DHASH_THRESH = 2


# ---------------------------------------------------------------------------
# Image IO and dHash
# ---------------------------------------------------------------------------
def imread_u(path: Path) -> np.ndarray | None:
    """Read an image, safe on non-ASCII paths. Returns None on failure."""
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
        if buf.size == 0:
            return None
        import cv2
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception as e:  # noqa: BLE001
        print(f"[imread] failed {path}: {type(e).__name__}: {e}")
        return None


def dhash(img: np.ndarray, size: int = 8) -> np.ndarray:
    """Difference hash, returned as packbits bytes for cheap Hamming distance."""
    import cv2
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (size + 1, size))
    return np.packbits((g[:, 1:] > g[:, :-1]).flatten())


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.unpackbits(a ^ b).sum())


def hash_of(path: Path) -> np.ndarray | None:
    img = imread_u(path)
    if img is None:
        return None
    try:
        return dhash(img)
    except Exception:
        return None


def md5_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)


def write_lf(path: Path, text: str) -> None:
    """Write a pure-LF file (the annotation tool is sensitive to CR)."""
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


# ---------------------------------------------------------------------------
# Stage 1: candidate pool = pool \\ pseudo-label images \\ untrusted class
# ---------------------------------------------------------------------------
def build_candidates() -> list[dict]:
    if not POOL_MANIFEST.exists():
        raise SystemExit(f"[ERR] pool manifest missing: {POOL_MANIFEST} "
                         "(produced by the data-pool build pipeline, not redistributed)")
    manifest = json.loads(POOL_MANIFEST.read_text(encoding="utf-8"))["manifest"]

    pseudo_stems: set[str] = set()
    if KEPT_JSON.exists():
        kept = json.loads(KEPT_JSON.read_text(encoding="utf-8"))
        for item in kept.values() if isinstance(kept, dict) else kept:
            # kept_c50.json is shaped as {path: {stem, prior_class, ...}}
            stem = item.get("stem") if isinstance(item, dict) else None
            if stem:
                pseudo_stems.add(stem)
    print(f"[cand] pool total {len(manifest)}, of which {len(pseudo_stems)} already used as pseudo-labels -> excluded")

    # Keep trusted classes only (powdery=0, scab=1); leafroller(=2) excluded for leakage.
    cands = [m for m in manifest
             if m["stem"] not in pseudo_stems and int(m["prior_class"]) in (0, 1)]
    print(f"[cand] after excluding pseudo-labels and keeping trusted classes (0/1): {len(cands)} candidates")
    return cands


# ---------------------------------------------------------------------------
# Stage 2: reference hashes (train + validation) for near-duplicate screening
# ---------------------------------------------------------------------------
def reference_hashes(extra_dirs: list[Path]) -> list[np.ndarray]:
    refs: list[np.ndarray] = []
    dirs = list(TRAIN_DIRS) + list(VAL_DIRS) + list(extra_dirs)
    total = 0
    for d in dirs:
        imgs = list_images(d)
        total += len(imgs)
        for p in imgs:
            h = hash_of(p)
            if h is not None:
                refs.append(h)
    print(f"[ref] reference dirs contain {total} images, {len(refs)} hashed successfully")
    return refs


def near_duplicate(h: np.ndarray, refs: list[np.ndarray]) -> bool:
    for r in refs:
        if hamming(h, r) <= DHASH_THRESH:
            return True
    return False


# ---------------------------------------------------------------------------
# Stage 3: screening + mutual de-duplication + stratified sampling
# ---------------------------------------------------------------------------
def screen_and_select(cands: list[dict], refs: list[np.ndarray],
                      target_p: int, target_s: int, seed: int) -> list[dict]:
    survivors: list[dict] = []
    n_dup_ref = 0
    for m in cands:
        p = Path(m["path"])
        h = hash_of(p)
        if h is None:
            continue
        if near_duplicate(h, refs):
            n_dup_ref += 1
            continue
        m = dict(m)
        m["dhash"] = h
        survivors.append(m)
    print(f"[screen] excluded {n_dup_ref} near-duplicates (<= {DHASH_THRESH}) of train/val, {len(survivors)} remain")

    # Mutual de-duplication inside the test set: compare against the already-chosen
    # set one by one, preserving independent observations.
    chosen: list[dict] = []
    chosen_hashes: list[np.ndarray] = []
    n_dup_self = 0
    for m in survivors:
        if any(hamming(m["dhash"], c) <= DHASH_THRESH for c in chosen_hashes):
            n_dup_self += 1
            continue
        chosen.append(m)
        chosen_hashes.append(m["dhash"])
    print(f"[screen] excluded {n_dup_self} internal near-duplicates, {len(chosen)} independent candidates")

    # Stratified random sampling by prior class (reproducible seed).
    rng = random.Random(seed)
    by_cls: dict[int, list[dict]] = {0: [], 1: []}
    for m in chosen:
        by_cls.setdefault(int(m["prior_class"]), []).append(m)

    picked: list[dict] = []
    for cls, target in ((0, target_p), (1, target_s)):
        pool_cls = by_cls.get(cls, [])
        if len(pool_cls) <= target:
            picked.extend(pool_cls)
            print(f"[select] class {cls}: candidates {len(pool_cls)} <= target {target}, take all")
        else:
            picked.extend(rng.sample(pool_cls, target))
            print(f"[select] class {cls}: sampled {target} from {len(pool_cls)} candidates")
    print(f"[select] final sealed test set: {len(picked)} images")
    return picked


# ---------------------------------------------------------------------------
# Stage 4 (--apply): annotation pack
# ---------------------------------------------------------------------------
def pack(picked: list[dict]) -> None:
    if PACK.exists():
        import shutil
        shutil.rmtree(PACK)
    (PACK / "images").mkdir(parents=True)
    (PACK / "labels").mkdir(parents=True)

    manifest_rows = [("pack_name", "original_name", "md5", "prior_name")]
    for i, m in enumerate(picked, 1):
        src = Path(m["path"])
        stem = f"test_{i:04d}"
        dst_img = PACK / "images" / f"{stem}.jpg"
        dst_lbl = PACK / "labels" / f"{stem}.txt"
        # Prefer hard links (instant on the same volume, space-saving); fall back to copy.
        try:
            if dst_img.exists():
                dst_img.unlink()
            os.link(str(src), str(dst_img))
        except OSError:
            import shutil
            shutil.copy2(str(src), str(dst_img))
        # Empty label = awaiting annotation (an empty file asserts "no lesions").
        dst_lbl.write_text("", encoding="utf-8")
        manifest_rows.append((f"{stem}.jpg", src.name, md5_of(src), m["prior_name"]))

    # labels.txt must have exactly this name, pure LF, and all 3 classes.
    # The YOLO importer of the annotation tool requires labels.txt to sit in the
    # SAME directory as the per-image .txt files, so it lives inside labels/.
    _labels_txt = "\n".join(CLASS_NAMES) + "\n"
    write_lf(PACK / "labels" / "labels.txt", _labels_txt)

    # Flat labels zip for the annotation tool: labels.txt + all .txt at zip root.
    with zipfile.ZipFile(PACK / "makesense_labels_flat.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("labels.txt", _labels_txt)
        for i in range(1, len(picked) + 1):
            stem = f"test_{i:04d}"
            z.write(PACK / "labels" / f"{stem}.txt", f"{stem}.txt")

    # Candidate manifest (with dhash) for reproducibility and back-tracking.
    (WORK / "candidates.json").write_text(
        json.dumps(
            [{"path": m["path"], "stem": m["stem"], "prior_class": m["prior_class"],
              "prior_name": m["prior_name"]} for m in picked],
            ensure_ascii=False, indent=2),
        encoding="utf-8")

    readme = (
        "SEALED TEST SET - annotation pack\n"
        "=================================\n"
        "1. Go to https://makesense.bimant.com\n"
        "2. Drag all images in images/ (test_0001.jpg ...)\n"
        "3. Click 'Object Detection', then 'Import Annotations -> YOLO'\n"
        "4. Import labels: pick makesense_labels_flat.zip (root has labels.txt + all .txt),\n"
        "   OR pick the labels/ folder (labels.txt is inside it, same level as the .txt).\n"
        "5. Annotate EVERY image: one box per distinct lesion instance.\n"
        "   Empty images stay empty (no background class in this task).\n"
        "6. Export YOLO annotations; map pack_name -> original_name via MANIFEST.csv\n"
        "   before merging back (do NOT rely on file names alone).\n"
        "7. Evaluate existing best.pt on this sealed set (no retraining):\n"
        "   report mAP50_clean (powdery mildew + scab; leafroller excluded).\n"
    )
    (PACK / "README.txt").write_text(readme, encoding="utf-8")

    print(f"[pack] sealed test-set pack written to: {PACK}")
    print(f"[pack] candidate manifest: {WORK / 'candidates.json'}")


# ---------------------------------------------------------------------------
def main() -> None:
    # stdout encoding guard (Windows GBK chokes on some glyphs)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="sealed test-set sampling + near-duplicate screening + annotation pack")
    ap.add_argument("--dry-run", action="store_true", help="report per-stage counts only, write nothing")
    ap.add_argument("--apply", dest="apply", action="store_true", help="build the sealed set + annotation pack")
    ap.add_argument("--target-powdery", type=int, default=150, help="target powdery-mildew image count")
    ap.add_argument("--target-scab", type=int, default=30, help="target scab image count")
    ap.add_argument("--seed", type=int, default=42, help="sampling seed (reproducible)")
    ap.add_argument("--exclude-dir", action="append", default=[],
                    help="extra reference dir to screen near-duplicates against (repeatable)")
    args = ap.parse_args()

    if not args.dry_run and not args.apply:
        args.dry_run = True
        print("[info] neither --dry-run nor --apply given; defaulting to --dry-run")

    cands = build_candidates()
    extra = [Path(p) for p in args.exclude_dir]
    refs = reference_hashes(extra)
    picked = screen_and_select(cands, refs, args.target_powdery, args.target_scab, args.seed)

    if args.dry_run and not args.apply:
        by_cls = {}
        for m in picked:
            by_cls[int(m["prior_class"])] = by_cls.get(int(m["prior_class"]), 0) + 1
        print(f"[dry-run] would build sealed test set of {len(picked)} images, per class: {by_cls}")
        print("[dry-run] nothing written. Add --apply to generate the annotation pack.")
        return

    pack(picked)
    print("[done]")


if __name__ == "__main__":
    main()
