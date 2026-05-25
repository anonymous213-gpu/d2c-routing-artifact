"""
Extract Threads-of-Subtlety RST/discourse motif features for HART TSV files.

This script requires an external DMRST parser and its checkpoint.

Example:
    python scripts/extract_rst_features.py ^
        --dmrst_parser_dir external/DMRST_Parser ^
        --split all

Output:
    data/hart/rst_features/train.npz
    data/hart/rst_features/dev.npz
    data/hart/rst_features/test.npz
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
TOS_DIR = ROOT / "external" / "threads-of-subtlety-main"
if str(TOS_DIR) not in sys.path:
    sys.path.insert(0, str(TOS_DIR))


LABEL_MAP = {"HH": 0, "HA": 1, "AH": 2, "AA": 3}
MOTIF_DIM = (31 + 96 + 80) * 2


def stable_text_hash(text: str) -> str:
    normalized = " ".join(text.split()).lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def read_hart_tsv(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for index, row in enumerate(csv.DictReader(f, delimiter="\t")):
            rows.append(
                {
                    "index": index,
                    "text": row["text"],
                    "label": row["label"].strip().upper(),
                    "text_hash": stable_text_hash(row["text"]),
                }
            )
    return rows


def scene_motif_vector(scene) -> np.ndarray:
    m3_mf = np.asarray(scene.motif_dists["m3"].mf, dtype=np.float32)
    m3_wad = np.asarray(scene.motif_dists["m3"].wad, dtype=np.float32)
    m6_mf = np.asarray(scene.motif_dists["m6"].mf, dtype=np.float32)
    m6_wad = np.asarray(scene.motif_dists["m6"].wad, dtype=np.float32)
    m9_mf = np.asarray(scene.motif_dists["m9"].mf, dtype=np.float32)
    m9_wad = np.asarray(scene.motif_dists["m9"].wad, dtype=np.float32)

    m3 = np.zeros(m3_mf.shape[0] * 2, dtype=np.float32)
    m3[::2] = m3_mf
    m3[1::2] = m3_wad
    m6 = np.zeros(m6_mf.shape[0] * 2, dtype=np.float32)
    m6[::2] = m6_mf
    m6[1::2] = m6_wad
    m9 = np.zeros(m9_mf.shape[0] * 2, dtype=np.float32)
    m9[::2] = m9_mf
    m9[1::2] = m9_wad
    return np.concatenate([m3, m6, m9], axis=0)


def document_motif_vector(document) -> np.ndarray:
    vectors = []
    weights = []
    for scene in document.scene_discourse_trees.values():
        if scene is None or scene.motif_dists is None:
            continue
        vectors.append(scene_motif_vector(scene))
        weights.append(max(1, len(scene.text.split())))
    if not vectors:
        return np.zeros(MOTIF_DIM, dtype=np.float32)
    stacked = np.stack(vectors)
    weights_arr = np.asarray(weights, dtype=np.float32)
    weights_arr = weights_arr / weights_arr.sum()
    return (stacked * weights_arr[:, None]).sum(axis=0).astype(np.float32)


def build_tos_dataset(dmrst_parser_dir: Path, motif_dir: Path, batch_size: int, gpu_id: int | None):
    checkpoint = dmrst_parser_dir / "depth_mode" / "Savings" / "multi_all_checkpoint.torchsave"
    if not dmrst_parser_dir.exists():
        raise FileNotFoundError(f"DMRST parser directory not found: {dmrst_parser_dir}")
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"DMRST parser checkpoint not found: {checkpoint}\n"
            "Download the parser weights following external/threads-of-subtlety-main/README.md "
            "and the DMRST_Parser instructions."
        )
    try:
        from tos.tos_dataset import ToSDataset
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            f"Missing dependency while importing Threads-of-Subtlety code: {exc.name}. "
            "Install external/threads-of-subtlety-main/requirements.txt in the environment "
            "used for RST feature extraction."
        ) from exc
    return ToSDataset(
        dmrst_parser_dir=str(dmrst_parser_dir),
        motif_dir=str(motif_dir),
        batch_size=batch_size,
        gpu_id=gpu_id,
    )


def extract_split(
    tos_dataset,
    data_dir: Path,
    out_dir: Path,
    split: str,
    on_error: str,
    save_every: int,
    resume: bool,
    overwrite: bool,
):
    rows = read_hart_tsv(data_dir / f"{split}.tsv")
    out_path = out_dir / f"{split}.npz"
    partial_path = out_dir / f"{split}.partial.npz"
    meta_path = out_dir / f"{split}_meta.jsonl"

    if out_path.exists() and not overwrite:
        print(f"Skip {split}: {out_path} already exists. Use --overwrite to regenerate.")
        return

    features = np.zeros((len(rows), MOTIF_DIM), dtype=np.float32)
    labels = np.zeros(len(rows), dtype=np.int64)
    success = np.zeros(len(rows), dtype=np.bool_)
    processed = np.zeros(len(rows), dtype=np.bool_)
    meta_mode = "w"

    if resume and partial_path.exists() and not overwrite:
        partial = np.load(partial_path)
        if partial["features"].shape == features.shape:
            features[:] = partial["features"]
            labels[:] = partial["labels"]
            success[:] = partial["success"]
            if "processed" in partial.files:
                processed[:] = partial["processed"]
            else:
                processed[:] = success
            meta_mode = "a"
            print(f"Resume {split}: {int(processed.sum())}/{len(processed)} records already processed.")
        else:
            print(f"Ignore incompatible partial file: {partial_path}")

    def save_partial():
        np.savez_compressed(
            partial_path,
            features=features,
            labels=labels,
            success=success,
            processed=processed,
        )

    with open(meta_path, meta_mode, encoding="utf-8") as meta_f:
        for row in tqdm(rows, desc=f"RST {split}", dynamic_ncols=True):
            idx = row["index"]
            if processed[idx] and not overwrite:
                continue
            labels[idx] = LABEL_MAP[row["label"]]
            try:
                document = tos_dataset.parse_document_discourse(
                    row["text"],
                    source=f"hart_{split}",
                    label=labels[idx].item(),
                    filter_none=False,
                    add_graph=True,
                    add_motif_dists=True,
                )
                features[idx] = document_motif_vector(document)
                success[idx] = True
                error = None
            except Exception as exc:
                if on_error == "raise":
                    raise
                error = repr(exc)
                features[idx] = np.zeros(MOTIF_DIM, dtype=np.float32)
            processed[idx] = True

            meta_f.write(
                json.dumps(
                    {
                        "index": idx,
                        "label": row["label"],
                        "text_hash": row["text_hash"],
                        "success": bool(success[idx]),
                        "error": error,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            if save_every > 0 and int(processed.sum()) % save_every == 0:
                save_partial()

    np.savez_compressed(
        out_path,
        features=features,
        labels=labels,
        success=success,
        processed=processed,
    )
    if partial_path.exists():
        partial_path.unlink()
    print(f"Wrote {out_path}  features={features.shape}  parsed={int(success.sum())}/{len(success)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/hart")
    parser.add_argument("--out_dir", default="data/hart/rst_features")
    parser.add_argument("--dmrst_parser_dir", required=True)
    parser.add_argument("--motif_dir", default="external/threads-of-subtlety-main/data/motifs")
    parser.add_argument("--split", default="all", choices=["train", "dev", "test", "all"])
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--gpu_id", type=int, default=None)
    parser.add_argument("--on_error", choices=["zero", "raise"], default="zero")
    parser.add_argument("--save_every", type=int, default=100)
    parser.add_argument("--no_resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tos_dataset = build_tos_dataset(
        Path(args.dmrst_parser_dir),
        Path(args.motif_dir),
        args.batch_size,
        args.gpu_id,
    )

    splits = ["train", "dev", "test"] if args.split == "all" else [args.split]
    for split in splits:
        extract_split(
            tos_dataset,
            data_dir,
            out_dir,
            split,
            args.on_error,
            args.save_every,
            not args.no_resume,
            args.overwrite,
        )


if __name__ == "__main__":
    main()
