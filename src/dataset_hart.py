"""
HART dataset loader.

Expected TSV format (tab-separated, with header):
    text    label
where label is one of: HH, HA, AH, AA

Four-way type taxonomy (content_source × language_source):
    type0: human content  + human expression   -> HH
    type1: human content  + machine expression -> HA
    type2: machine content + human expression  -> AH
    type3: machine content + machine expression-> AA

The `task` argument controls which binary split is produced.
Positive class (label=1) is always the "AI-involved" side, matching HART's detection framing:
    l1  — any AI involvement:    type1+type2+type3=1  vs type0=0
    l2  — AI-generated content:  type2+type3=1        vs type0+type1=0
    l3  — fully AI-generated:    type3=1              vs type0+type1+type2=0
"""

import csv
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

# Raw label string → integer index
RAW_LABEL_MAP = {"HH": 0, "HA": 1, "AH": 2, "AA": 3}

# Binary mappings for each task: raw_index → binary_label (1=AI-involved, 0=human)
TASK_MAPS = {
    "l1": {0: 0, 1: 1, 2: 1, 3: 1},  # type1+type2+type3 vs type0 (any AI involvement)
    "l2": {0: 0, 1: 0, 2: 1, 3: 1},  # type2+type3 vs type0+type1 (AI-generated content)
    "l3": {0: 0, 1: 0, 2: 0, 3: 1},  # type3 vs type0+type1+type2 (fully AI-generated)
}


class HARTDataset(Dataset):
    """Loads a HART TSV split and returns tokenized binary-classification examples."""

    def __init__(
        self,
        filepath: str,
        tokenizer: PreTrainedTokenizerBase,
        task: str,
        max_length: int = 512,
        return_text: bool = False,
        rst_features_path: str | Path | None = None,
        content_feature_specs: Sequence[tuple[str | Path, str]] | None = None,
        expression_feature_specs: Sequence[tuple[str | Path, str]] | None = None,
        content_bucket_specs: Sequence[tuple[str | Path, str]] | None = None,
        expression_bucket_specs: Sequence[tuple[str | Path, str]] | None = None,
        content_text_path: str | Path | None = None,
        content_text_column: str = "content_text",
        content_text_max_length: int | None = None,
    ):
        assert task in TASK_MAPS, f"task must be one of {list(TASK_MAPS)}, got {task!r}"
        self.task = task
        self.binary_map = TASK_MAPS[task]
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.return_text = return_text
        self.content_text_max_length = content_text_max_length or max_length
        self.content_texts = self._load_content_texts(content_text_path, content_text_column)
        self.rst_features = self._load_rst_features(rst_features_path)
        self.content_features = self._load_feature_specs(content_feature_specs, "content")
        self.expression_features = self._load_feature_specs(expression_feature_specs, "expression")
        self.content_bucket_ids = self._load_bucket_specs(content_bucket_specs, "content")
        self.expression_bucket_ids = self._load_bucket_specs(expression_bucket_specs, "expression")
        self.examples: List[Tuple[str, int, int]] = []
        self._load(filepath)
        if self.rst_features is not None and len(self.rst_features) != len(self.examples):
            raise ValueError(
                f"RST feature row count mismatch for {filepath}: "
                f"{len(self.rst_features)} features vs {len(self.examples)} examples"
            )
        self._validate_feature_rows(filepath, "content", self.content_features)
        self._validate_feature_rows(filepath, "expression", self.expression_features)
        self._validate_feature_rows(filepath, "content bucket", self.content_bucket_ids)
        self._validate_feature_rows(filepath, "expression bucket", self.expression_bucket_ids)
        if self.content_texts is not None and len(self.content_texts) != len(self.examples):
            raise ValueError(
                f"content text row count mismatch for {filepath}: "
                f"{len(self.content_texts)} texts vs {len(self.examples)} examples"
            )

    def _load_content_texts(self, content_text_path: str | Path | None, column: str) -> list[str] | None:
        if content_text_path is None:
            return None
        path = Path(content_text_path)
        if not path.exists():
            raise FileNotFoundError(f"Content text file not found: {path}")
        texts: list[str] = []
        with open(path, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            if column not in (reader.fieldnames or []):
                raise KeyError(f"{path} has no content text column {column!r}")
            for row in reader:
                texts.append(row[column].strip())
        return texts

    def _load_rst_features(self, rst_features_path: str | Path | None):
        if rst_features_path is None:
            return None
        path = Path(rst_features_path)
        if not path.exists():
            raise FileNotFoundError(f"RST feature file not found: {path}")
        data = np.load(path, allow_pickle=False)
        if "features" not in data:
            raise KeyError(f"RST feature file must contain a 'features' array: {path}")
        features = data["features"].astype(np.float32)
        if features.ndim != 2:
            raise ValueError(f"RST features must be a 2D array, got shape {features.shape}")
        return features

    def _load_feature_specs(
        self,
        feature_specs: Sequence[tuple[str | Path, str]] | None,
        feature_name: str,
    ):
        if not feature_specs:
            return None
        arrays = []
        for feature_path, key in feature_specs:
            path = Path(feature_path)
            if not path.exists():
                raise FileNotFoundError(f"{feature_name} feature file not found: {path}")
            data = np.load(path, allow_pickle=False)
            if key not in data:
                raise KeyError(f"{feature_name} feature file {path} has no array named {key!r}")
            values = data[key].astype(np.float32)
            if values.ndim != 2:
                raise ValueError(
                    f"{feature_name} features must be a 2D array, got shape {values.shape}"
                )
            arrays.append(values)
        return arrays[0] if len(arrays) == 1 else np.concatenate(arrays, axis=1)

    def _load_bucket_specs(
        self,
        bucket_specs: Sequence[tuple[str | Path, str]] | None,
        feature_name: str,
    ):
        if not bucket_specs:
            return None
        arrays = []
        for feature_path, key in bucket_specs:
            path = Path(feature_path)
            if not path.exists():
                raise FileNotFoundError(f"{feature_name} bucket feature file not found: {path}")
            data = np.load(path, allow_pickle=False)
            if key not in data:
                raise KeyError(f"{feature_name} bucket file {path} has no array named {key!r}")
            values = data[key].astype(np.int64)
            if values.ndim != 2:
                raise ValueError(
                    f"{feature_name} bucket ids must be a 2D array, got shape {values.shape}"
                )
            arrays.append(values)
        return arrays[0] if len(arrays) == 1 else np.concatenate(arrays, axis=1)

    def _validate_feature_rows(self, filepath: str, feature_name: str, features):
        if features is None:
            return
        if len(features) != len(self.examples):
            raise ValueError(
                f"{feature_name} feature row count mismatch for {filepath}: "
                f"{len(features)} features vs {len(self.examples)} examples"
            )

    @property
    def content_feature_dim(self) -> int:
        return 0 if self.content_features is None else int(self.content_features.shape[1])

    @property
    def expression_feature_dim(self) -> int:
        return 0 if self.expression_features is None else int(self.expression_features.shape[1])

    @property
    def content_bucket_feature_dim(self) -> int:
        return 0 if self.content_bucket_ids is None else int(self.content_bucket_ids.shape[1])

    @property
    def expression_bucket_feature_dim(self) -> int:
        return 0 if self.expression_bucket_ids is None else int(self.expression_bucket_ids.shape[1])

    def _load(self, filepath: str):
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(
                f"Data file not found: {filepath}\n"
                "Please place your HART TSV files under data/hart/ "
                "or update data_dir in the config."
            )
        with open(path, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                text = row["text"].strip()
                raw_label = row["label"].strip().upper()
                if raw_label not in RAW_LABEL_MAP:
                    continue  # skip malformed rows
                raw_label_id = RAW_LABEL_MAP[raw_label]
                binary_label = self.binary_map[raw_label_id]
                self.examples.append((text, binary_label, raw_label_id))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        text, label, raw_label = self.examples[idx]
        enc = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        content_enc = None
        if self.content_texts is not None:
            content_enc = self.tokenizer(
                self.content_texts[idx],
                max_length=self.content_text_max_length,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
            )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
            "raw_label": torch.tensor(raw_label, dtype=torch.long),
            **(
                {
                    "content_input_ids": content_enc["input_ids"].squeeze(0),
                    "content_attention_mask": content_enc["attention_mask"].squeeze(0),
                }
                if content_enc is not None
                else {}
            ),
            **(
                {"rst_features": torch.tensor(self.rst_features[idx], dtype=torch.float)}
                if self.rst_features is not None
                else {}
            ),
            **(
                {"content_features": torch.tensor(self.content_features[idx], dtype=torch.float)}
                if self.content_features is not None
                else {}
            ),
            **(
                {"expression_features": torch.tensor(self.expression_features[idx], dtype=torch.float)}
                if self.expression_features is not None
                else {}
            ),
            **(
                {"content_bucket_ids": torch.tensor(self.content_bucket_ids[idx], dtype=torch.long)}
                if self.content_bucket_ids is not None
                else {}
            ),
            **(
                {"expression_bucket_ids": torch.tensor(self.expression_bucket_ids[idx], dtype=torch.long)}
                if self.expression_bucket_ids is not None
                else {}
            ),
            **({"text": text} if self.return_text else {}),
        }
