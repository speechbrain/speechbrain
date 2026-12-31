import csv
import json

import numpy as np
import pytest
import soundfile as sf

from recipes.UrbanSound8k.urbansound8k_prepare import prepare_urban_sound_8k


def test_urbansound8k_manifest_rows(tmp_path):
    audio_dir = tmp_path / "audio"
    metadata_dir = tmp_path / "metadata"
    metadata_dir.mkdir()
    samples = [
        (1, 801, 8000, 1, 3, "dog_bark"),
        (9, 2001, 16000, 2, 4, "drilling"),
        (10, 3001, 22050, 1, 5, "engine_idling"),
    ]
    rows = []
    for fold, frames, sample_rate, channels, class_id, label in samples:
        fold_dir = audio_dir / f"fold{fold}"
        fold_dir.mkdir(parents=True)
        name = f"sample{fold}.wav"
        sf.write(fold_dir / name, np.zeros((frames, channels)), sample_rate)
        rows.append(
            dict(
                ID=f"sample{fold}",
                slice_file_name=name,
                fold=fold,
                classID=class_id,
                class_string=label,
                salience=2,
            )
        )
    with (metadata_dir / "UrbanSound8k_speechbrain.csv").open(
        "w", newline="", encoding="utf-8"
    ) as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    manifests = [
        tmp_path / f"{split}.json" for split in ("train", "valid", "test")
    ]
    prepare_urban_sound_8k(
        str(tmp_path),
        str(audio_dir),
        *(str(path) for path in manifests),
        train_fold_nums=[1],
        valid_fold_nums=[9],
        test_fold_nums=[10],
        skip_manifest_creation=False,
    )

    for path, (fold, frames, sample_rate, _, class_id, label) in zip(
        manifests, samples
    ):
        result = json.loads(path.read_text(encoding="utf-8"))
        assert result == {
            f"sample{fold}": {
                "wav": f"sample{fold}.wav",
                "classID": class_id,
                "class_string": label,
                "salience": 2,
                "fold": str(fold),
                "duration": pytest.approx(frames / sample_rate),
            }
        }
