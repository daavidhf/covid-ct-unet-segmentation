"""Train the network and evaluate it on slices it has not seen.

    python src/train.py --data-dir data/covid19-ct-scans --split patient --fold 0
"""

import argparse
import json
from pathlib import Path

import keras
import numpy as np

from data import IMG_SIZE, load_dataset
from metrics import metrics_by_patient, segmentation_metrics
from model import get_model
from splits import patient_split, slice_split

SEED = 18


class SliceSequence(keras.utils.PyDataset):
    """Batches of CT slices scaled to [0, 1] and their infection masks."""

    def __init__(self, images, masks, indices, batch_size, **kwargs):
        super().__init__(**kwargs)
        self.images = images
        self.masks = masks
        self.indices = indices
        self.batch_size = batch_size

    def __len__(self):
        return int(np.ceil(len(self.indices) / self.batch_size))

    def __getitem__(self, batch):
        chosen = self.indices[batch * self.batch_size:(batch + 1) * self.batch_size]
        return self.images[chosen].astype("float32") / 255, self.masks[chosen]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", required=True, help="folder that contains metadata.csv")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--split", choices=["patient", "slice"], default="patient")
    parser.add_argument("--fold", type=int, default=0, help="test fold of the patient split")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def main():
    args = parse_args()
    keras.utils.set_random_seed(SEED)

    images, masks, patients = load_dataset(args.data_dir)
    if args.split == "patient":
        split = patient_split(patients, args.fold, args.n_folds, SEED)
        # Mix the patients within each batch
        split["train"] = np.random.RandomState(SEED).permutation(split["train"])
        evaluated_on, run_name = "test", f"patient_fold{args.fold}"
    else:
        split = slice_split(len(images), seed=SEED)
        evaluated_on, run_name = "val", "slice"

    for name, indices in split.items():
        print(f"{name}: {len(indices)} slices, {len(np.unique(patients[indices]))} patients")

    run_dir = Path(args.output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = str(run_dir / "model.keras")

    model = get_model(IMG_SIZE, num_classes=2, n_channels=1)
    model.compile(optimizer="rmsprop", loss="sparse_categorical_crossentropy")
    history = model.fit(
        SliceSequence(images, masks, split["train"], args.batch_size),
        validation_data=SliceSequence(images, masks, split["val"], args.batch_size),
        epochs=args.epochs,
        callbacks=[keras.callbacks.ModelCheckpoint(checkpoint, monitor="val_loss", save_best_only=True)],
    )

    # Evaluate the checkpoint with the lowest validation loss, not the last epoch
    model = keras.models.load_model(checkpoint)
    indices = split[evaluated_on]
    probabilities = model.predict(SliceSequence(images, masks, indices, args.batch_size))
    predicted = np.argmax(probabilities, axis=-1)[..., np.newaxis]

    results = {
        "split": args.split,
        "evaluated_on": evaluated_on,
        "best_epoch": int(np.argmin(history.history["val_loss"])) + 1,
        "patients": {name: sorted(set(patients[i].tolist())) for name, i in split.items()},
        "overall": segmentation_metrics(masks[indices], predicted),
    }
    if args.split == "patient":
        results["by_patient"] = metrics_by_patient(masks[indices], predicted, patients[indices])

    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results["overall"], indent=2))


if __name__ == "__main__":
    main()
