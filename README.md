# Hand Gesture Recognition Using Stochastic Pooling

A Python/TensorFlow implementation of a CNN-based hand gesture classifier. It compares conventional **Max Pooling** with **Stochastic Pooling** on the LeapGestRecog hand-gesture image dataset.

## What it does

- Classifies the 10 gesture categories in LeapGestRecog.
- Loads grayscale images and resizes them to 64 × 64 pixels.
- Uses stratified training, validation, and test splits.
- Trains either Max Pooling, Stochastic Pooling, or both models.
- Saves trained models, training curves, confusion matrices, and evaluation metrics.
- Predicts the gesture in a new image.

> This is a modern, reproducible implementation of the project described in the accompanying report. Its architecture and results may differ from the historical implementation in that report. Do not claim the report's accuracy numbers for a new run unless you reproduce them experimentally.

## Dataset

Download the **LeapGestRecog** dataset from:
https://www.kaggle.com/datasets/gti-upm/leapgestrecog

Extract it so the directory structure resembles:

```text
leapGestRecog/
├── 00/
│   ├── 01_palm/
│   │   ├── frame_...
│   ├── 02_l/
│   ├── 03_fist/
│   └── ...
├── 01/
│   ├── 01_palm/
│   └── ...
└── ...
```

The loader searches recursively. It uses each image's immediate parent folder as its class label. Pass the directory that contains the subject folders (`00`, `01`, etc.), not an individual gesture folder.

The dataset is not included in this repository. Follow the dataset's license and terms when downloading or redistributing it.

## Requirements

Recommended environment: Python 3.10 or 3.11.

Create and activate a virtual environment:

```bash
python -m venv .venv
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

TensorFlow installation can vary by operating system and hardware. If the pinned TensorFlow version is unavailable for your environment, install a compatible TensorFlow release and test the project before committing environment changes.

## Train

Train and compare both pooling methods:

```bash
python train.py --data_dir ./leapGestRecog --pooling both --epochs 10 --batch_size 32
```

Train only Max Pooling:

```bash
python train.py --data_dir ./leapGestRecog --pooling max
```

Train only Stochastic Pooling:

```bash
python train.py --data_dir ./leapGestRecog --pooling stochastic
```

Optional arguments:

- `--epochs`: number of training epochs (default: 10)
- `--batch_size`: batch size (default: 32)
- `--seed`: random seed (default: 42)
- `--output_dir`: output directory (default: `outputs`)

The script creates stratified 70% training, 10% validation, and 20% test splits by default. This is intentionally explicit and differs from the inconsistent split percentages stated in parts of the original report.

## Predict a gesture

After training, use the saved model and class mapping:

```bash
python predict.py \
  --image path/to/hand_image.png \
  --model outputs/max_pooling_model.keras \
  --classes outputs/class_names.json
```

For the stochastic model, replace the model path with `outputs/stochastic_pooling_model.keras`.

## Output files

```text
outputs/
├── max_pooling_model.keras
├── stochastic_pooling_model.keras
├── max_metrics.json
├── stochastic_metrics.json
├── comparison.json
├── class_names.json
├── max_training_curves.png
├── stochastic_training_curves.png
├── max_confusion_matrix.png
└── stochastic_confusion_matrix.png
```

Only files for the selected pooling experiment(s) are generated.

## How stochastic pooling works

For each pooling window, the non-negative activations are normalized into probabilities. During training, one activation is sampled according to those probabilities. During inference, the layer returns the probability-weighted expected activation. The custom layer is implemented in `stochastic_pooling.py`.

## Important notes

- The code expects gesture labels to be the immediate parent directory names. Inspect the extracted dataset layout if the loader reports unexpected classes.
- The stochastic pooling layer is designed for non-negative feature maps; the CNN uses ReLU before pooling.
- Results depend on the dataset split, hardware, TensorFlow version, and training configuration. Run the experiments before reporting accuracy.
- The included dataset is not owned or redistributed by this repository.
