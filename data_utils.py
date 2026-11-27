from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load_image_paths(data_dir, image_size=(64, 64)):
    """
    Supports LeapGestRecog layout:
      data_dir/
        00/01_palm/*.png
        00/02_l/*.png
        01/01_palm/*.png
        ...

    The gesture folder (the image's parent directory) becomes its label.
    Also works when class folders directly contain images.
    """
    root = Path(data_dir).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {root}\n"
            "Pass the directory containing the subject folders (00, 01, ...)."
        )

    paths, labels = [], []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            # In LeapGestRecog, the immediate parent is the gesture class.
            label = path.parent.name
            paths.append(str(path))
            labels.append(label)

    if not paths:
        raise ValueError(f"No image files found under {root}")

    class_names = sorted(set(labels))
    if len(class_names) < 2:
        raise ValueError(
            f"Found only {len(class_names)} class. Expected gesture class "
            "directories such as 01_palm, 02_l, etc."
        )

    counts = {name: labels.count(name) for name in class_names}
    too_small = {name: n for name, n in counts.items() if n < 3}
    if too_small:
        raise ValueError(
            "Each gesture class needs at least 3 images for train/validation/"
            f"test splitting. Small classes: {too_small}"
        )

    return np.asarray(paths), np.asarray(labels), class_names


def make_splits(paths, labels, test_size=0.20, val_size=0.10, seed=42):
    """Create stratified train/validation/test splits (default 72/8/20)."""
    if test_size <= 0 or val_size <= 0 or test_size + val_size >= 1:
        raise ValueError("test_size and val_size must be positive and sum to less than 1")
    x_train, x_temp, y_train, y_temp = train_test_split(
        paths, labels, test_size=test_size + val_size,
        random_state=seed, stratify=labels
    )
    test_fraction_of_temp = test_size / (test_size + val_size)
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=test_fraction_of_temp,
        random_state=seed, stratify=y_temp
    )
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


def build_dataset(paths, labels, class_to_index, image_size=(64, 64),
                  batch_size=32, training=False, seed=42):
    import tensorflow as tf

    numeric_labels = np.asarray([class_to_index[x] for x in labels], dtype=np.int32)
    ds = tf.data.Dataset.from_tensor_slices((paths, numeric_labels))

    def load(path, label):
        image_bytes = tf.io.read_file(path)
        image = tf.io.decode_image(image_bytes, channels=1, expand_animations=False)
        image.set_shape([None, None, 1])
        image = tf.image.resize(image, image_size)
        image = tf.cast(image, tf.float32) / 255.0
        return image, label

    if training:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds
