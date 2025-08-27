import os, datetime, glob, csv
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix
from mage_ai.data_preparation.decorators import data_loader, transformer, data_exporter
import mlflow
import mlflow.tensorflow
from mlflow.tracking import MlflowClient

IMG_SIZE = 224
SEQ_LEN = 16
STRIDE = 8
KEEP_EVERY_N = 1
BATCH_SIZE = 32
INIT_LR = 3e-4
EPOCHS = 15
FREEZE_AT_START = True
LABEL2ID = {'awake': 0, 'drowsy': 1, 'yawning': 2}
LOG_DIR = f"runs/{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"

keras.mixed_precision.set_global_policy('mixed_float16')

@data_loader
def load_dataset_paths(config: dict, *args, **kwargs):
    return config['train_dir'], config['val_dir'], config['test_dir']

def collect_example_paths(split_dir):
    examples = []
    video_dirs = sorted(glob.glob(os.path.join(split_dir, '*')))
    for vd in video_dirs:
        frame_paths = sorted(glob.glob(os.path.join(vd, '*.jpg')))[::KEEP_EVERY_N]
        label_path  = os.path.join(vd.replace('frames', 'labels.csv'))
        examples.append((frame_paths, label_path))
    return examples

def read_labels_csv(csv_path):
    with open(csv_path, newline='') as f:
        reader = csv.reader(f)
        labels = [LABEL2ID[row[1]] for row in reader]
    return np.array(labels[::KEEP_EVERY_N], dtype=np.int32)

def sequence_generator(examples, seq_len=SEQ_LEN, stride=STRIDE):
    for frame_paths, label_csv in examples:
        labels = read_labels_csv(label_csv)
        assert len(frame_paths) == len(labels), "Frames & labels length mismatch"
        for start in range(0, len(frame_paths) - seq_len + 1, stride):
            end = start + seq_len
            yield frame_paths[start:end], labels[start:end]

def load_and_preprocess(path):
    img = tf.io.read_file(path)
    img = tf.io.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    img = tf.image.convert_image_dtype(img, tf.float32)
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_brightness(img, max_delta=0.15)
    return img

def build_tf_dataset(examples, batch_size=BATCH_SIZE, seq_len=SEQ_LEN, label_reduction='majority'):
    def gen():
        yield from sequence_generator(examples, seq_len, STRIDE)

    ds = tf.data.Dataset.from_generator(gen,
                                        output_types=(tf.string, tf.int32),
                                        output_shapes=((seq_len,), (seq_len,)))

    def _paths_to_images(seq_paths, seq_labels):
        imgs = tf.map_fn(load_and_preprocess, seq_paths, fn_output_signature=tf.float32)
        if label_reduction == 'majority':
            lbl = tf.cast(tf.math.round(tf.reduce_mean(tf.cast(seq_labels, tf.float32))), tf.int32)
        elif label_reduction == 'last':
            lbl = seq_labels[-1]
        elif label_reduction == 'any_drowsy':
            lbl = tf.where(tf.reduce_any(tf.equal(seq_labels, LABEL2ID['drowsy'])),
                           LABEL2ID['drowsy'], LABEL2ID['awake'])
        else:
            raise ValueError("Unknown label_reduction mode")
        return imgs, lbl

    AUTOTUNE = tf.data.AUTOTUNE
    return (ds.shuffle(2048)
             .map(_paths_to_images, num_parallel_calls=AUTOTUNE)
             .batch(batch_size, drop_remainder=True)
             .prefetch(AUTOTUNE))

def build_model(seq_len=SEQ_LEN, img_size=IMG_SIZE, freeze=FREEZE_AT_START):
    backbone = keras.applications.EfficientNetB0(
        include_top=False, weights='imagenet', pooling='avg',
        input_shape=(img_size, img_size, 3))
    if freeze:
        backbone.trainable = False

    frame_input = layers.Input(shape=(seq_len, img_size, img_size, 3), name='frames')
    x = layers.TimeDistributed(backbone)(frame_input)
    x = layers.TimeDistributed(layers.Dropout(0.2))(x)
    x = layers.LSTM(128, dropout=0.3, return_sequences=False)(x)
    out = layers.Dense(len(LABEL2ID), dtype='float32', activation='softmax')(x)
    return keras.Model(frame_input, out, name='cnn_lstm_drowsiness')

def focal_loss(gamma=2., alpha=0.25):
    def fl(y_true, y_pred):
        y_true = tf.one_hot(tf.cast(y_true, tf.int32), depth=len(LABEL2ID))
        pt = tf.reduce_sum(y_true * y_pred, axis=-1) + 1e-7
        return tf.reduce_mean(-alpha * tf.pow(1. - pt, gamma) * tf.math.log(pt))
    return fl

@transformer
def train_model(input_paths: tuple, *args, **kwargs):
    train_examples = collect_example_paths(input_paths[0])
    val_examples   = collect_example_paths(input_paths[1])
    test_examples  = collect_example_paths(input_paths[2])

    train_ds = build_tf_dataset(train_examples)
    val_ds   = build_tf_dataset(val_examples)
    test_ds  = build_tf_dataset(test_examples, batch_size=1)

    model = build_model()
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=INIT_LR),
        loss=focal_loss(),
        metrics=[keras.metrics.SparseCategoricalAccuracy(name='acc')]
    )

    callbacks = [
        keras.callbacks.EarlyStopping(monitor='val_acc', patience=3, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor='val_acc', factor=0.5, patience=2)
    ]

    mlflow.tensorflow.autolog()  # Auto log metrics
    with mlflow.start_run() as run:
        model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)

        y_true, y_pred = [], []
        for batch, lbl in test_ds:
            y_true.append(lbl.numpy()[0])
            y_pred.append(np.argmax(model.predict(batch), axis=1)[0])

        report = classification_report(y_true, y_pred, target_names=LABEL2ID.keys(), output_dict=True)
        conf_matrix = confusion_matrix(y_true, y_pred)

        mlflow.log_metric("test_accuracy", report['accuracy'])
        mlflow.log_dict(report, "classification_report.json")
        mlflow.log_dict({"confusion_matrix": conf_matrix.tolist()}, "confusion_matrix.json")

        mlflow.tensorflow.log_model(model, artifact_path="drowsiness_model")
        run_id = run.info.run_id

        client = MlflowClient()
        model_uri = f"runs:/{run_id}/drowsiness_model"
        client.create_registered_model("DrowsinessDetection")
        mv = client.create_model_version(name="DrowsinessDetection", source=model_uri, run_id=run_id)

    return {
        "run_id": run_id,
        "metrics": report,
        "confusion_matrix": conf_matrix.tolist(),
        "model_uri": model_uri
    }

@data_exporter
def export_model_summary(result: dict, *args, **kwargs):
    print("MLflow Run ID:", result['run_id'])
    print("Model URI:", result['model_uri'])
    print("Test Accuracy:", result['metrics']['accuracy'])
    return result
