"""
Deep-learning sentiment-analysis pipeline
Based on the ANN/RNN/LSTM/BiLSTM/CNN/Attention-BiLSTM section visible
in the supplied notebook screenshots.

Expected CSV columns: review, sentiment
Run:
    python code2_dl_sentiment.py --data IMDB_Dataset.csv
Optional:
    python code2_dl_sentiment.py --data reviews.csv --review-col text --label-col sentiment

TensorFlow is required for this script.
"""

import argparse
import re
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Input, Embedding, Dense, Dropout, SimpleRNN, LSTM,
    Bidirectional, Conv1D, GlobalMaxPooling1D, Layer
)
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, classification_report
)


SEED = 42
MAX_WORDS = 20000
MAX_LEN = 300
EMBED_DIM = 64
EPOCHS = 5
BATCH_SIZE = 128


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


class AttentionLayer(Layer):
    """Small trainable attention layer over recurrent outputs."""
    def build(self, input_shape):
        self.weight = self.add_weight(
            name="attention_weight", shape=(input_shape[-1], 1),
            initializer="glorot_uniform", trainable=True
        )
        self.bias = self.add_weight(
            name="attention_bias", shape=(input_shape[1], 1),
            initializer="zeros", trainable=True
        )
        super().build(input_shape)

    def call(self, inputs):
        # inputs: (batch, sequence_length, hidden_size)
        logits = tf.matmul(inputs, self.weight) + self.bias
        weights = tf.nn.softmax(tf.tanh(logits), axis=1)
        return tf.reduce_sum(inputs * weights, axis=1)


def load_dataset(path, review_col, label_col):
    df = pd.read_csv(path)
    missing = {review_col, label_col} - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing columns {sorted(missing)}. Available: {list(df.columns)}"
        )
    df = df[[review_col, label_col]].dropna().copy()
    X = df[review_col].map(clean_text)

    def encode(value):
        value = str(value).strip().lower()
        if value in {"positive", "pos", "1", "1.0"}:
            return 1
        if value in {"negative", "neg", "0", "0.0"}:
            return 0
        raise ValueError(f"Unrecognized label {value!r}; use positive/negative or 1/0.")

    y = df[label_col].map(encode).astype("int32")
    return X, y


def build_models(vocab_size, max_len):
    def compile_model(model):
        model.compile(
            optimizer="adam",
            loss="binary_crossentropy",
            metrics=["accuracy"]
        )
        return model

    def base():
        return [
            Input(shape=(max_len,)),
            Embedding(vocab_size, EMBED_DIM, mask_zero=False)
        ]

    models = {}

    models["ANN"] = compile_model(Sequential(
        base() + [
            GlobalMaxPooling1D(), Dense(64, activation="relu"),
            Dropout(0.3), Dense(1, activation="sigmoid")
        ], name="ANN"
    ))

    models["RNN"] = compile_model(Sequential(
        base() + [
            SimpleRNN(64), Dropout(0.3),
            Dense(1, activation="sigmoid")
        ], name="RNN"
    ))

    models["LSTM"] = compile_model(Sequential(
        base() + [
            LSTM(64), Dropout(0.3),
            Dense(1, activation="sigmoid")
        ], name="LSTM"
    ))

    models["BiLSTM"] = compile_model(Sequential(
        base() + [
            Bidirectional(LSTM(64)), Dropout(0.3),
            Dense(1, activation="sigmoid")
        ], name="BiLSTM"
    ))

    models["CNN"] = compile_model(Sequential(
        base() + [
            Conv1D(128, 5, activation="relu"),
            GlobalMaxPooling1D(), Dense(64, activation="relu"),
            Dropout(0.3), Dense(1, activation="sigmoid")
        ], name="CNN"
    ))

    models["Attention-BiLSTM"] = compile_model(Sequential(
        base() + [
            Bidirectional(LSTM(64, return_sequences=True)),
            AttentionLayer(), Dropout(0.3),
            Dense(1, activation="sigmoid")
        ], name="Attention_BiLSTM"
    ))

    return models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to reviews CSV")
    parser.add_argument("--review-col", default="review")
    parser.add_argument("--label-col", default="sentiment")
    parser.add_argument("--output", default="dl_results")
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    output = Path(args.output)
    model_dir = output / "saved_models"
    model_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_dataset(args.data, args.review_col, args.label_col)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )

    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tokenizer.fit_on_texts(X_train)
    X_train_seq = tokenizer.texts_to_sequences(X_train)
    X_test_seq = tokenizer.texts_to_sequences(X_test)
    X_train_pad = pad_sequences(
        X_train_seq, maxlen=MAX_LEN, padding="post", truncating="post"
    )
    X_test_pad = pad_sequences(
        X_test_seq, maxlen=MAX_LEN, padding="post", truncating="post"
    )
    vocab_size = min(MAX_WORDS, len(tokenizer.word_index) + 1)

    # Save tokenizer so the trained models can be reused consistently.
    import pickle
    with open(output / "tokenizer.pkl", "wb") as file:
        pickle.dump(tokenizer, file)

    models = build_models(vocab_size, MAX_LEN)
    rows, histories = [], {}

    for name, model in models.items():
        print(f"\nTraining: {name}")
        early_stop = EarlyStopping(
            monitor="val_loss", patience=2, restore_best_weights=True
        )
        start = time.perf_counter()
        history = model.fit(
            X_train_pad, y_train,
            validation_split=0.10,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=[early_stop],
            verbose=1
        )
        train_seconds = time.perf_counter() - start

        start = time.perf_counter()
        probabilities = model.predict(
            X_test_pad, batch_size=256, verbose=0
        ).ravel()
        infer_seconds = time.perf_counter() - start
        predictions = (probabilities >= 0.5).astype("int32")

        tn, fp, fn, tp = confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).ravel()
        row = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "Specificity": tn / (tn + fp) if (tn + fp) else 0,
            "F1": f1_score(y_test, predictions, zero_division=0),
            "ROC_AUC": roc_auc_score(y_test, probabilities),
            "Training_seconds": train_seconds,
            "Inference_seconds": infer_seconds,
        }
        rows.append(row)
        histories[name] = history.history
        model.save(model_dir / (name.lower().replace("-", "_") + ".keras"))
        print(pd.Series(row).to_string())
        print(classification_report(
            y_test, predictions,
            target_names=["Negative", "Positive"], zero_division=0
        ))

    results = pd.DataFrame(rows).sort_values("Accuracy", ascending=False)
    results.to_csv(output / "dl_metrics.csv", index=False)
    print("\nDeep-learning model comparison:")
    print(results.to_string(index=False))

    results.set_index("Model")[
        ["Accuracy", "Precision", "Recall", "Specificity", "F1", "ROC_AUC"]
    ].plot(kind="bar", figsize=(13, 6), ylim=(0, 1.05))
    plt.title("Deep Learning Sentiment Model Comparison")
    plt.ylabel("Score")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(output / "dl_metrics_comparison.png", dpi=160)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, history in histories.items():
        axes[0].plot(history["val_accuracy"], marker="o", label=name)
        axes[1].plot(history["val_loss"], marker="o", label=name)
    axes[0].set_title("Validation Accuracy per Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[1].set_title("Validation Loss per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output / "dl_training_curves.png", dpi=160)
    plt.close()

    print(f"\nResults and saved models are in: {output.resolve()}")


if __name__ == "__main__":
    main()
