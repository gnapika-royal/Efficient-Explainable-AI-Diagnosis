from pathlib import Path
from functools import lru_cache
from PIL import Image
import base64
from io import BytesIO

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "final_federated_model.keras"
)


@lru_cache(maxsize=1)
def load_trained_model():
    import tensorflow as tf

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model is not available yet.")

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


def predict(image):
    import tensorflow as tf
    import numpy as np

    model = load_trained_model()

    image = image.convert("RGB")

    image_array = tf.image.resize(
        np.asarray(image), (224, 224)
    ) / 255.0

    batch = tf.expand_dims(image_array, axis=0)

    grad_model = tf.keras.Model(
        inputs=model.inputs[0],
        outputs=[
            model.get_layer("gradcam_conv").output,
            model.outputs[0]
        ]
    )

    with tf.GradientTape() as tape:
        features, prediction = grad_model(
            batch, training=False
        )

        probability = float(prediction[0, 0])

        if probability >= 0.5:
            label = "PNEUMONIA"
            score = prediction[0, 0]
        else:
            label = "NORMAL"
            score = 1 - prediction[0, 0]

    result = {
        "label": label,
        "confidence": max(probability, 1 - probability)
    }

    gradients = tape.gradient(score, features)

    if gradients is None:
        return result

    weights = tf.reduce_mean(gradients, axis=(1, 2))

    heatmap = tf.reduce_sum(
        features[0] * weights[0], axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = tf.math.divide_no_nan(
        heatmap, tf.reduce_max(heatmap)
    )

    heatmap = tf.image.resize(
        heatmap[..., None], (224, 224)
    ).numpy()

    if heatmap.max() == 0:
        return result

    alpha = heatmap * 0.5

    overlay = (
        image_array.numpy() * (1 - alpha)
        + np.array([1, 0, 0]) * alpha
    )

    output = Image.fromarray(
        (np.clip(overlay, 0, 1) * 255).astype(np.uint8)
    )

    buffer = BytesIO()
    output.save(buffer, format="PNG")

    result["explanation_image"] = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    return result