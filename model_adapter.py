import base64
import importlib
import math
import os
from collections.abc import Mapping


class ModelUnavailable(RuntimeError):
    """Raised when no trained-model provider has been configured."""


def predict_image(image):
    """Run a configured provider and validate its public response."""
    module_name = os.environ.get("PNEUMONIA_MODEL_MODULE", "").strip()
    if not module_name:
        raise ModelUnavailable(
            "No trained model is configured. Set PNEUMONIA_MODEL_MODULE "
            "to a Python module that implements the documented provider contract."
        )

    provider_module = importlib.import_module(module_name)
    provider = getattr(provider_module, "predict", None)
    if not callable(provider):
        raise ValueError(
            "The configured model module must expose a callable predict(image)."
        )

    result = provider(image)
    if not isinstance(result, Mapping):
        raise ValueError("The model provider must return a dictionary.")

    label = result.get("label")
    if not isinstance(label, str) or not label.strip() or len(label) > 100:
        raise ValueError("The model provider must return a non-empty label.")

    response = {"label": label.strip()}
    if "confidence" in result:
        confidence = result["confidence"]
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not math.isfinite(confidence)
            or not 0 <= confidence <= 1
        ):
            raise ValueError("Model confidence must be a finite number from 0 to 1.")
        response["confidence"] = float(confidence)

    if "explanation_image" in result:
        explanation = result["explanation_image"]
        if not isinstance(explanation, str):
            raise ValueError("The explanation image must be base64-encoded PNG data.")
        try:
            decoded_explanation = base64.b64decode(explanation, validate=True)
        except (ValueError, base64.binascii.Error) as error:
            raise ValueError(
                "The explanation image must be base64-encoded PNG data."
            ) from error
        if (
            len(decoded_explanation) > 5 * 1024 * 1024
            or not decoded_explanation.startswith(b"\x89PNG\r\n\x1a\n")
        ):
            raise ValueError("The explanation image must be a PNG no larger than 5 MB.")
        response["explanation_image"] = explanation

    return response
