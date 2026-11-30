"""Cross-module defaults that must not drift between API, engine and UI.

``DEFAULT_INFERENCE_CONFIDENCE`` is the score threshold used when a model has
no data-backed recommendation.  The model card compares a recommended
threshold against this number, so the API form defaults, the ONNX engine
default and the comparison baseline all read it from here.
"""

DEFAULT_INFERENCE_CONFIDENCE = 0.25
