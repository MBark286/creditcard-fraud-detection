"""
Export the fitted scaler + XGBoost model as one fused ONNX graph.

Why one graph and not two artifacts: if Amount-scaling stayed in Python
outside the graph, a parity check would only exercise half the inference
path, and production could silently diverge from what was tested. One
artifact = one self-contained pipeline — see README's "Model artifact &
runtime parity" section.
"""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import onnx
import onnxmltools
import onnxruntime
import skl2onnx
import sklearn
import xgboost
from onnxmltools.convert.xgboost.operator_converters.XGBoost import convert_xgboost
from skl2onnx import convert_sklearn, update_registered_converter
from skl2onnx.common.data_types import FloatTensorType
from skl2onnx.common.shape_calculator import calculate_linear_classifier_output_shapes
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

TARGET_OPSET = {"": 17, "ai.onnx.ml": 3}


def export_onnx(
    scaler,
    model: XGBClassifier,
    feature_names: list[str],
    threshold: float,
    onnx_path: Path,
    meta_path: Path,
) -> None:
    """
    Convert the fitted scaler + model into one ONNX graph and write it,
    plus a model_meta.json sidecar recording export provenance (a sha256
    of the graph, library versions, when it was trained) and the
    threshold/feature order at export time. The serving side does not
    read this file - ModelState (src/api/dependencies.py) loads
    feature_names.json and metrics.json instead. model_meta.json is read
    by tests/test_onnx_parity.py, to check the graph's declared input
    order against what training actually produced.

    Args:
        scaler: Fitted ColumnTransformer (from create_features_pipeline)
        model: Fitted XGBClassifier
        feature_names: Input column names, in the order the scaler expects
        threshold: Decision threshold (from find_optimal_threshold)
        onnx_path: Where to write the .onnx file
        meta_path: Where to write the metadata JSON
    """
    # The XGBoost -> ONNX converter isn't registered with skl2onnx by
    # default; onnxmltools ships it, but it has to be wired in explicitly.
    update_registered_converter(
        XGBClassifier,
        "XGBoostXGBClassifier",
        calculate_linear_classifier_output_shapes,
        convert_xgboost,
        options={"nocl": [True, False], "zipmap": [True, False, "columns"]},
    )

    pipeline = Pipeline([("scale", scaler), ("clf", model)])

    # One named tensor per feature, not a single [N, len(features)] tensor:
    # the scaler's ColumnTransformer selects "Amount" by column name, and
    # skl2onnx needs a matching named input to resolve that at conversion
    # time — a single anonymous tensor input fails with "unable to find
    # column name 'Amount'".
    initial_types = [(name, FloatTensorType([None, 1])) for name in feature_names]

    onnx_model = convert_sklearn(
        pipeline,
        initial_types=initial_types,
        options={id(model): {"zipmap": False}},
        target_opset=TARGET_OPSET,
    )

    onnx_bytes = onnx_model.SerializeToString()
    onnx_path.write_bytes(onnx_bytes)

    metadata = {
        "onnx_sha256": hashlib.sha256(onnx_bytes).hexdigest(),
        "trained_at": datetime.now(UTC).isoformat(),
        "threshold": threshold,
        "feature_names": feature_names,
        "target_opset": TARGET_OPSET,
        "library_versions": {
            "onnx": onnx.__version__,
            "onnxruntime": onnxruntime.__version__,
            "onnxmltools": onnxmltools.__version__,
            "skl2onnx": skl2onnx.__version__,
            "xgboost": xgboost.__version__,
            "scikit-learn": sklearn.__version__,
        },
    }
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
