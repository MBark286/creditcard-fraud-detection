"""
Feature engineering for fraud detection.
"""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

from src.core import logger


def create_features_pipeline() -> ColumnTransformer:
    """
    Create the feature scaling transformer.

    Scales the 'Amount' column and passes the rest through unchanged.
    V1-V28 are already PCA components from the source dataset, so no
    further dimensionality reduction is applied here.

    Fit this on the training split only, then reuse it (`.transform()`)
    on validation/test/inference data. SMOTE oversampling is applied
    separately, after scaling and only on the training split — it must
    never touch validation, test, or inference data.

    Returns:
        Unfitted ColumnTransformer.
    """
    logger.info("Creating feature scaling transformer")

    transformer = ColumnTransformer(
        [("amount", StandardScaler(), ["Amount"])],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )

    return transformer
