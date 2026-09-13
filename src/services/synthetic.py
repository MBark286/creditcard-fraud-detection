"""
Smart synthetic fraud transaction generator.

Generates realistic fraud patterns based on XGBoost feature importance analysis.
"""


import numpy as np
import pandas as pd

from src.core import logger


class SmartSyntheticGenerator:
    """
    Generate synthetic credit card transactions with realistic fraud patterns.

    This generator creates transactions matching real-world fraud patterns
    discovered through XGBoost feature importance analysis:
    - V14: Strong negative values (critical fraud indicator)
    - V12: Negative values (secondary indicator)
    - V4: Positive values
    - Amount: Bimodal distribution (very small OR very large)

    Caveat: each feature is sampled independently (its own marginal
    distribution) — there's no joint/covariance structure between V1-V28
    like real transactions have. Predictions on this data demonstrate that
    the API and model pipeline work end to end; they say nothing about the
    model's real-world accuracy, which is only measured on the actual
    Kaggle test split (see artifacts/metrics.json).

    Attributes:
        random_state: Random seed for reproducibility
        rng: NumPy random generator instance
    """

    def __init__(self, random_state: int = 42):
        """
        Initialize synthetic data generator.

        Args:
            random_state: Random seed for reproducible generation
        """
        self.rng = np.random.RandomState(random_state)
        logger.debug(f"Initialized SyntheticGenerator with seed {random_state}")

    def generate_normal(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Generate legitimate (non-fraudulent) transactions.

        Normal transactions follow standard distributions:
        - V1-V28: Standard normal (PCA components)
        - Amount: Exponential distribution (most transactions < $200)

        Args:
            n: Number of normal transactions to generate

        Returns:
            Tuple of (features, labels):
                - features: (n, 29) array with V1-V28 + Amount
                - labels: (n,) array of zeros (Class=0)
        """
        # V1-V28: PCA features from original dataset (standard normal)
        V = self.rng.normal(0, 1.0, (n, 28))

        # Amount: Most transactions are small (<$200), exponential distribution
        Amount = np.abs(self.rng.exponential(50, n))
        Amount = np.minimum(Amount, 1000)  # Cap at $1000

        # Combine features
        X = np.hstack([V, Amount.reshape(-1, 1)])
        y = np.zeros(n)  # Class = 0 (legitimate)

        return X, y

    def generate_fraud(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Generate fraudulent transactions with realistic patterns.

        Fraud patterns are based on XGBoost feature importance:
        - V14 (index 13): Very negative (mean=-10, critical indicator)
        - V12 (index 11): Negative (mean=-8)
        - V4 (index 3): Positive (mean=6)
        - V10 (index 9): Negative (mean=-5)
        - V13 (index 12): Negative (mean=-4)
        - Amount: Bimodal (30% very small <$20, 70% large $50-$2000)

        Args:
            n: Number of fraudulent transactions to generate

        Returns:
            Tuple of (features, labels):
                - features: (n, 29) array with V1-V28 + Amount
                - labels: (n,) array of ones (Class=1)
        """
        # Base PCA features
        V = self.rng.normal(0, 1.0, (n, 28))

        # Apply fraud patterns (discovered via XGBoost feature importance)
        V[:, 13] = self.rng.normal(-10.0, 3.0, n)  # V14: Critical fraud indicator
        V[:, 11] = self.rng.normal(-8.0, 2.5, n)  # V12: Secondary indicator
        V[:, 3] = self.rng.normal(6.0, 2.0, n)  # V4: Positive correlation
        V[:, 9] = self.rng.normal(-5.0, 2.0, n)  # V10: Negative correlation
        V[:, 12] = self.rng.normal(-4.0, 1.5, n)  # V13: Negative correlation

        # Amount: Bimodal distribution (small OR large, not medium)
        Amount = np.zeros(n)
        small_pct = 0.3  # 30% very small transactions
        small_idx = self.rng.choice(n, size=int(n * small_pct), replace=False)
        Amount[small_idx] = self.rng.uniform(0.01, 20, len(small_idx))  # $0.01-$20

        large_idx = np.setdiff1d(np.arange(n), small_idx)
        Amount[large_idx] = self.rng.uniform(50, 2000, len(large_idx))  # $50-$2000

        # Combine features
        X = np.hstack([V, Amount.reshape(-1, 1)])
        y = np.ones(n)  # Class = 1 (fraud)

        return X, y

    def _generate_raw(
        self,
        n_samples: int,
        fraud_rate: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Internal helper: generate features and labels as numpy arrays.

        Args:
            n_samples: total number of transactions
            fraud_rate: fraction of fraudulent transactions (0.0 - 1.0)

        Returns:
            Tuple (X, y) with features and labels shuffled together

        Raises:
            ValueError: if fraud_rate or n_samples are out of range
        """
        if not 0 <= fraud_rate <= 1:
            raise ValueError(f"fraud_rate must be in [0, 1], got {fraud_rate}")
        if n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}")

        n_fraud = int(n_samples * fraud_rate)
        n_normal = n_samples - n_fraud

        X_normal, y_normal = self.generate_normal(n_normal)
        X_fraud, y_fraud = self.generate_fraud(n_fraud)

        # Shuffle X and y together using the same index to keep labels aligned
        X = np.vstack([X_normal, X_fraud])
        y = np.hstack([y_normal, y_fraud])
        idx = self.rng.permutation(len(X))
        X = X[idx]
        y = y[idx]

        return X, y

    def generate(
        self,
        n_samples: int = 5000,
        fraud_rate: float = 0.1,
    ) -> pd.DataFrame:
        """
        Generate synthetic dataset without labels (for batch prediction use case).

        Args:
            n_samples: total number of transactions to generate
            fraud_rate: fraction of fraudulent transactions (0.0 - 1.0)

        Returns:
            DataFrame with columns V1-V28 + Amount (no Class column)
        """
        logger.info(f"Generating {n_samples} transactions (fraud_rate={fraud_rate:.1%})")

        X, _ = self._generate_raw(n_samples, fraud_rate)

        cols = [f"V{i}" for i in range(1, 29)] + ["Amount"]
        df = pd.DataFrame(X, columns=cols)

        n_fraud = int(n_samples * fraud_rate)
        logger.success(f"Generated {len(df)} transactions "
                       f"(fraud: {n_fraud}, normal: {n_samples - n_fraud})")
        return df

    def generate_with_labels(
        self,
        n_samples: int = 5000,
        fraud_rate: float = 0.1,
    ) -> pd.DataFrame:
        """
        Generate synthetic dataset with Class labels (for training/testing).

        Args:
            n_samples: total number of transactions
            fraud_rate: fraction of fraudulent transactions

        Returns:
            DataFrame with columns V1-V28, Amount, Class
        """
        logger.info(f"Generating {n_samples} labeled transactions (fraud_rate={fraud_rate:.1%})")

        X, y = self._generate_raw(n_samples, fraud_rate)

        cols = [f"V{i}" for i in range(1, 29)] + ["Amount"]
        df = pd.DataFrame(X, columns=cols)
        df["Class"] = y.astype(int)

        return df
