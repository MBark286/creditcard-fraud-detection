"""
Smart synthetic fraud transaction generator.

Generates transactions whose V1-V28 features are sampled per column from
their real per-class mean/standard deviation, measured on the training
data (artifacts/creditcard.csv) - not a shared standard normal, and not
hand-picked values for a handful of columns.
"""


import numpy as np
import pandas as pd

from src.core import logger

# Per-V-column mean and standard deviation, measured separately for the
# fraud and non-fraud classes on the real training data. Ordered V1..V28.
# A shared N(0, 1) for every column is wrong in two ways a prior version
# of this generator got wrong: non-fraud standard deviations alone range
# from 0.33 (V28) to 1.93 (V1), since PCA components' variances decrease
# by construction; and fraud/non-fraud means diverge by real, varying
# amounts across most columns, not just a hand-picked few - one previous
# hand-picked "fraud indicator" (V13, mean -4.0) was checked against this
# data and found to carry no separation at all (real fraud mean -0.11,
# non-fraud 0.0002, Mann-Whitney AUC 0.475), while several columns not
# previously singled out (V3, V7, V17 among them) separate as strongly as
# the ones that were.
_NORMAL_MEAN = [
    0.0083, -0.0063, 0.0122, -0.0079, 0.0055, 0.0024, 0.0096, -0.0010,
    0.0045, 0.0098, -0.0066, 0.0108, 0.0002, 0.0121, 0.0002, 0.0072,
    0.0115, 0.0039, -0.0012, -0.0006, -0.0012, -0.0000, 0.0001, 0.0002,
    -0.0001, -0.0001, -0.0003, -0.0001,
]
_NORMAL_STD = [
    1.9298, 1.6361, 1.4594, 1.3993, 1.3570, 1.3299, 1.1788, 1.1613,
    1.0894, 1.0442, 1.0031, 0.9459, 0.9951, 0.8970, 0.9151, 0.8448,
    0.7495, 0.8249, 0.8117, 0.7694, 0.7167, 0.7237, 0.6215, 0.6058,
    0.5207, 0.4822, 0.3998, 0.3296,
]
_FRAUD_MEAN = [
    -4.7719, 3.6238, -7.0333, 4.5420, -3.1512, -1.3977, -5.5687, 0.5706,
    -2.5811, -5.6769, 3.8002, -6.2594, -0.1093, -6.9717, -0.0929, -4.1399,
    -6.6658, -2.2463, 0.6807, 0.3723, 0.7136, 0.0140, -0.0403, -0.1051,
    0.0414, 0.0516, 0.1706, 0.0757,
]
_FRAUD_STD = [
    6.7837, 4.2912, 7.1109, 2.8733, 5.3725, 1.8581, 7.2068, 6.7978,
    2.5009, 4.8973, 2.6786, 4.6545, 1.1045, 4.2789, 1.0499, 3.8650,
    6.9706, 2.8994, 1.5399, 1.3466, 3.8693, 1.4946, 1.5796, 0.5156,
    0.7972, 0.4717, 1.3768, 0.5473,
]


class SmartSyntheticGenerator:
    """
    Generate synthetic credit card transactions shaped by the real data's
    per-class statistics.

    Each of V1-V28 is sampled independently from its own measured
    per-class mean/standard deviation (see _NORMAL_MEAN/_FRAUD_MEAN
    above) - there's no joint/covariance structure between them like
    real transactions have, and Amount is drawn from a simplified
    distribution shape (below), not the real one. Predictions on this
    data demonstrate that the API and model pipeline work end to end;
    they say nothing about the model's real-world accuracy, which is
    only measured on the actual Kaggle test split (see
    artifacts/metrics.json).

    That independence has a measurable cost, not just a theoretical one:
    a real fraud row has several columns extreme AT ONCE (correlated),
    which is a large part of what makes the model confident on it.
    Sampling each column independently from the same real per-class
    marginals loses that joint structure, so a generated fraud row
    rarely lines up on every signal at once the way a real one does.
    Measured on 20,000 freshly generated rows at a 10% fraud rate
    (committed artifacts, real threshold): the production model flags
    41.9% of the generated fraud rows, well below its 71.6% recall on
    the real test split. An earlier version of this generator reported
    91.9% here by hand-picking four columns' fraud means to be more
    extreme than their real values (V14 at -10 against a real -6.97,
    for instance) - closer to the real numbers made the generator more
    honest and, as a side effect, made its fraud rows harder for the
    model to catch.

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

    @staticmethod
    def fraud_count(n_samples: int, fraud_rate: float) -> int:
        """
        Number of fraud rows for a request. Rounded, not truncated: with
        int(), float error turns e.g. 100 * 0.29 = 28.999... into 28.
        """
        return round(n_samples * fraud_rate)

    def generate_normal(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Generate legitimate (non-fraudulent) transactions.

        - V1-V28: each column independently normal, at its own measured
          non-fraud mean/std (_NORMAL_MEAN/_NORMAL_STD above) - not a
          shared standard normal.
        - Amount: Exponential distribution (most transactions < $200)

        Args:
            n: Number of normal transactions to generate

        Returns:
            Tuple of (features, labels):
                - features: (n, 29) array with V1-V28 + Amount
                - labels: (n,) array of zeros (Class=0)
        """
        V = self.rng.normal(_NORMAL_MEAN, _NORMAL_STD, (n, 28))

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

        - V1-V28: each column independently normal, at its own measured
          fraud-class mean/std (_FRAUD_MEAN/_FRAUD_STD above), which
          already carries the real per-column separation from the
          non-fraud class - no column needs a hand-picked override.
        - Amount: Bimodal (30% very small <$20, 70% large $50-$2000)

        Args:
            n: Number of fraudulent transactions to generate

        Returns:
            Tuple of (features, labels):
                - features: (n, 29) array with V1-V28 + Amount
                - labels: (n,) array of ones (Class=1)
        """
        V = self.rng.normal(_FRAUD_MEAN, _FRAUD_STD, (n, 28))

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

        n_fraud = self.fraud_count(n_samples, fraud_rate)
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

        n_fraud = self.fraud_count(n_samples, fraud_rate)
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
