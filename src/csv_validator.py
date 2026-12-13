
from pathlib import Path

import numpy as np
import pandas as pd


class GeneExpressionValidator:

    def __init__(self, metadata_path):
        import json

        with open(metadata_path, "r", encoding="utf-8") as file:
            metadata = json.load(file)

        self.expected_features = metadata["feature_names"]

    def validate(self, csv_path):

        csv_path = Path(csv_path)

        if not csv_path.is_file():
            raise ValueError("The selected CSV file does not exist.")

        # Read the uploaded CSV
        df = pd.read_csv(csv_path)

        if df.empty:
            raise ValueError("The CSV file contains no samples.")

        # Some research CSV files include sample IDs.
        # These are not used as gene-expression features.
        optional_id_columns = ["sample_id", "sample_ID", "Unnamed: 0"]

        df = df.drop(
            columns=[
                col for col in optional_id_columns
                if col in df.columns
                and col not in self.expected_features
            ],
            errors="ignore"
        )

        # Check for duplicate column names
        if df.columns.duplicated().any():
            raise ValueError("Duplicate gene columns were found.")

        expected = set(self.expected_features)
        actual = set(df.columns)

        missing = sorted(expected - actual)
        extra = sorted(actual - expected)

        if missing:
            raise ValueError(
                f"Missing {len(missing)} required gene features.\n"
                f"Examples: {missing[:5]}"
            )

        if extra:
            raise ValueError(
                f"Found {len(extra)} unexpected columns.\n"
                f"Examples: {extra[:5]}"
            )

        # Restore exact feature order used in training
        df = df[self.expected_features]

        # Ensure all gene values are numeric
        try:
            df = df.apply(pd.to_numeric, errors="raise")
        except (ValueError, TypeError):
            raise ValueError(
                "Some gene-expression values are not numeric."
            )

        if df.isna().any().any():
            raise ValueError(
                "The CSV contains missing gene-expression values."
            )

        if not np.isfinite(df.to_numpy()).all():
            raise ValueError(
                "The CSV contains infinite or invalid numeric values."
            )

        return df
