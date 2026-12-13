
from pathlib import Path

from csv_validator import GeneExpressionValidator

BASE_DIR = Path(__file__).resolve().parent.parent

metadata_path = BASE_DIR / "models" / "model_metadata.json"
dataset_path = BASE_DIR / "dataset" / "data.csv"

validator = GeneExpressionValidator(metadata_path)

try:
    validated_data = validator.validate(dataset_path)

    print("CSV VALIDATION SUCCESSFUL")
    print("Number of samples:", validated_data.shape[0])
    print("Number of gene features:", validated_data.shape[1])
    print("Data is ready for model classification.")

except Exception as error:
    print("VALIDATION FAILED")
    print(error)
