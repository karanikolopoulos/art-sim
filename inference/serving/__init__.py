from pathlib import Path

# the file MLflow logs as the model's code
MODEL_CODE = Path(__file__).with_name("pyfunc.py")
