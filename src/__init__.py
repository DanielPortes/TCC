import os

JOBLIB_TEMP_DIR = os.getenv("JOBLIB_TEMP_FOLDER")
if not JOBLIB_TEMP_DIR:
    JOBLIB_TEMP_DIR = "/tmp/joblib"
    os.makedirs(JOBLIB_TEMP_DIR, exist_ok=True)
    os.environ["JOBLIB_TEMP_FOLDER"] = JOBLIB_TEMP_DIR
