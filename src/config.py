"""Central configuration for the corrected pneumonia baseline."""

from pathlib import Path

# =========================================================
# PROJECT PATHS
# =========================================================

DRIVE_ROOT = Path("/content/drive/MyDrive")

PROJECT_ROOT = DRIVE_ROOT / "pneumonia_corrected_baseline"

DATASET_ROOT = (
    DRIVE_ROOT
    / "medical_xray_project"
    / "data"
    / "chest_xray"
)

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

CORRECTED_ROOT = (
    EXPERIMENTS_DIR
    / "pneumonia_corrected_grouped_baseline"
)

MANIFESTS_DIR = CORRECTED_ROOT / "manifests"
REPORTS_DIR = CORRECTED_ROOT / "reports"

CHECKPOINTS_DIR = CORRECTED_ROOT / "checkpoints"
TRAINING_LOGS_DIR = CORRECTED_ROOT / "training_logs"

VALIDATION_OUTPUTS_DIR = CORRECTED_ROOT / "validation_outputs"
TEST_OUTPUTS_DIR = CORRECTED_ROOT / "test_outputs"

NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
SRC_DIR = PROJECT_ROOT / "src"

FINAL_MANIFEST_PATH = (
    MANIFESTS_DIR / "corrected_split_manifest.csv"
)

# =========================================================
# DATA CONFIGURATION
# =========================================================

CLASS_TO_IDX = {
    "NORMAL": 0,
    "PNEUMONIA": 1,
}

IDX_TO_CLASS = {
    value: key for key, value in CLASS_TO_IDX.items()
}

NUM_CLASSES = len(CLASS_TO_IDX)

# =========================================================
# PATH VALIDATION
# =========================================================

def validate_paths():
    """Verify that the required project and dataset paths exist."""

    required_paths = {
        "Project root": PROJECT_ROOT,
        "Dataset root": DATASET_ROOT,
        "Corrected experiment": CORRECTED_ROOT,
        "Final manifest": FINAL_MANIFEST_PATH,
    }

    missing = [
        name for name, path in required_paths.items()
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            f"Required paths are missing: {missing}"
        )

    return True
