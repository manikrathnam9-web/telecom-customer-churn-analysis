from __future__ import annotations

import argparse
import logging
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import uvicorn  # noqa: E402
from telecom_churn.config import MODELS_DIR  # noqa: E402
from telecom_churn.pipeline import run_pipeline  # noqa: E402
from webapp import app  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(message)s")
LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the telecom churn pipeline and dashboard.")
    parser.add_argument(
        "--train",
        action="store_true",
        help="Force retraining even if a saved model already exists.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port for the dashboard web server.",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open the dashboard in a browser tab.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    model_path = MODELS_DIR / "best_churn_model.joblib"

    if args.train or not model_path.exists():
        LOGGER.info("Running the telecom churn pipeline...")
        run_pipeline(ROOT)
    else:
        LOGGER.info("Using existing trained model at %s", model_path)

    url = f"http://127.0.0.1:{args.port}"
    LOGGER.info("Starting dashboard at %s", url)
    if not args.no_browser:
        webbrowser.open_new_tab(url)
    uvicorn.run(app, host="127.0.0.1", port=args.port)
