"""End-to-end reproducible runner for all research phases (Phase 1 -> Phase 6)."""

from __future__ import annotations

import argparse

from src.preprocessing.download_dataset import download_netflix_archive
from src.preprocessing.prepare_netflix import run_preprocessing
from src.training.run_phase2_baselines import run_phase2
from src.training.run_phase3_deep_graph import run_deep_and_graph
from src.training.run_phase3_mf_temporal import run_phase3_and_4
from src.training.run_phase4b_refinement import run_refinement
from src.training.run_phase5_6_ensemble_eval import run_phase5_and_6


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Netflix Prize RMSE Research Pipeline")
    parser.add_argument(
        "--phases",
        nargs="+",
        default=["1", "2", "3_mf", "3_dl", "5_6"],
        choices=["1", "2", "3_mf", "3_dl", "5_6"],
        help="Phases to run sequentially.",
    )
    args = parser.parse_args()

    if "1" in args.phases:
        download_netflix_archive()
        run_preprocessing()
    if "2" in args.phases:
        run_phase2()
    if "3_mf" in args.phases:
        run_phase3_and_4()
    if "3_dl" in args.phases:
        run_deep_and_graph()
        run_refinement()
    if "5_6" in args.phases:
        run_phase5_and_6()


if __name__ == "__main__":
    main()
