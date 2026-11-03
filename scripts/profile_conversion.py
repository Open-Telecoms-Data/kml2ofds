#!/usr/bin/env python3
"""
Run cProfile on run_pipeline for one KML file.

Usage (from repo root):
  uv run python scripts/profile_conversion.py
  uv run python scripts/profile_conversion.py path/to/file.kml --top 60
"""

from __future__ import annotations

import argparse
import cProfile
import io
import os
import pstats
import tempfile
from pathlib import Path


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    default_kml = repo / "OPENNET-FO-infrastructure-map(20260316-105648).kml"

    ap = argparse.ArgumentParser(description="cProfile kml2ofds run_pipeline")
    ap.add_argument(
        "kml",
        nargs="?",
        type=Path,
        default=default_kml,
        help="Path to .kml file (default: OPENNET fixture in repo root)",
    )
    ap.add_argument(
        "--top",
        type=int,
        default=50,
        help="Number of rows to print per table",
    )
    ap.add_argument(
        "--no-postprocess",
        action="store_true",
        help="Set postprocess_to_ofds_04=false to isolate pre-migration cost",
    )
    args = ap.parse_args()

    kml_path = args.kml.resolve()
    if not kml_path.is_file():
        raise SystemExit(f"KML not found: {kml_path}")

    out_dir = Path(tempfile.mkdtemp(prefix="kml2ofds_profile_"))
    old_cwd = os.getcwd()
    try:
        os.chdir(kml_path.parent)
        from kml2ofds.api import run_pipeline
        from kml2ofds.config import config_from_dict

        cfg_dict: dict[str, str] = {
            "kml_file_name": kml_path.name,
            "network_name": "Profile Run",
            "output_name_prefix": "profile",
            "validate_output": "false",
            "postprocess_to_ofds_04": (
                "false" if args.no_postprocess else "true"
            ),
        }
        config = config_from_dict(
            cfg_dict,
            input_directory=".",
            output_directory=str(out_dir),
        )

        print(f"KML: {kml_path}", flush=True)
        print(f"Output dir: {out_dir}", flush=True)
        pp = config.postprocess_to_ofds_04
        print(f"postprocess_to_ofds_04={pp}", flush=True)

        pr = cProfile.Profile()
        pr.enable()
        try:
            run_pipeline(config)
        finally:
            pr.disable()

        cum_title = "By cumulative time (callers + callees)"
        tot_title = "By own time in function (tottime)"
        for sort_key, title in (
            (pstats.SortKey.CUMULATIVE, cum_title),
            (pstats.SortKey.TIME, tot_title),
        ):
            s = io.StringIO()
            st = pstats.Stats(pr, stream=s).sort_stats(sort_key)
            st.print_stats(args.top)
            print("\n" + "=" * 72, flush=True)
            print(title, flush=True)
            print("=" * 72, flush=True)
            print(s.getvalue(), end="", flush=True)
    finally:
        os.chdir(old_cwd)


if __name__ == "__main__":
    main()
