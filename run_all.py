"""One-command reproducible entry point regenerating every table and figure."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.experiments import run_all_experiments


def _discover_cdnet_sequence(data_root: Path = Path("data/cdnet2014")) -> Path | None:
    if not data_root.is_dir():
        return None
    for candidate in sorted(data_root.iterdir()):
        if candidate.is_dir() and (candidate / "input").is_dir():
            return candidate
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate validation, comparison, scaling, and stress-test outputs."
    )
    parser.add_argument(
        "--cdnet-dir",
        type=Path,
        default=None,
        help="Path to extracted CDnet 2014 sequence (e.g. data/cdnet2014/highway).",
    )
    parser.add_argument("--k", type=int, default=3, help="Top-k subspace rank.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.08,
        help="Foreground residual threshold on [0, 1] pixel scale.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Fixed random seed.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Output directory for tables/ and figures/.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use smaller matrix sizes for a fast smoke check.",
    )
    args = parser.parse_args()

    cdnet_dir = args.cdnet_dir or _discover_cdnet_sequence()
    if cdnet_dir is None:
        print(
            "[WARNING] No CDnet 2014 directory found under data/cdnet2014/. "
            "Running on built-in synthetic benchmark.\n"
            "          For real-dataset submission results, extract a CDnet 2014 sequence "
            "and pass --cdnet-dir data/cdnet2014/<sequence>."
        )
    else:
        print(f"Using CDnet 2014 sequence: {cdnet_dir}")

    summary = run_all_experiments(
        output_dir=args.output_dir,
        cdnet_dir=cdnet_dir,
        k=args.k,
        threshold=args.threshold,
        seed=args.seed,
        quick=args.quick,
    )

    print(f"\nCompleted benchmark on data_source={summary['data_source']}")
    print("Method comparison:")
    for row in summary["comparison"]:
        print(
            f"  {row['method']:16s} | F1={row['f1']:.4f} | "
            f"time={row['elapsed_seconds']:.4f}s | proj_err={row['projector_error_vs_full']:.2e}"
        )
    print("Log-log runtime slopes (frames | pixels):")
    for m_name in summary["frame_slopes"]:
        print(
            f"  {m_name:16s} | frame_slope={summary['frame_slopes'][m_name]:.2f} | "
            f"pixel_slope={summary['pixel_slopes'][m_name]:.2f}"
        )
    print(f"\nSaved tables and figures under {args.output_dir}/")


if __name__ == "__main__":
    main()
