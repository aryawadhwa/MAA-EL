"""Print the dimensions of one loaded CDnet sequence."""

import argparse

from src.data import load_sequence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="Sequence folder containing input/")
    parser.add_argument("--start", type=int)
    parser.add_argument("--end", type=int)
    args = parser.parse_args()

    matrix, frame_shape = load_sequence(args.path, start=args.start, end=args.end)
    print(f"M shape (pixels, frames): {matrix.shape}")
    print(f"Frame shape (height, width): {frame_shape}")


if __name__ == "__main__":
    main()
