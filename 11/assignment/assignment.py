from argparse import ArgumentParser
from pathlib import Path

import pandas as pd


def main(input_path, output_dir):
    holds = pd.read_csv(input_path)
    print(holds.head().to_string(index=False))
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build the route-week audit table from all eligible holds.
    # Save the pooled rankings and the small-multiple chart.
    raise NotImplementedError("Complete the three artifacts in the handout")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("input", type=Path, nargs="?", default=Path("data/holds.csv"))
    parser.add_argument("output", type=Path, nargs="?", default=Path("output"))
    args = parser.parse_args()
    main(args.input, args.output)
