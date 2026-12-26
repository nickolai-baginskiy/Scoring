"""Run from the project root with python -m scoring."""

import argparse
import json
from .source import download, ROOT


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce the SBA 7(a) charge-off study"
    )
    parser.add_argument(
        "command",
        choices=[
            "download",
            "verify",
            "prepare",
            "fit",
            "evaluate",
            "report",
            "score",
            "all",
        ],
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Verify existing CSVs without accessing the web",
    )
    parser.add_argument(
        "--examples", type=str, default="examples.json", help="Input JSON for score"
    )
    args = parser.parse_args()
    cmd = args.command
    if cmd in ("all", "download", "verify"):
        download(offline=(args.offline or cmd == "verify"))
    if cmd in ("all", "prepare"):
        from .cohort import prepare

        prepare()
    if cmd in ("all", "fit"):
        from .models import train_models

        train_models()
    if cmd in ("all", "evaluate"):
        from .research import evaluate

        evaluate()
    if cmd in ("all", "report"):
        from .report import publish

        publish()
    if cmd == "score":
        from .models import score_examples

        examples = json.loads((ROOT / args.examples).read_text(encoding="utf8"))
        print(json.dumps(score_examples(examples), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
