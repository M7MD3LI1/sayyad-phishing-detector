"""Command line interface: ``python -m sayyad check|serve|train``."""

from __future__ import annotations

import argparse
import json
import sys

from .model import ModelNotTrainedError, predict


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="sayyad", description="Phishing URL detector (lexical ML + explanations)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="classify one URL")
    check.add_argument("url")
    check.add_argument("--json", action="store_true", help="print the full JSON result")
    check.add_argument("--require-model", action="store_true",
                       help="fail instead of using the rules-only fallback")

    serve = sub.add_parser("serve", help="run the HTTP API")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--require-model", action="store_true")

    sub.add_parser("train", help="download the dataset and train the model")

    args = parser.parse_args(argv)

    if args.command == "check":
        try:
            result = predict(args.url, allow_rules_fallback=not args.require_model)
        except ModelNotTrainedError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(f"URL:         {result['url']}")
            print(f"Verdict:     {result['verdict']}")
            print(f"Probability: {result['probability']:.2%} phishing ({result['mode']})")
            print("Reasons:")
            for reason in result["reasons"]:
                print(f"  - {reason}")
            if "warning" in result:
                print(f"Note: {result['warning']}")
        return 0

    if args.command == "serve":
        from .api import serve as run_server

        run_server(port=args.port, require_model=args.require_model)
        return 0

    if args.command == "train":
        from .model import train

        metrics = train()
        for name, values in metrics["models"].items():
            print(f"{name}: accuracy={values['accuracy']} f1={values['f1']} "
                  f"roc_auc={values['roc_auc']}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
