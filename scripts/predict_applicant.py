"""CLI predictor for Use Case UC1: Predict default risk of a single applicant."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predictor import predict_applicant_risk


def _build_sample_applicant() -> dict:
    return {
        "loan_amnt": 15000.0,
        "term": 36,
        "int_rate": 14.5,
        "grade": "C",
        "emp_length": 4.0,
        "home_ownership": "RENT",
        "annual_inc": 52000.0,
        "dti": 21.5,
        "delinq_2yrs": 0,
        "inq_last_6mths": 1,
        "open_acc": 9,
        "total_acc": 18,
        "revol_util": 68.0,
        "purpose": "debt_consolidation",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score an individual loan applicant (Use Case UC1)."
    )
    parser.add_argument("--json-file", type=Path, help="Path to JSON applicant file.")
    parser.add_argument("--loan-amnt", type=float)
    parser.add_argument("--term", type=int, choices=[36, 60])
    parser.add_argument("--int-rate", type=float)
    parser.add_argument("--grade", type=str)
    parser.add_argument("--emp-length", type=float)
    parser.add_argument("--home-ownership", type=str)
    parser.add_argument("--annual-inc", type=float)
    parser.add_argument("--dti", type=float)
    parser.add_argument("--delinq-2yrs", type=int)
    parser.add_argument("--inq-last-6mths", type=int)
    parser.add_argument("--open-acc", type=int)
    parser.add_argument("--total-acc", type=int)
    parser.add_argument("--revol-util", type=float)
    parser.add_argument("--purpose", type=str)
    parser.add_argument("--threshold", type=float, default=0.50)
    args = parser.parse_args()

    if args.json_file:
        with open(args.json_file, "r", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        payload = _build_sample_applicant()
        overrides = {
            "loan_amnt": args.loan_amnt,
            "term": args.term,
            "int_rate": args.int_rate,
            "grade": args.grade,
            "emp_length": args.emp_length,
            "home_ownership": args.home_ownership,
            "annual_inc": args.annual_inc,
            "dti": args.dti,
            "delinq_2yrs": args.delinq_2yrs,
            "inq_last_6mths": args.inq_last_6mths,
            "open_acc": args.open_acc,
            "total_acc": args.total_acc,
            "revol_util": args.revol_util,
            "purpose": args.purpose,
        }
        for k, v in overrides.items():
            if v is not None:
                payload[k] = v

    result = predict_applicant_risk(payload, threshold=args.threshold)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

