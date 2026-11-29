"""Command line:  python predict.py --resume data/sample/resume_strong.pdf --jd data/sample/job_data_analyst.pdf"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from matcher.io import InputError  # noqa: E402
from matcher.predict import predict  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Score a resume against a job description.")
    parser.add_argument("--resume", required=True, type=Path, help="PDF or TXT file")
    parser.add_argument("--jd", required=True, type=Path, help="PDF or TXT file")
    parser.add_argument("--short", action="store_true", help="print only the five headline fields")
    args = parser.parse_args()
    try:
        result = predict(args.resume, args.jd)
    except (InputError, FileNotFoundError) as exc:
        sys.exit(f"Error: {exc}")
    if args.short:
        result = {k: result[k] for k in ("match_score", "skills_match", "experience_match",
                                         "missing_skills", "recommendation")}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
