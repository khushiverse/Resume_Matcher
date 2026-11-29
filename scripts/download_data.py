"""Download the real-resume dataset used for the generalization test (about 65 MB).

Source: https://github.com/noran-mohamed/Resume-Classification-Dataset (MIT licence).
It is not stored in this repository because the resumes contain personal details.
"""
import hashlib
import sys
import urllib.request

import _bootstrap  # noqa: F401

from matcher.config import DATA_RAW

COMMIT = "53db09770ccb661a49fb2c3970ec7b2e83e5fe51"
URL = f"https://media.githubusercontent.com/media/noran-mohamed/Resume-Classification-Dataset/{COMMIT}/Dataset.csv"
SHA256 = "59ba0dcff6fa640c0f7d35edf7f97f0f1eaa789fd72eb6eb793198e5d326c057"
TARGET = DATA_RAW / "real_resumes.csv"


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if TARGET.exists() and checksum(TARGET) == SHA256:
        print("Already downloaded:", TARGET)
        return
    print("Downloading", URL)
    urllib.request.urlretrieve(URL, TARGET)
    if checksum(TARGET) != SHA256:
        TARGET.unlink()
        sys.exit("Checksum mismatch; the download was removed.")
    print("Saved", TARGET)


if __name__ == "__main__":
    main()
