#!/usr/bin/env python3
"""Download and check the three public input files used in the benchmark."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import Request, urlopen
import shutil

GEO = "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4150nnn/GSM4150377/suppl"
FILES = {
    "sciplex2.h5ad": (
        "https://zenodo.org/records/10044268/files/SrivatsanTrapnell2020_sciplex2.h5ad?download=1",
        "0adabca03632ac9421a769fc9eaa4178447d4d572f4c2c54e4fde93a81acde67",
    ),
    "GSM4150377_sciPlex2_pData.txt.gz": (
        f"{GEO}/GSM4150377_sciPlex2_pData.txt.gz",
        "47d6d2a72c907e11b4ebb30ceadf8fd3e7b8fa6ab2a6206550c3b877cefa267f",
    ),
    "GSM4150377_sciPlex2_hashSampleSheet.txt.gz": (
        f"{GEO}/GSM4150377_sciPlex2_hashSampleSheet.txt.gz",
        "1a3a925cbd59e256f19c286d9a0f7dff42289900951b72f754f022a64adc355f",
    ),
}
H5AD_MD5 = "12a48293a166a859f994551653a2ad8c"


def check_file(path, expected_sha256, filename):
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"{filename} SHA-256 mismatch. Expected {expected_sha256}, got {digest}.")
    if filename == "sciplex2.h5ad":
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "md5").hexdigest() != H5AD_MD5:
                raise ValueError(f"{filename} does not match the Zenodo MD5.")


def acquire(data_dir, check_only=False):
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in FILES.items():
        destination = data_dir / name
        if destination.exists() or check_only:
            check_file(destination, expected, name)
            print(f"Verified {destination}", flush=True)
            continue
        partial = destination.with_name(name + ".part")
        print(f"Downloading {name} from {url}", flush=True)
        try:
            request = Request(url, headers={"User-Agent": "sciplex-representation-benchmark/1.0"})
            with urlopen(request, timeout=120) as response, partial.open("wb") as output:
                shutil.copyfileobj(response, output)
            check_file(partial, expected, name)
            partial.replace(destination)
        finally:
            partial.unlink(missing_ok=True)
        print(f"Verified {destination}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    try:
        acquire(args.data, args.check_only)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Data acquisition failed: {exc}\n")
