"""Download the pinned public Granite checkpoint and WikiText test data."""

import argparse
import hashlib
import importlib.metadata
import subprocess
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download


MODEL = "ibm-granite/granite-3.0-1b-a400m-instruct"
MODEL_REV = "ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445"
CORPUS = "Salesforce/wikitext"
CORPUS_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
CORPUS_FILE = "wikitext-2-raw-v1/test-00000-of-00001.parquet"


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def benchmark_provenance(model, corpus):
    """Identify local artifacts by content and record the benchmark software."""
    repo = Path(__file__).resolve().parent

    def command(*args):
        return subprocess.check_output(args, cwd=repo, text=True).strip()

    return {
        "model_file_sha256": {path.name: _sha256(path) for path in sorted(model.iterdir())
                              if path.is_file() and not path.name.startswith(".")},
        "corpus_file_sha256": _sha256(corpus),
        "source_commit": command("git", "rev-parse", "HEAD"),
        "source_dirty": bool(command("git", "status", "--porcelain", "--untracked-files=no")),
        "driver": command("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"),
        "triton": importlib.metadata.version("triton"),
        "transformers": importlib.metadata.version("transformers"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    args = parser.parse_args()
    print(snapshot_download(MODEL, revision=MODEL_REV, local_dir=args.input_dir / "model",
                            allow_patterns=("*.json", "*.txt", "model.safetensors")), flush=True)
    print(hf_hub_download(CORPUS, CORPUS_FILE, repo_type="dataset", revision=CORPUS_REV,
                          local_dir=args.input_dir), flush=True)


if __name__ == "__main__":
    main()
