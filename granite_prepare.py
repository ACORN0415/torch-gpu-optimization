"""Download the pinned public Granite checkpoint and WikiText test data."""

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download


MODEL = "ibm-granite/granite-3.0-1b-a400m-instruct"
MODEL_REV = "ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445"
CORPUS = "Salesforce/wikitext"
CORPUS_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
CORPUS_FILE = "wikitext-2-raw-v1/test-00000-of-00001.parquet"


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
