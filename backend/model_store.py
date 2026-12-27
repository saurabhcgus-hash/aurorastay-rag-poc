"""Download and verify the open models used by AuroraStay QnA."""
import hashlib
import os
from pathlib import Path
import requests

MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
MODEL_FILES = {  # key: (repository, pinned revision, file in the repository, SHA-256)
    "embedder.onnx": ("Xenova/all-MiniLM-L6-v2", "751bff37182d3f1213fa05d7196b954e230abad9", "onnx/model.onnx",
                      "759c3cd2b7fe7e93933ad23c4c9181b7396442a2ed746ec7c1d46192c469c46e"),
    "embedder.tokenizer.json": ("Xenova/all-MiniLM-L6-v2", "751bff37182d3f1213fa05d7196b954e230abad9", "tokenizer.json",
                                "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0"),
    "reranker.onnx": ("Xenova/ms-marco-MiniLM-L-6-v2", "a09144355adeed5f58c8ed011d209bf8ee5a1fec", "onnx/model.onnx",
                      "c623d0bcb99f4622beb413eaef00cfbe5db20df9f1dd982da4b4f26022881870"),
    "reranker.tokenizer.json": ("Xenova/ms-marco-MiniLM-L-6-v2", "a09144355adeed5f58c8ed011d209bf8ee5a1fec", "tokenizer.json", "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"),
    "nli.onnx": ("cross-encoder/nli-deberta-v3-base", "6c749ce3425cd33b46d187e45b92bbf96ee12ec7", "onnx/model.onnx",
                 "369ebf04fce8206c83b8fd62e9dc860144f10351a7f885ed3076beb17b7c6dda"),
    "nli.tokenizer.json": ("cross-encoder/nli-deberta-v3-base", "6c749ce3425cd33b46d187e45b92bbf96ee12ec7", "tokenizer.json",
                           "5124ef2ead1a10a717703bc436de7f353da76d6340e4587719b42b1693707964"),
    "generator.gguf": ("Qwen/Qwen3-4B-GGUF", "bc640142c66e1fdd12af0bd68f40445458f3869b", "Qwen3-4B-Q4_K_M.gguf",
                       "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5"),
}

def fetch_model(key, files=MODEL_FILES, folder=None):
    """Return the local path of a model file, downloading it once and checking its SHA-256."""
    repo, revision, name, sha = files[key]
    path = Path(folder or MODEL_DIR) / key
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
        with requests.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            part = path.with_suffix(path.suffix + ".part")
            with open(part, "wb") as out:
                for block in response.iter_content(1 << 20):
                    out.write(block)
            part.rename(path)
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    if digest.hexdigest() != sha:
        raise ValueError(f"Checksum mismatch for {key}. Delete {path} and download it again.")
    return path

if __name__ == "__main__":      # used at image build time: python model_store.py
    for model_key in MODEL_FILES:
        print("ready:", fetch_model(model_key))
