#!/usr/bin/env python3
"""Muse-Glimmer-1.5-30B-FITQ2-3.8bpw + DFlash2 t2 드래프터 다운로더 (표준 라이브러리만).

사용: python scripts/download_muse_fitq2_3p8.py [--dir <모델 디렉토리>] [--drafter-dir <드래프터 디렉토리>] [--no-drafter] [--dry-run]
기본값: <repo>/models/Muse-Glimmer-1.5-30B-FITQ2-3.8bpw, <repo>/models/Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2
기존 파일은 원격 크기(+SHA-256 가능 시)가 맞으면 건너뛰고, 중단된 다운로드는 .part 로 이어받는다.
"""
import argparse
import hashlib
import os
import sys
import time
import urllib.request
from pathlib import Path

HF = "https://huggingface.co"
MODEL_REPO = "felix86lee/Muse-Glimmer-1.5-30B-FITQ2-3.8bpw"
DRAFTER_REPO = "felix86lee/Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2"
CHUNK = 8 << 20

# fitq_manifest.json + 6샤드 + 인덱스 + 토크나이저/설정 + SVD 헤드 (비전은 샤드에 내장)
MODEL_FILES = [
    "fitq_manifest.json", "fitq_manifest.json.sha256", "fitq_stats.json",
    "model-00001-of-00006.safetensors", "model-00002-of-00006.safetensors",
    "model-00003-of-00006.safetensors", "model-00004-of-00006.safetensors",
    "model-00005-of-00006.safetensors", "model-00006-of-00006.safetensors",
    "model.safetensors.index.json", "config.json", "generation_config.json",
    "processor_config.json", "tokenizer.json", "tokenizer_config.json",
    "chat_template.jinja", "lmhead_svd512.bin",
]
DRAFTER_FILES = ["drafter.fitq", "drafter.fitq.sha256"]


def _req(url, headers=None):
    h = {"User-Agent": "ds-sm86-download"}
    tok = os.environ.get("HF_TOKEN")
    if tok and "huggingface.co" in url:
        h["Authorization"] = "Bearer " + tok
    h.update(headers or {})
    return urllib.request.Request(url, headers=h)


def remote_size(url):
    with urllib.request.urlopen(_req(url, {"Range": "bytes=0-0"})) as r:
        cr = r.headers.get("Content-Range")
        return int(cr.split("/")[1]) if cr else int(r.headers["Content-Length"])


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def read_sha256_sidecar(dest):
    """<file>.sha256 파일이 있으면 첫 토큰(해시)을 반환한다."""
    side = Path(str(dest) + ".sha256")
    if not side.exists():
        return None
    try:
        return side.read_text(encoding="utf-8", errors="replace").split()[0].lower()
    except Exception:
        return None


def download(url, dest, retries=6):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = remote_size(url)
    sha = read_sha256_sidecar(dest)
    if dest.exists() and dest.stat().st_size == size and (sha is None or sha256_file(dest) == sha):
        print(f"  [skip] {dest.name} ({size} B)")
        return
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            have = part.stat().st_size if part.exists() else 0
            if have > size:
                part.unlink()
                have = 0
            if have < size:
                with urllib.request.urlopen(_req(url, {"Range": f"bytes={have}-"})) as r, \
                        open(part, "ab" if have and r.status == 206 else "wb") as f:
                    got = have if r.status == 206 else 0
                    t0, last = time.time(), 0
                    while True:
                        b = r.read(CHUNK)
                        if not b:
                            break
                        f.write(b)
                        got += len(b)
                        if time.time() - last > 5:
                            last = time.time()
                            print(f"\r  {dest.name}: {got / size * 100:5.1f}% {got / 2**20:,.0f} MiB", end="", flush=True)
                print()
            if part.stat().st_size != size:
                raise IOError(f"크기 불일치 {part.stat().st_size} != {size}")
            if sha and sha256_file(part) != sha:
                part.unlink()
                raise IOError("SHA-256 불일치")
            os.replace(part, dest)
            print(f"  [done] {dest.name}")
            return
        except Exception as e:  # noqa: BLE001 - 네트워크 오류 전반 재시도
            print(f"\n  [retry {attempt}/{retries}] {dest.name}: {e}")
            time.sleep(min(2 * attempt, 10))
    raise SystemExit(f"실패: {url}")


def fetch(repo, files, dest_dir, dry_run):
    print(f"[{repo}] -> {dest_dir}")
    for name in files:
        url = f"{HF}/{repo}/resolve/main/{name}"
        dest = Path(dest_dir) / name
        if dry_run:
            print(f"  [dry-run] {url}")
            continue
        download(url, dest)


def main():
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(root / "models" / "Muse-Glimmer-1.5-30B-FITQ2-3.8bpw"))
    ap.add_argument("--drafter-dir", default=str(root / "models" / "Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2"))
    ap.add_argument("--no-drafter", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    fetch(MODEL_REPO, MODEL_FILES, args.dir, args.dry_run)
    if not args.no_drafter:
        fetch(DRAFTER_REPO, DRAFTER_FILES, args.drafter_dir, args.dry_run)
    print("done")


if __name__ == "__main__":
    main()
