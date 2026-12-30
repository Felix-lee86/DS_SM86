#!/usr/bin/env python3
"""돌쇠엔진(DS_SM86) 원클릭 모델/드래프터/SVD 헤드/비전 다운로더 (Python 3 표준 라이브러리만 사용).

사용: python3 scripts/download_models.py --dir /projects/models/fitq [--no-vision] [--no-drafter] [--tier t4|t3] [--dry-run]
--tier t4(기본, 24GB 카드) | t3(12GB 카드, model.fitq 12.81 GB)
기존 파일은 크기(+SHA-256 가능 시)가 맞으면 건너뛰고, 중단된 다운로드는 .part 로 이어받는다.
"""
import argparse
import hashlib
import json
import os
import struct
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HF = "https://huggingface.co"
TARGET_REPOS = {"t4": "pora1245/Muse-Glimmer-1.5-30B-FITQ-t4", "t3": "pora1245/Muse-Glimmer-1.5-30B-FITQ-t3"}
DRAFTER_REPO = "felix86lee/Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2"
VISION_REPO = "meta-models/Muse-Glimmer-1.5-30B"
VISION_SHARD = "model-00012-of-00012.safetensors"
VISION_PREFIXES = ("model.vision_tower.", "model.vision_adapter.", "model.vision_projection.")
VISION_TENSORS = 809
VISION_SHA = "f20caf48080d2466f715501cab9b5811d709002c9f9bc72d7f2ed63d97c3406d"
HEAD_URL = "https://github.com/Felix-lee86/DS_SM86/releases/download/v2.0.0/lmhead_svd512.bin"
HEAD_SIZE = 97754688
HEAD_SHA = "857b96d478b79ecb1078db70834ccd06775cc06c46d247d92ea387a8c40f8298"

TARGET_FILES = ["model.fitq", "model.fitq.sha256", "config.json", "tokenizer.json",
                "tokenizer_config.json", "chat_template.jinja", "generation_config.json",
                "processor_config.json"]
DRAFTER_FILES = ["drafter.fitq", "drafter.fitq.sha256"]  # HF API 조회 결과(2026-12-23)
CHUNK = 8 << 20


def _req(url, headers=None):
    h = {"User-Agent": "ds-sm86-download"}
    tok = os.environ.get("HF_TOKEN")
    if tok and "huggingface.co" in url:
        h["Authorization"] = "Bearer " + tok
    h.update(headers or {})
    return urllib.request.Request(url, headers=h)


def remote_size(url):
    with urllib.request.urlopen(_req(url, {"Range": "bytes=0-0"})) as r:
        cr = r.headers.get("Content-Range")  # bytes 0-0/12345
        return int(cr.split("/")[1]) if cr else int(r.headers["Content-Length"])


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                return h.hexdigest()
            h.update(b)


def download(url, dest, size=None, sha=None, retries=6):
    """이어받기+재시도 다운로드. 기존 파일이 크기(및 sha) 일치하면 스킵. 반환: 'skip'|'done'."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = size or remote_size(url)
    if dest.exists() and dest.stat().st_size == size:
        if sha is None or sha256_file(dest) == sha:
            print(f"  [skip] {dest.name} ({size} B)")
            return "skip"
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
                            print(f"\r  {dest.name}: {got/size*100:5.1f}% {got/2**20:,.0f} MiB", end="", flush=True)
                print()
            if part.stat().st_size != size:
                raise IOError(f"크기 불일치 {part.stat().st_size} != {size}")
            if sha and sha256_file(part) != sha:
                part.unlink()
                raise IOError("SHA-256 불일치")
            os.replace(part, dest)
            print(f"  [done] {dest.name}")
            return "done"
        except Exception as e:  # noqa: BLE001 - 네트워크 오류 전반 재시도
            print(f"\n  [retry {attempt}/{retries}] {dest.name}: {e}")
            time.sleep(min(2 * attempt, 10))
    raise SystemExit(f"실패: {url}")


def hf_url(repo, name):
    return f"{HF}/{repo}/resolve/main/{name}"


def read_header(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return json.loads(f.read(n)), 8 + n


def extract_safetensors(src, dst, prefixes, metadata=None):
    """src 에서 prefixes 로 시작하는 텐서만 raw 스트리밍으로 뽑아 dst safetensors 생성. 반환: 텐서 수."""
    with open(src, "rb") as f:
        hdr, base = read_header(f)
        hdr.pop("__metadata__", None)
        sel = sorted((k for k in hdr if k.startswith(tuple(prefixes))), key=lambda k: hdr[k]["data_offsets"][0])
        out, pos = {"__metadata__": metadata or {"format": "pt"}}, 0
        for k in sel:
            a, b = hdr[k]["data_offsets"]
            out[k] = {"dtype": hdr[k]["dtype"], "shape": hdr[k]["shape"], "data_offsets": [pos, pos + b - a]}
            pos += b - a
        raw = json.dumps(out, separators=(",", ":")).encode()
        tmp = str(dst) + ".part"
        with open(tmp, "wb") as g:
            g.write(struct.pack("<Q", len(raw)) + raw)
            for k in sel:
                a, b = hdr[k]["data_offsets"]
                f.seek(base + a)
                left = b - a
                while left:
                    buf = f.read(min(CHUNK, left))
                    if not buf:
                        raise IOError("shard 가 잘렸음")
                    g.write(buf)
                    left -= len(buf)
    os.replace(tmp, dst)
    return len(sel)


def fetch_vision(dest, dry):
    out = Path(dest) / "vision.safetensors"
    print(f"[비전] {VISION_REPO}/{VISION_SHARD} → {out} ({VISION_TENSORS}개 텐서, sha256 {VISION_SHA[:12]}…)")
    if dry:
        return
    if out.exists() and sha256_file(out) == VISION_SHA:
        print("  [skip] vision.safetensors")
        return
    shard = Path(dest) / (".vision_shard.tmp")
    download(hf_url(VISION_REPO, VISION_SHARD), shard)
    n = extract_safetensors(shard, out, VISION_PREFIXES)
    shard.unlink()
    got = sha256_file(out)
    if n != VISION_TENSORS or got != VISION_SHA:
        raise SystemExit(f"비전 검증 실패: 텐서 {n}/{VISION_TENSORS}, sha {got}")
    print(f"  [ok] {n} 텐서, SHA-256 일치")


def selftest():
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "s.safetensors"), Path(d, "o.safetensors")
        ts = {"model.vision_tower.a": b"\x01" * 8, "model.language_model.x": b"\x02" * 6,
              "model.vision_adapter.b": b"\x03" * 4, "model.vision_projection.w": b"\x04" * 2}
        hdr, pos = {"__metadata__": {"format": "pt"}}, 0
        for k, v in ts.items():
            hdr[k] = {"dtype": "U8", "shape": [len(v)], "data_offsets": [pos, pos + len(v)]}
            pos += len(v)
        raw = json.dumps(hdr).encode()
        src.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(ts.values()))
        assert extract_safetensors(src, dst, VISION_PREFIXES) == 3
        with open(dst, "rb") as f:
            h, base = read_header(f)
            assert "model.language_model.x" not in h
            for k, v in ts.items():
                if k in h:
                    a, b = h[k]["data_offsets"]
                    f.seek(base + a)
                    assert f.read(b - a) == v, k
        assert dst.stat().st_size == base + 14
    print("selftest OK: 3/4 텐서 추출, 바이트 일치")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="./models", help="목적지 디렉터리 (기본 ./models)")
    ap.add_argument("--tier", choices=sorted(TARGET_REPOS), default="t4", help="모델 등급: t4(24GB, 기본) | t3(12GB)")
    ap.add_argument("--no-vision", action="store_true", help="비전 제외")
    ap.add_argument("--no-drafter", action="store_true", help="드래프터 제외")
    ap.add_argument("--dry-run", action="store_true", help="계획만 출력")
    ap.add_argument("--selftest", action="store_true", help="가짜 safetensors 추출 단위 검증")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    root = Path(a.dir)
    tdir, ddir = root / f"Muse-Glimmer-1.5-30B-FITQ-{a.tier}", root / "Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2"
    jobs = [(hf_url(TARGET_REPOS[a.tier], n), tdir / n, None, None) for n in TARGET_FILES]
    if not a.no_drafter:
        jobs += [(hf_url(DRAFTER_REPO, n), ddir / n, None, None) for n in DRAFTER_FILES]
    jobs.append((HEAD_URL, tdir / "lmhead_svd512.bin", HEAD_SIZE, HEAD_SHA))
    print(f"대상 디렉터리: {root.resolve()}")
    for url, dest, size, sha in jobs:
        if a.dry_run:
            try:
                size = size or remote_size(url)
            except Exception as e:  # noqa: BLE001
                size = f"조회실패({e})"
            print(f"[계획] {url}\n       → {dest}  size={size}")
    if a.dry_run:
        if not a.no_vision:
            fetch_vision(root / tdir.name, True)
        return
    # 해시 파일이 있으면 대형 모델/드래프터는 다운로드 후 검증
    for url, dest, size, sha in jobs:
        if dest.name in ("model.fitq", "drafter.fitq"):
            shaf = dest.with_name(dest.name + ".sha256")
            if not shaf.exists():
                download(url + ".sha256", shaf)
            sha = shaf.read_text().split()[0]
        print(f"[다운로드] {dest.name}")
        download(url, dest, size, sha)
    if not a.no_vision:
        fetch_vision(tdir, False)
    print("완료")


if __name__ == "__main__":
    sys.exit(main())
