import argparse
import hashlib
import os
from pathlib import Path
from urllib.request import urlopen, Request


DEFAULT_OWNER = "kimis13"
DEFAULT_REPO = "Genimage_ai_detector"
DEFAULT_TAG = "v1.0.0"

WEIGHTS = {
    "semantic": {
        "asset_name": "semantic_best_model.pth",
        "save_path": "ckpt/sd-v1_4/genimage_training/semantic_weights.pth",
        # 선택사항: sha256을 나중에 채우면 다운로드 무결성 검사가 가능함
        "sha256": None,
    },
    "artifact": {
        "asset_name": "artifact_best_model.pth",
        "save_path": "ckpt/sd-v1_4/genimage_training/artifact_weights.pth",
        "sha256": None,
    },
    "fusion": {
        "asset_name": "fusion_best_model.pth",
        "save_path": "ckpt/sd-v1_4/genimage_training/fusion_weights.pth",
        "sha256": None,
    },
}


def sha256_file(path, chunk_size=1024 * 1024):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)

    return h.hexdigest()


def download_file(url, save_path, chunk_size=1024 * 1024):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = save_path.with_suffix(save_path.suffix + ".part")

    print(f"[DOWNLOAD] {url}")
    print(f"[SAVE]     {save_path}")

    req = Request(
        url,
        headers={
            "User-Agent": "cospy-genimage-weight-downloader",
        },
    )

    with urlopen(req) as response:
        total = response.headers.get("Content-Length")
        total = int(total) if total is not None else None

        downloaded = 0

        with open(tmp_path, "wb") as f:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break

                f.write(chunk)
                downloaded += len(chunk)

                if total:
                    pct = downloaded / total * 100
                    print(
                        f"\r  {downloaded / 1024**2:.1f} MB / "
                        f"{total / 1024**2:.1f} MB "
                        f"({pct:.1f}%)",
                        end="",
                    )
                else:
                    print(
                        f"\r  {downloaded / 1024**2:.1f} MB",
                        end="",
                    )

    print()
    tmp_path.replace(save_path)


def build_release_url(owner, repo, tag, asset_name, latest=False):
    if latest:
        return f"https://github.com/{owner}/{repo}/releases/latest/download/{asset_name}"

    return f"https://github.com/{owner}/{repo}/releases/download/{tag}/{asset_name}"


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--owner", type=str, default=DEFAULT_OWNER)
    parser.add_argument("--repo", type=str, default=DEFAULT_REPO)
    parser.add_argument("--tag", type=str, default=DEFAULT_TAG)
    parser.add_argument("--latest", action="store_true")

    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if the target file already exists.",
    )

    args = parser.parse_args()

    if args.owner == "YOUR_GITHUB_USERNAME" or args.repo == "YOUR_REPO_NAME":
        raise ValueError(
            "Please edit DEFAULT_OWNER and DEFAULT_REPO in scripts/download_weights.py, "
            "or pass --owner and --repo from the command line."
        )

    for name, info in WEIGHTS.items():
        asset_name = info["asset_name"]
        save_path = Path(info["save_path"])
        expected_sha256 = info.get("sha256")

        if save_path.exists() and not args.force:
            print(f"[SKIP] {name}: already exists at {save_path}")

            if expected_sha256 is not None:
                actual_sha256 = sha256_file(save_path)
                if actual_sha256 != expected_sha256:
                    raise RuntimeError(
                        f"SHA256 mismatch for existing file {save_path}\\n"
                        f"expected: {expected_sha256}\\n"
                        f"actual:   {actual_sha256}\\n"
                        f"Use --force to re-download."
                    )

            continue

        url = build_release_url(
            owner=args.owner,
            repo=args.repo,
            tag=args.tag,
            asset_name=asset_name,
            latest=args.latest,
        )

        download_file(url, save_path)

        if expected_sha256 is not None:
            actual_sha256 = sha256_file(save_path)

            if actual_sha256 != expected_sha256:
                raise RuntimeError(
                    f"SHA256 mismatch for {save_path}\\n"
                    f"expected: {expected_sha256}\\n"
                    f"actual:   {actual_sha256}"
                )

            print(f"[OK] SHA256 verified: {save_path}")

    print("[DONE] all weights are ready.")


if __name__ == "__main__":
    main()