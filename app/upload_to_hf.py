"""
Upload a local folder to a Hugging Face model repo or Space repo.

Examples (run from the project root):
  python app/upload_to_hf.py \
      --repo-id USERNAME/qwen2.5-0.5b-urdu-english-cpt-sft \
      --folder cpt_sft/merged

  python app/upload_to_hf.py --repo-type space \
      --repo-id USERNAME/urdu-english-chat-app \
      --folder app

The merged model folder includes README.md (model card), so it uploads
automatically with the model repo.

Authentication:
  1. Run `hf auth login` (new CLI) or `huggingface-cli login` (older CLI), or
  2. Set the HF_TOKEN environment variable to a token with write access.
"""

import argparse
import os
import sys


def parse_args():
    ap = argparse.ArgumentParser(description="Upload a folder to Hugging Face Hub.")
    ap.add_argument("--repo-id", required=True, help="e.g. yourname/qwen2.5-0.5b-urdu-english-cpt-sft")
    ap.add_argument("--folder", required=True, help="Local folder to upload")
    ap.add_argument(
        "--repo-type",
        choices=["model", "space"],
        default="model",
        help="Create/update a model repo (default) or a Space repo",
    )
    ap.add_argument(
        "--private",
        action="store_true",
        help="Create the repo as private (ignored if the repo already exists)",
    )
    ap.add_argument(
        "--commit-message",
        default="Upload project artifacts",
        help="Commit message shown in the repo history",
    )
    return ap.parse_args()


def main():
    args = parse_args()

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("ERROR: huggingface_hub is not installed.")
        print("Run: pip install -U huggingface_hub")
        return 1

    folder = os.path.abspath(args.folder)
    if not os.path.isdir(folder):
        print(f"ERROR: folder does not exist: {folder}")
        return 1
    if not os.listdir(folder):
        print(f"ERROR: folder is empty: {folder}")
        return 1

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    api = HfApi(token=token) if token else HfApi()

    try:
        user = api.whoami()
        print(f"Logged in as: {user.get('name', 'unknown')}")
    except Exception as exc:
        print("ERROR: not logged in to Hugging Face.")
        print(f"Details: {exc}")
        print("Fix: run `hf auth login` (or `huggingface-cli login`) and paste a Write token.")
        print("Or set the HF_TOKEN environment variable to your token.")
        return 1

    create_kwargs = {
        "repo_id": args.repo_id,
        "repo_type": args.repo_type,
        "exist_ok": True,
        "private": args.private,
    }
    if args.repo_type == "space":
        create_kwargs["space_sdk"] = "streamlit"

    print(f"Creating or reusing {args.repo_type} repo: {args.repo_id}")
    try:
        api.create_repo(**create_kwargs)
    except Exception as exc:
        print(f"ERROR: could not create repo: {exc}")
        return 1

    print(f"Uploading folder: {folder}")
    api.upload_folder(
        repo_id=args.repo_id,
        folder_path=folder,
        repo_type=args.repo_type,
        commit_message=args.commit_message,
    )

    if args.repo_type == "space":
        url = f"https://huggingface.co/spaces/{args.repo_id}"
    else:
        url = f"https://huggingface.co/{args.repo_id}"
    print("Upload complete.")
    print(f"Open: {url}")
    print("If this is a Space, open Settings -> Variables and secrets and add MODEL_ID.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
