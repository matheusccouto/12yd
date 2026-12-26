"""
Sync the private dataset with Hugging Face.

Collected data lives in a private dataset repo, never in git. `push`
uploads every JSONL under the data directory, cache excluded, and
`pull` brings the same tree back. The token comes from HF_TOKEN.
"""

import os
import subprocess
import sys
from pathlib import Path, PurePosixPath

import click
from huggingface_hub import HfApi, snapshot_download

REPO_ID = "couto/12yd"
DATA_DIR = Path("data")
CACHE_DIR = "fotmob_cache"

README = """---
license: other
---

# 12yd, private study data

Personal study data for a penalty shootout prediction project.
Collected from FotMob for learning only, not for production, and not
meant to be redistributed. This repo stays private.

The JSONL files mirror the project's local `data/` directory: matches
with their penalties, players, seasons and predictions, plus newer
collections under `private/` as they land.
"""


def is_data_path(path: str) -> bool:
    """Say whether a repo path is collected data that git must not carry."""
    parts = PurePosixPath(path).parts
    if not parts:
        return False
    if parts[0] == "data" and PurePosixPath(path).suffix == ".jsonl":
        return True
    return path == "test.ipynb" or parts[:2] == ("docs", "samples")


def data_files(data_dir: Path) -> list[Path]:
    """List the JSONL files that belong in the dataset, cache excluded."""
    return sorted(
        path
        for path in data_dir.rglob("*.jsonl")
        if CACHE_DIR not in path.relative_to(data_dir).parts
    )


def api() -> HfApi:
    """Build the Hugging Face client from the environment."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        msg = "HF_TOKEN is not set"
        raise click.ClickException(msg)
    return HfApi(token=token)


@click.group()
def cli() -> None:
    """Sync the private dataset."""


@cli.command()
@click.option("--data-dir", type=click.Path(path_type=Path), default=DATA_DIR)
@click.option("--repo-id", default=REPO_ID)
def push(data_dir: Path, repo_id: str) -> None:
    """Create the private dataset if needed, then upload the JSONLs."""
    files = data_files(data_dir)
    if not files:
        msg = f"no JSONL files under {data_dir}"
        raise click.ClickException(msg)
    hub = api()
    hub.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    info = hub.repo_info(repo_id, repo_type="dataset")
    if not info.private:
        msg = f"{repo_id} is not private, refusing to upload"
        raise click.ClickException(msg)
    hub.upload_file(
        path_or_fileobj=README.encode(),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
    )
    for path in files:
        relative = path.relative_to(data_dir).as_posix()
        hub.upload_file(
            path_or_fileobj=path,
            path_in_repo=relative,
            repo_id=repo_id,
            repo_type="dataset",
        )
        click.echo(f"pushed {relative}")


@cli.command()
@click.option("--data-dir", type=click.Path(path_type=Path), default=DATA_DIR)
@click.option("--repo-id", default=REPO_ID)
def pull(data_dir: Path, repo_id: str) -> None:
    """Download the dataset JSONLs into the data directory."""
    api()
    snapshot_download(
        repo_id,
        repo_type="dataset",
        local_dir=data_dir,
        allow_patterns="*.jsonl",
    )
    click.echo(f"pulled {repo_id} into {data_dir}")


@cli.command()
@click.argument("paths", nargs=-1)
def check(paths: tuple[str, ...]) -> None:
    """Fail if staged files, or the given paths, carry collected data."""
    staged = list(paths)
    if not staged:
        staged = subprocess.run(
            ["git", "diff", "--cached", "--name-only"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
    offenders = [path for path in staged if is_data_path(path)]
    if offenders:
        click.echo("collected data does not go in git:", err=True)
        for path in offenders:
            click.echo(f"  {path}", err=True)
        sys.exit(1)


if __name__ == "__main__":
    cli()
