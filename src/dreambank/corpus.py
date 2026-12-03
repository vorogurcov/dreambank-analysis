"""Fetch and verify the agreed HTML snapshot; never refresh the live website."""

import argparse
import hashlib
import http.client
import json
import logging
import re
from pathlib import Path
import shutil
import tarfile
import tempfile
import time
import urllib.request

RESOURCE = Path(__file__).parent / 'resources'
logger = logging.getLogger(__name__)


def manifest() -> dict:
    return json.loads((RESOURCE / 'corpus.json').read_text())


def digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify(root: Path | str) -> dict:
    root = Path(root)
    expected = manifest()
    if not root.is_dir():
        raise ValueError(f'HTML directory is missing: {root}; run python -m dreambank.corpus --help')
    paths = list(root.rglob('*'))
    if any(p.is_symlink() for p in paths):
        raise ValueError(f'Snapshot must not contain symbolic links: {root}')
    actual = {p.relative_to(root).as_posix() for p in paths if p.is_file()}
    wanted = set(expected['files'])
    if actual != wanted:
        raise ValueError(f'Snapshot file set differs: missing={len(wanted-actual)}, extra={len(actual-wanted)}; {root}')
    for name, checksum in expected['files'].items():
        if digest(root / name) != checksum:
            raise ValueError(f'Snapshot integrity failure: {name}; expected corpus {expected["id"]}')
    logger.info('Verified corpus %s: %s files at %s', expected['id'], len(actual), root)
    return expected


def _extract(archive: Path, destination: Path, expected: dict) -> None:
    with tarfile.open(archive, 'r:xz') as bundle:
        for member in bundle:
            if member.isdir():
                continue
            path = Path(member.name)
            if not member.isfile() or path.is_absolute() or '..' in path.parts:
                raise ValueError('Unsafe snapshot archive member')
            name = path.as_posix()
            if name not in expected['files'] or member.size > 50_000_000:
                raise ValueError(f'Unexpected snapshot archive member: {name}')
            target = destination / path
            if target.exists():
                raise ValueError(f'Duplicate snapshot archive member: {name}')
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.extractfile(member) as source, target.open('wb') as output:
                shutil.copyfileobj(source, output)


def prepare(root: Path | str, archive: Path | None = None) -> None:
    root = Path(root)
    if root.exists():
        verify(root)
        logger.info('Existing snapshot retained; no download needed')
        return
    expected = manifest()
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.dreambank-', dir=root.parent) as temporary:
        scratch = Path(temporary)
        source = archive
        if source is None:
            source = scratch / 'dreambank.tar.xz'
            logger.info('Downloading fixed Zenodo archive %s', expected['id'])
            for attempt in range(3):
                try:
                    size = expected.get('archive_size')
                    offset = source.stat().st_size if source.exists() else 0
                    offset = offset if size and offset < size else 0
                    headers = {'User-Agent': 'DreamPoly educational project'}
                    if offset:
                        headers['Range'] = f'bytes={offset}-'
                    request = urllib.request.Request(expected['archive_url'], headers=headers)
                    with urllib.request.urlopen(request, timeout=120) as response:
                        append = offset and getattr(response, 'status', 200) == 206
                        if append:
                            bounds = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
                            if not bounds or int(bounds[1]) != offset or int(bounds[3]) != size:
                                raise ValueError('Unexpected archive Content-Range')
                        # A server ignoring Range returns 200: replace, never
                        # append a second full archive to the partial download.
                        with source.open('ab' if append else 'wb') as output:
                            shutil.copyfileobj(response, output)
                    if digest(source) != expected['archive_sha256']:
                        raise ValueError('Downloaded archive SHA256 mismatch')
                    break
                except (OSError, ValueError, http.client.IncompleteRead) as error:
                    if attempt == 2:
                        raise
                    logger.warning('Archive download attempt %s failed: %s; retrying', attempt + 1, error)
                    time.sleep(attempt + 1)
        if digest(source) != expected['archive_sha256']:
            raise ValueError(f'Archive SHA256 mismatch: {source}')
        supplement = RESOURCE / 'hazel.tar.xz'
        if digest(supplement) != expected['supplement_sha256']:
            raise ValueError('Bundled Hazel supplement SHA256 mismatch')
        html = scratch / 'html'
        html.mkdir()
        _extract(source, html, expected)
        _extract(supplement, html, expected)
        verify(html)
        html.rename(root)
    logger.info('Snapshot ready at %s', root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--html-root', type=Path, required=True)
    parser.add_argument('--archive', type=Path, help='Local Zenodo archive for offline preparation')
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    try:
        if args.verify:
            verify(args.html_root)
        else:
            prepare(args.html_root, args.archive)
    except (OSError, ValueError, tarfile.TarError) as error:
        logger.error('Corpus preparation failed: %s', error)
        raise SystemExit(1) from error


if __name__ == '__main__':
    main()
