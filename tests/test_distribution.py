"""Snapshot acquisition and CLI configuration regressions, without network access."""
import io
import hashlib
from pathlib import Path
import shutil
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from dreambank.corpus import _extract, manifest, prepare, verify
from dreambank.pipeline import PipelineConfig, run

ROOT = Path(__file__).resolve().parents[1]
HTML = ROOT / 'notebooks/data/raw/html'


class DistributionTests(unittest.TestCase):
    def test_truncated_download_is_retried_and_only_verified_archive_is_extracted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = b'fixed source content'
            archive = root / 'source.tar.xz'
            with tarfile.open(archive, 'w:xz') as stream:
                info = tarfile.TarInfo('one.txt')
                info.size = len(payload)
                stream.addfile(info, io.BytesIO(payload))
            resources = root / 'resources'
            resources.mkdir()
            supplement = resources / 'hazel.tar.xz'
            with tarfile.open(supplement, 'w:xz'):
                pass
            data = {'id': 'download-test', 'archive_url': 'https://example.invalid/snapshot',
                    'files': {'one.txt': hashlib.sha256(payload).hexdigest()},
                    'archive_size': archive.stat().st_size,
                    'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
                    'supplement_sha256': hashlib.sha256(supplement.read_bytes()).hexdigest()}
            with patch('dreambank.corpus.manifest', return_value=data), \
                 patch('dreambank.corpus.RESOURCE', resources), \
                 patch('dreambank.corpus.time.sleep'), \
                 patch('urllib.request.urlopen', side_effect=[io.BytesIO(b'truncated'), io.BytesIO(archive.read_bytes())]) as download:
                prepare(root / 'html')
            self.assertEqual(download.call_count, 2)
            self.assertEqual((root / 'html/one.txt').read_bytes(), payload)
            # Exhausting the bounded retries must not leave a partial corpus.
            with patch('dreambank.corpus.manifest', return_value=data), \
                 patch('dreambank.corpus.time.sleep'), \
                 patch('urllib.request.urlopen', side_effect=lambda *a, **k: io.BytesIO(b'truncated')) as download:
                with self.assertRaisesRegex(ValueError, 'Downloaded archive SHA256 mismatch'):
                    prepare(root / 'failed')
            self.assertEqual(download.call_count, 3)
            self.assertFalse((root / 'failed').exists())
            content = archive.read_bytes()
            split = len(content) // 2
            partial = io.BytesIO(content[:split])
            remainder = io.BytesIO(content[split:])
            remainder.status = 206
            remainder.headers = {'Content-Range': f'bytes {split}-{len(content)-1}/{len(content)}'}
            with patch('dreambank.corpus.manifest', return_value=data), \
                 patch('dreambank.corpus.RESOURCE', resources), \
                 patch('dreambank.corpus.time.sleep'), \
                 patch('urllib.request.urlopen', side_effect=[partial, remainder]) as download:
                prepare(root / 'resumed')
            self.assertEqual(download.call_args.args[0].get_header('Range'), f'bytes={split}-')
            self.assertEqual((root / 'resumed/one.txt').read_bytes(), payload)

    def test_fixed_snapshot_counts_and_hazel(self):
        data = verify(HTML)
        self.assertEqual(data['counts'], {'series': 97, 'records': 45246, 'unique_texts': 35026})
        self.assertIn({'series_id': 'hazel', 'reported_count': 188, 'parsed_count': 188}, data['series'])

    def test_existing_snapshot_does_not_download_or_modify(self):
        before = (HTML / 'hazel/dreams.html').stat().st_mtime_ns
        with patch('urllib.request.urlopen', side_effect=AssertionError('unexpected network')):
            prepare(HTML)
        self.assertEqual(before, (HTML / 'hazel/dreams.html').stat().st_mtime_ns)

    def test_missing_and_wrong_input_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, 'missing'):
                verify(root / 'absent')
            file = root / 'file'
            file.touch()
            with self.assertRaisesRegex(ValueError, 'missing'):
                verify(file)
            with self.assertRaisesRegex(ValueError, 'file set differs'):
                verify(root)

    def test_changed_missing_extra_and_symlink_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'html'
            shutil.copytree(HTML, root)
            page = root / 'grid.html'
            original = page.read_bytes()
            page.write_bytes(original + b' ')
            with self.assertRaisesRegex(ValueError, 'integrity failure'):
                verify(root)
            page.unlink()
            with self.assertRaisesRegex(ValueError, 'file set differs'):
                verify(root)
            page.write_bytes(original)
            extra = root / 'extra'
            extra.touch()
            with self.assertRaisesRegex(ValueError, 'extra=1'):
                verify(root)
            extra.unlink()
            extra.symlink_to(page)
            with self.assertRaisesRegex(ValueError, 'symbolic links'):
                verify(root)

    def test_bad_archive_does_not_leave_partial_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / 'bad.tar.xz'
            archive.write_bytes(b'invalid')
            with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
                prepare(root / 'html', archive)
            self.assertFalse((root / 'html').exists())
            self.assertEqual(sorted(p.name for p in root.iterdir()), ['bad.tar.xz'])

    def test_archive_rejects_traversal_and_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, kind in [('../escape', tarfile.REGTYPE), ('grid.html', tarfile.SYMTYPE)]:
                bundle = root / 'unsafe.tar.xz'
                with tarfile.open(bundle, 'w:xz') as stream:
                    info = tarfile.TarInfo(name)
                    info.type = kind
                    stream.addfile(info, io.BytesIO())
                with self.assertRaisesRegex(ValueError, 'Unsafe'):
                    _extract(bundle, root / 'out', manifest())
            self.assertFalse((root / 'escape').exists())

    def test_worker_count_and_unwritable_output_fail_before_analysis(self):
        for workers in (0, -1):
            with self.assertRaisesRegex(ValueError, 'positive'):
                PipelineConfig(workers=workers)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'file'
            output.touch()
            with self.assertRaises(FileExistsError):
                run(PipelineConfig(html_root=HTML, output=output))
        with patch('dreambank.pipeline.tempfile.TemporaryFile', side_effect=PermissionError('denied')):
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(PermissionError):
                    run(PipelineConfig(html_root=HTML, output=Path(tmp)))

    def test_output_cannot_pollute_input(self):
        for output in (HTML, HTML / 'new-output'):
            with self.assertRaisesRegex(ValueError, 'outside'):
                run(PipelineConfig(html_root=HTML, output=output))
        verify(HTML)
