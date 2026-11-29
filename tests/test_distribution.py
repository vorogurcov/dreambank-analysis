"""Snapshot acquisition and CLI configuration regressions, without network access."""
import io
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
