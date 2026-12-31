# SPDX-License-Identifier: GPL-3.0-or-later
from hashlib import sha256
from pathlib import Path
import os
import tempfile
import sys
import unittest
from unittest.mock import patch
from zipfile import ZipFile
import tarfile
import io
from vork_blender import runtime, bridge


class Runtime(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='vork test ')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        change = patch.multiple(runtime, PRIVATE=self.root/'private', BASE=self.root.as_uri()+'/')
        change.start()
        self.addCleanup(change.stop)

    def test_discovery_skips_incompatible_runtime_but_respects_override(self):
        old = self.root/'old'/runtime.BINARY
        current = self.root/'.local'/'bin'/runtime.BINARY
        for path in (old, current):
            path.parent.mkdir(parents=True)
            path.touch()
        with patch.dict(os.environ, VORK_BIN=''), patch.object(Path, 'home', return_value=self.root), \
                patch.object(runtime.shutil, 'which', return_value=str(old)), \
                patch.object(runtime.subprocess, 'run') as run:
            run.return_value.returncode = 0
            run.return_value.stdout = 'vork 0.6.0'
            with self.assertRaisesRegex(RuntimeError, 'Render Properties'):
                runtime.locate()
            run.return_value.stdout = 'vork ' + runtime.VERSION
            with patch.object(runtime, 'verify', side_effect=[RuntimeError('old'), current]):
                self.assertEqual(runtime.locate(), current)
            os.environ['VORK_BIN'] = str(old)
            run.return_value.stdout = 'vork 0.6.0'
            with self.assertRaisesRegex(RuntimeError, 'VORK_BIN'):
                runtime.locate()

    def test_busy(self):
        with patch.dict(os.environ, VORK_BLENDER_CACHE=str(self.root)):
            with bridge.workspace(), self.assertRaises(RuntimeError), bridge.workspace():
                self.fail()
            with bridge.workspace() as root:
                self.assertEqual(root, self.root.resolve())

    def archive(self, name):
        path = self.root/name
        if name.endswith('.zip'):
            with ZipFile(path, 'w') as package:
                package.writestr(runtime.BINARY, b'fixture')
        else:
            with tarfile.open(path, 'w:gz') as package:
                info = tarfile.TarInfo(runtime.BINARY)
                info.size = 7
                package.addfile(info, io.BytesIO(b'fixture'))
        checksum = sha256(path.read_bytes()).hexdigest()
        (self.root/'SHA256SUMS').write_text(f'{checksum}  {name}\n')
        return path

    def test_install(self):
        for name in ('release.zip', 'release.tar.gz'):
            with self.subTest(name=name), patch.object(runtime, 'asset', return_value=name), \
                    patch.object(runtime, 'verify', side_effect=lambda p: p), patch.object(runtime.subprocess, 'run') as run:
                self.archive(name)
                run.side_effect = RuntimeError('setup failed')
                with self.assertRaisesRegex(RuntimeError, 'setup failed'):
                    runtime.install()
                self.assertFalse(runtime.PRIVATE.exists())
                run.side_effect = None
                runtime.install()
                self.assertEqual((runtime.PRIVATE/runtime.BINARY).read_bytes(), b'fixture')
                with self.assertRaisesRegex(RuntimeError, 'Already installed'):
                    runtime.install()
                (runtime.PRIVATE/runtime.BINARY).unlink()
                runtime.PRIVATE.rmdir()

    def test_corruption(self):
        self.archive(runtime.asset()).write_bytes(b'broken')
        with self.assertRaisesRegex(RuntimeError, 'Checksum mismatch'):
            runtime.install()
        self.assertFalse(runtime.PRIVATE.exists())

    def test_offline(self):
        with self.assertRaises(OSError):
            runtime.install()
        self.assertFalse(runtime.PRIVATE.exists())

    def test_device_failure_leads_with_remedy(self):
        def failed_probe(*args, stderr, **kwargs):
            stderr.write(b'warning ' * 300 + b'\nGPU: Unsupported adapter. Update the driver.')
            return 1
        with patch.object(bridge, 'run_helper', side_effect=failed_probe):
            with self.assertRaisesRegex(RuntimeError, '^GPU: Unsupported adapter. Update the driver'):
                runtime.check_device(self.root/runtime.BINARY, 0, None)

    def test_cancel_running_helper(self):
        marker = self.root/'started'
        child = [sys.executable, '-c',
                 'import pathlib,sys,time; pathlib.Path(sys.argv[1]).touch(); time.sleep(30)', str(marker)]
        with self.assertRaises(bridge.Cancelled):
            bridge.run_helper(child, marker.exists, timeout=10)
        self.assertTrue(marker.is_file())


class Distribution(unittest.TestCase):
    def test_zip_contains_sources_and_notices(self):
        import subprocess
        root = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as temp:
            command = [sys.executable, str(root / 'build.py')]
            subprocess.run(command, cwd=temp, check=True)
            path = Path(temp) / 'vork_blender.zip'
            first = path.read_bytes()
            subprocess.run(command, cwd=temp, check=True)
            self.assertEqual(first, path.read_bytes())
            with ZipFile(path) as archive:
                for file in ('__init__.py', 'runtime.py', 'LICENSE', 'NOTICE.md',
                             'MIT.txt', 'CC0.txt', 'icon.svg', 'ENGINE.md'):
                    self.assertIn('vork_blender/' + file, archive.namelist())
                for name in archive.namelist():
                    self.assertEqual(Path(name).parent, Path('vork_blender'))
                    self.assertEqual(archive.read(name), (root / name).read_bytes())
                    if name.endswith(('.py', '.slang')):
                        self.assertIn(b'GPL-3.0-or-later', archive.read(name).splitlines()[0])
