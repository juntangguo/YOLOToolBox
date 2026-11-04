"""Exercise cache locking and repacking without invoking PyInstaller."""
import os
import json
import subprocess
import sys
import time
import types
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import build_release
from sfx import launcher
from tests.support import ROOT, temporary_directory


class BuildEnvironmentTests(unittest.TestCase):
    def test_windows_path_is_limited_to_system_and_target_python(self):
        with temporary_directory() as directory:
            root = Path(directory)
            windows, python = root / 'Windows', root / 'Python'
            inherited = {'Path': str(root / 'external-tool' / 'bin'),
                         'SystemRoot': str(windows), 'PYTHONPATH': 'external-python',
                         'PYTHONHOME': 'external-home', 'QT_PLUGIN_PATH': 'external-qt',
                         'QML2_IMPORT_PATH': 'external-qml', 'YOLOBOX_CONSOLE': '1',
                         'YOLO_CONFIG_DIR': str(root / 'runtime')}
            original = dict(inherited)
            with patch.object(build_release.sys, 'platform', 'win32'):
                env = build_release.build_environment(inherited, prefix=python, base_prefix=python)
            self.assertEqual(env['PATH'].split(os.pathsep),
                             [str(windows / 'System32'), str(windows), str(python),
                              str(python / 'Library' / 'bin'), str(python / 'DLLs'),
                              str(python / 'Scripts')])
            self.assertEqual(inherited, original)
            self.assertEqual(env['YOLOBOX_CONSOLE'], '1')
            self.assertEqual(env['YOLO_CONFIG_DIR'], str(root / 'runtime'))
            for name in ('Path', 'PYTHONPATH', 'PYTHONHOME', 'QT_PLUGIN_PATH', 'QML2_IMPORT_PATH'):
                self.assertNotIn(name, env)

    def test_virtualenv_retains_base_interpreter_dll_directories(self):
        with temporary_directory() as directory:
            root = Path(directory)
            with patch.object(build_release.sys, 'platform', 'win32'):
                env = build_release.build_environment({'WINDIR': str(root / 'Windows')},
                                                      prefix=root / 'venv', base_prefix=root / 'base')
            self.assertIn(str(root / 'venv' / 'Scripts'), env['PATH'].split(os.pathsep))
            self.assertIn(str(root / 'base' / 'DLLs'), env['PATH'].split(os.pathsep))

    @unittest.skipUnless(sys.platform == 'win32', 'Windows DLL resolution')
    def test_clean_subprocess_resolves_system_icu_and_python_runtime_dlls(self):
        code = """
import json
from PyInstaller.depend.bindepend import resolve_library_path
print(json.dumps({name: resolve_library_path(name) for name in
    ('icuuc.dll', 'ffi.dll', 'tk86t.dll', 'tcl86t.dll')}))
"""
        env = build_release.build_environment()
        result = subprocess.run([sys.executable, '-B', '-c', code], env=env, cwd=ROOT,
                                capture_output=True, text=True, check=True, timeout=30,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        resolved = json.loads(result.stdout)
        expected_icu = Path(os.environ['SystemRoot']) / 'System32' / 'icuuc.dll'
        self.assertEqual(Path(resolved['icuuc.dll']), expected_icu)
        # Conda supplies these libraries; plain CPython may omit a standalone ffi.dll.
        if (Path(sys.prefix) / 'Library' / 'bin' / 'ffi.dll').is_file():
            for name in ('ffi.dll', 'tk86t.dll', 'tcl86t.dll'):
                self.assertIsNotNone(resolved[name], name)
                self.assertIn(Path(sys.prefix), Path(resolved[name]).parents)


class LauncherLockTests(unittest.TestCase):
    def test_legacy_stale_lock_is_reusable(self):
        with temporary_directory() as directory:
            root = Path(directory)
            lock_file = root / 'extract.lock'
            lock_file.write_text('999999999')
            with patch.object(launcher, 'vault_dir', return_value=root):
                lock = launcher.acquire_lock()
                self.assertIsNotNone(lock)
                lock.release()
                self.assertTrue(lock_file.exists())
                again = launcher.acquire_lock()
                self.assertIsNotNone(again)
                again.release()

    def test_live_process_is_exclusive_and_killed_process_releases_lock(self):
        child_code = """
import sys, time
from pathlib import Path
from sfx import launcher
root = Path(sys.argv[1])
launcher.vault_dir = lambda: root
lock = launcher.acquire_lock()
if lock is None:
    raise RuntimeError('could not acquire lock')
(root / 'ready').write_text(str(__import__('os').getpid()))
while True:
    time.sleep(1)
"""
        with temporary_directory() as directory:
            root = Path(directory)
            child = subprocess.Popen(
                [sys.executable, '-B', '-c', child_code, str(root)], cwd=ROOT,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
            )
            try:
                deadline = time.monotonic() + 10
                while not (root / 'ready').exists() and child.poll() is None:
                    if time.monotonic() >= deadline:
                        self.fail('child process did not acquire the lock')
                    time.sleep(0.02)
                if child.poll() is not None:
                    self.fail(child.communicate()[1].decode(errors='replace'))
                with patch.object(launcher, 'vault_dir', return_value=root):
                    self.assertIsNone(launcher.acquire_lock())
                    # Windows byte locks also block reading the locked byte.
                    self.assertTrue((root / 'extract.lock').exists())
                    self.assertEqual((root / 'ready').read_text(), str(child.pid))
                    child.kill()
                    child.wait(timeout=10)
                    recovered = launcher.acquire_lock()
                    self.assertIsNotNone(recovered)
                    recovered.release()
            finally:
                if child.poll() is None:
                    child.kill()
                child.communicate(timeout=10)

    def test_reset_waits_for_lock_before_replacing_ready_cache(self):
        with temporary_directory() as directory:
            root = Path(directory)
            target = root / 'app'
            target.mkdir()
            marker = target / launcher.MARKER
            marker.write_text('version')
            (target / launcher.APP_EXE).write_bytes(b'old')
            lock = unittest.mock.Mock()

            def wait():
                self.assertEqual(marker.read_text(), 'version')
                return lock

            def extract(*args):
                lock.release.assert_not_called()
                marker.write_text('version')

            with patch.object(launcher, 'self_path', return_value=root / 'bundle.exe'), \
                    patch.object(launcher, 'read_footer', return_value=(10, 20, 'version')), \
                    patch.object(launcher, 'app_dir', return_value=target), \
                    patch.object(launcher, 'acquire_lock', return_value=None), \
                    patch.object(launcher, 'wait_for_lock', side_effect=wait), \
                    patch.object(launcher, 'extract', side_effect=extract) as unpack, \
                    patch.object(launcher, 'log'), \
                    patch.object(sys, 'argv', ['bundle.exe', '--sfx-reset', '--sfx-extract']):
                self.assertEqual(launcher.main(), 0)
            unpack.assert_called_once()
            lock.release.assert_called_once()

    def test_reset_recovers_legacy_stale_lock_and_reextracts_payload(self):
        with temporary_directory() as directory:
            root = Path(directory)
            target = root / 'app'
            target.mkdir()
            (root / 'extract.lock').write_text('999999999')
            (target / launcher.MARKER).write_text('version')
            (target / launcher.APP_EXE).write_bytes(b'old')
            payload = root / 'payload.zip'
            with zipfile.ZipFile(payload, 'w') as archive:
                archive.writestr(launcher.APP_EXE, b'new')
            with patch.object(launcher, 'self_path', return_value=payload), \
                    patch.object(launcher, 'read_footer', return_value=(0, payload.stat().st_size, 'version')), \
                    patch.object(launcher, 'vault_dir', return_value=root), \
                    patch.object(launcher, 'ProgressWindow'), \
                    patch.object(launcher, 'log'), \
                    patch.object(sys, 'argv', ['bundle.exe', '--sfx-reset', '--sfx-extract']):
                self.assertEqual(launcher.main(), 0)
                released = launcher.acquire_lock()
                self.assertIsNotNone(released)
                released.release()
            self.assertEqual((target / launcher.APP_EXE).read_bytes(), b'new')
            self.assertEqual((target / launcher.MARKER).read_text(), 'version')

    def test_ready_cache_is_rechecked_after_waiting(self):
        lock = unittest.mock.Mock()
        with temporary_directory() as directory:
            root = Path(directory)
            (root / launcher.APP_EXE).write_bytes(b'app')
            (root / launcher.MARKER).write_text('version')
            with patch.object(launcher, 'self_path', return_value=root / 'bundle.exe'), \
                    patch.object(launcher, 'read_footer', return_value=(10, 20, 'version')), \
                    patch.object(launcher, 'app_dir', return_value=root), \
                    patch.object(launcher, 'acquire_lock', return_value=None), \
                    patch.object(launcher, 'wait_for_lock', return_value=lock), \
                    patch.object(launcher, 'extract') as unpack, \
                    patch.object(launcher, 'log'), \
                    patch.object(sys, 'argv', ['bundle.exe', '--sfx-extract']):
                self.assertEqual(launcher.main(), 0)
            unpack.assert_not_called()
            lock.release.assert_called_once()

    def test_wait_retries_acquisition_and_reports_timeout(self):
        lock = unittest.mock.Mock()
        with patch.object(launcher, 'ProgressWindow'), \
                patch.object(launcher, 'acquire_lock', side_effect=[None, lock]), \
                patch.object(launcher.time, 'sleep'), \
                patch.object(launcher.time, 'monotonic', side_effect=[0, 0, 1]):
            self.assertIs(launcher.wait_for_lock(timeout=2), lock)
        with patch.object(launcher, 'ProgressWindow'), \
                patch.object(launcher, 'acquire_lock', return_value=None), \
                patch.object(launcher.time, 'sleep'), \
                patch.object(launcher.time, 'monotonic', side_effect=[0, 0, 3]):
            self.assertIsNone(launcher.wait_for_lock(timeout=2))

    def test_lock_open_failure_is_not_treated_as_contention(self):
        with temporary_directory() as directory:
            with patch.object(launcher, 'vault_dir', return_value=Path(directory)), \
                    patch.object(launcher.os, 'open', side_effect=PermissionError('read-only')):
                with self.assertRaises(PermissionError):
                    launcher.acquire_lock()

    def test_process_creation_holds_lock_but_wait_does_not(self):
        for args in ([], ['--selftest', 'report.txt']):
            with self.subTest(args=args), temporary_directory() as directory:
                root = Path(directory)
                (root / launcher.APP_EXE).write_bytes(b'app')
                (root / launcher.MARKER).write_text('version')
                process = unittest.mock.Mock()

                def create(*actual_args, **kwargs):
                    # A simultaneous reset cannot acquire the lock before Popen.
                    self.assertIsNone(launcher.acquire_lock())
                    return process

                def wait():
                    # The lock is already free throughout the GUI's lifetime.
                    released = launcher.acquire_lock()
                    self.assertIsNotNone(released)
                    released.release()
                    return 37

                process.wait.side_effect = wait
                with patch.object(launcher, 'self_path', return_value=root / 'bundle.exe'), \
                        patch.object(launcher, 'read_footer', return_value=(10, 20, 'version')), \
                        patch.object(launcher, 'vault_dir', return_value=root), \
                        patch.object(launcher, 'app_dir', return_value=root), \
                        patch.object(launcher.subprocess, 'Popen', side_effect=create) as start, \
                        patch.object(launcher, 'log'), \
                        patch.object(sys, 'argv', ['bundle.exe'] + args):
                    self.assertEqual(launcher.main(), 37 if args else 0)
                    released = launcher.acquire_lock()
                    self.assertIsNotNone(released)
                    released.release()
                self.assertEqual(start.call_args.args[0], [str(root / launcher.APP_EXE)] + args)
                self.assertEqual(process.wait.call_count, 1 if args else 0)


class RepackTests(unittest.TestCase):
    def test_repack_rebuilds_launcher_and_reuses_payload(self):
        with temporary_directory() as directory:
            root = Path(directory)
            dist = root / 'dist'
            dist.mkdir()
            (dist / 'YOLOToolBox.exe').write_bytes(b'app')
            payload = root / 'payload.zip'
            payload.write_bytes(b'payload')
            launcher_exe = root / 'launcher.exe'
            launcher_exe.write_bytes(b'old-launcher')
            out = root / 'YOLOToolBox.exe'

            def rebuild(env):
                launcher_exe.write_bytes(b'new-launcher')
                return launcher_exe

            def concat(actual_launcher, actual_payload, destination):
                self.assertEqual(actual_launcher.read_bytes(), b'new-launcher')
                self.assertEqual(actual_payload.read_bytes(), b'payload')
                destination.write_bytes(b'repacked')
                return 'version'

            with patch.multiple(build_release, ONEFILE=True, SFX_REPACK=True, PURGE=False,
                                DIST=dist, PAYLOAD=payload, DIST_EXE=out,
                                RELEASE=root / 'release', SFX_LAUNCHER_DIST=root), \
                    patch.dict(sys.modules, {'PyInstaller': types.ModuleType('PyInstaller')}), \
                    patch.object(build_release, 'build_launcher', side_effect=rebuild) as rebuild_mock, \
                    patch.object(build_release, 'run_spec_build') as build_app, \
                    patch.object(build_release, 'make_payload') as pack, \
                    patch.object(build_release, 'concat_sfx', side_effect=concat), \
                    patch('builtins.print'):
                self.assertEqual(build_release.main(), 0)
            rebuild_mock.assert_called_once()
            build_app.assert_not_called()
            pack.assert_not_called()


if __name__ == '__main__':
    unittest.main()
