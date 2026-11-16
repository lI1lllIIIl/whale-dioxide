"""Small bundle fixtures check storage isolation and failure retention, not gameplay."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from scripts import minecraft_assets as assets
from scripts.experiments.interrupt_screen import OwnedRuntime


class SharedAssetsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.host = self.base/'host'
        (self.host/'.runtime/java21').mkdir(parents=True)
        self.source = self.host/f'servers/aimc-{assets.VERSION}-11/server.jar'
        self.source.parent.mkdir(parents=True)
        with ZipFile(self.source, 'w') as z:
            for kind in ('libraries', 'versions'):
                data = kind.encode()
                name = f'{kind}/test.jar'
                z.writestr('META-INF/'+name, data)
                z.writestr(f'META-INF/{kind}.list', f'{hashlib.sha256(data).hexdigest()}\ttest\ttest.jar\n')
        self.sha = assets.digest(self.source)
        self.stack = patch.object(assets, 'SERVER_SHA256', self.sha)
        self.stack.start(); self.addCleanup(self.stack.stop)
        self.environment = patch.dict(os.environ)
        self.environment.start(); self.addCleanup(self.environment.stop)
        os.environ.pop('AIMC_MINECRAFT_ASSETS', None)

    def snapshot(self, name):
        root = self.host/'runs'/name/'workspace'
        (root/'.runtime').mkdir(parents=True)
        (root/'.runtime/java21').symlink_to(self.host/'.runtime/java21', target_is_directory=True)
        return root

    def test_concurrent_workspaces_share_installation_without_binaries_in_runs(self):
        roots = [self.snapshot(str(i)) for i in range(2)]
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(assets.prepare_installation, roots))
        self.assertEqual(results[0], results[1])
        self.assertTrue(results[0][0].is_relative_to(self.host/'.runtime'))
        self.assertEqual(len(list((self.host/'.runtime/minecraft').rglob('installation.json'))), 1)
        for root in roots:
            server = root/'server'
            server.mkdir(); (server/'world').mkdir()
            (server/'world/level.dat').write_bytes(b'world')
            command = assets.server_command(root, server)
            self.assertIn('-DbundlerRepoDir='+str(results[0][0]), command)
            self.assertEqual(command[0], str(root/'.runtime/java21/bin/java'))
            self.assertFalse(list(root.rglob('*.jar')))
            self.assertEqual((server/'world/level.dat').read_bytes(), b'world')
            self.assertEqual(json.loads((server/'runtime-assets.json').read_text())['server_jar_sha256'], self.sha)
        # Sources can be removed from per-workspace servers after preparation.
        self.source.unlink()
        self.assertEqual(assets.prepare_installation(roots[0]), results[0])

    def test_system_java_keeps_assets_in_project_runtime(self):
        java = self.base/'system/java21'; java.mkdir(parents=True)
        (self.host/'.runtime/java21').rmdir()
        (self.host/'.runtime/java21').symlink_to(java)
        installation, _ = assets.prepare_installation(self.host)
        self.assertTrue(installation.is_relative_to(self.host/'.runtime'))
        self.assertFalse((java.parent/'minecraft').exists())

    def test_explicit_legacy_installation_remains_separate(self):
        (self.host/'.runtime/java17').mkdir()
        current, _ = assets.prepare_installation(self.host)
        with patch.object(assets, 'LEGACY_SERVER_SHA256', self.sha):
            legacy, metadata = assets.prepare_installation(self.host, self.source, version='1.20.4')
            command = assets.server_command(self.host, self.base/'legacy-server', version='1.20.4')
        self.assertNotEqual(current, legacy)
        self.assertEqual(metadata['minecraft_version'], '1.20.4')
        self.assertEqual(command[0], str(self.host/'.runtime/java17/bin/java'))

    def test_download_cache_is_accepted_without_worker_binary(self):
        download = self.host/f'.runtime/downloads/minecraft-{assets.VERSION}-server.jar'
        download.parent.mkdir()
        self.source.rename(download)
        installation, _ = assets.prepare_installation(self.host)
        self.assertEqual(assets.digest(installation/'server.jar'), self.sha)

    def test_corrupt_installation_is_rejected_without_repairing_live_files(self):
        target, _ = assets.prepare_installation(self.host)
        jar = target/'libraries/test.jar'; jar.write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'asset is corrupt'):
            assets.prepare_installation(self.host)
        self.assertEqual(jar.read_bytes(), b'corrupt')

    def test_failed_extraction_is_not_published_and_can_be_retried(self):
        with patch.object(assets.shutil, 'copyfileobj', side_effect=OSError('disk quota exceeded')):
            with self.assertRaisesRegex(OSError, 'disk quota'):
                assets.prepare_installation(self.host)
        parent = assets.asset_root(self.host)/assets.VERSION
        self.assertFalse(list(parent.iterdir()))
        self.assertTrue(assets.prepare_installation(self.host)[0].is_dir())

    def test_next_prepare_reclaims_only_abandoned_preparation_files(self):
        parent = assets.asset_root(self.host)/assets.VERSION
        leftover = parent/'.prepare-killed/installation'
        leftover.mkdir(parents=True)
        (leftover/'partial.jar').write_bytes(b'partial')
        unrelated = parent/'evidence.txt'; unrelated.write_text('keep')
        assets.prepare_installation(self.host)
        self.assertFalse(leftover.parent.exists())
        self.assertEqual(unrelated.read_text(), 'keep')

    def test_shared_assets_cannot_be_created_under_runs(self):
        os.environ['AIMC_MINECRAFT_ASSETS'] = str(self.host/'runs/experiment/assets')
        with self.assertRaisesRegex(ValueError, 'outside experiment'):
            assets.prepare_installation(self.host)

    def test_cleanup_preserves_custom_worlds_evidence_and_external_symlinks(self):
        server = self.base/'server'; server.mkdir()
        (server/'server.properties').write_text('level-name=versions\n')
        (server/'versions').mkdir(); (server/'versions/world.jar').write_bytes(b'world data')
        (server/'versions/level.dat').write_bytes(b'level')
        outside = self.base/'outside'; outside.mkdir(); (outside/'keep.jar').write_bytes(b'keep')
        (server/'libraries').symlink_to(outside, target_is_directory=True)
        (server/'server.jar').write_bytes(b'old binary')
        (server/'latest.log').write_text('evidence')
        assets.remove_local_binaries(server)
        self.assertFalse((server/'server.jar').exists())
        self.assertEqual((server/'versions/world.jar').read_bytes(), b'world data')
        self.assertEqual((outside/'keep.jar').read_bytes(), b'keep')
        self.assertEqual((server/'latest.log').read_text(), 'evidence')

    def test_failed_server_exit_keeps_world_and_reports_save_failure(self):
        directory = self.base/'worker'; directory.mkdir()
        server = directory/'server'; (server/'world').mkdir(parents=True)
        (server/'world/level.dat').write_bytes(b'last save')
        (server/'libraries').mkdir(); (server/'libraries/old.jar').write_bytes(b'old binary')
        (directory/'minecraft-console.log').write_text('startup failed')
        runtime = OwnedRuntime(directory, 0)
        runtime.server = server
        class Exited:
            def poll(self): return 1
        runtime.java = Exited(); runtime.children.append(runtime.java)
        runtime.close()
        self.assertEqual(runtime.cleanup_errors, ['Normal world save was not confirmed'])
        self.assertEqual((server/'world/level.dat').read_bytes(), b'last save')
        self.assertFalse((server/'libraries').exists())


if __name__ == '__main__':
    unittest.main()
