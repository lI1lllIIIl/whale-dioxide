"""Ownership and startup cleanup for the multi-instance server controller."""
import importlib
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import server_control

with patch.dict(sys.modules, {'server_control': server_control}):
    controller = importlib.import_module('scripts.baseline_fixture')


class ServerControllerTests(unittest.TestCase):
    def test_stopped_probe_does_not_require_or_create_server_files(self):
        with tempfile.TemporaryDirectory() as temp:
            server = Path(temp)/'new-server'
            with patch.object(controller, 'SERVER', server), patch.object(controller, 'alive', return_value=False):
                controller.run(SimpleNamespace(action='assert-stopped'))
            self.assertFalse(server.exists())

    def test_running_server_is_rejected_without_taking_it_over(self):
        with patch.object(controller, 'alive', return_value=True), patch.object(controller, 'stop') as stop:
            with self.assertRaises(RuntimeError):
                controller.run(SimpleNamespace(action='assert-stopped'))
            with self.assertRaises(RuntimeError):
                controller.start()
            stop.assert_not_called()

    def test_startup_timeout_stops_its_created_session(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(controller, 'SERVER', Path(temp)), \
                    patch.object(controller, 'alive', side_effect=[False]+[True]*120), \
                    patch.object(controller, 'tmux') as tmux, \
                    patch.object(controller.time, 'sleep'), patch.object(controller, 'stop') as stop:
                with self.assertRaises(RuntimeError):
                    controller.start()
                self.assertEqual(tmux.call_count, 1)
                self.assertEqual(tmux.call_args.args[0], 'new-session')
                stop.assert_called_once_with()

    def test_failed_session_creation_does_not_stop_another_session(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(controller, 'SERVER', Path(temp)), \
                    patch.object(controller, 'alive', return_value=False), \
                    patch.object(controller, 'tmux', side_effect=subprocess.CalledProcessError(1, 'tmux')), \
                    patch.object(controller, 'stop') as stop:
                with self.assertRaises(subprocess.CalledProcessError):
                    controller.start()
                stop.assert_not_called()


if __name__ == '__main__':
    unittest.main()
