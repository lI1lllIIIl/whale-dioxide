"""Inference tuning must not enable online searches or contaminate HF training."""
import os
import unittest
from unittest.mock import patch

from training.config import ROOT
from training.vllm_policy import gemm_tuning_environment, inference_settings


class GemmEnvironmentTests(unittest.TestCase):
    def test_workers_receive_read_only_tuning_and_parent_is_restored_on_failure(self):
        initial = dict(PYTORCH_TUNABLEOP_ENABLED='0', PYTORCH_TUNABLEOP_TUNING='1',
                       PYTORCH_TUNABLEOP_RECORD_UNTUNED='1')
        with patch.dict(os.environ, initial, clear=True):
            with self.assertRaisesRegex(RuntimeError, 'worker startup'):
                with gemm_tuning_environment('environments/gemm/gfx1100-%d.csv'):
                    self.assertEqual(os.environ['PYTORCH_TUNABLEOP_ENABLED'], '1')
                    self.assertEqual(os.environ['PYTORCH_TUNABLEOP_TUNING'], '0')
                    self.assertEqual(os.environ['PYTORCH_TUNABLEOP_RECORD_UNTUNED'], '0')
                    self.assertEqual(os.environ['PYTORCH_TUNABLEOP_FILENAME'],
                                     str(ROOT/'environments/gemm/gfx1100-%d.csv'))
                    raise RuntimeError('worker startup')
            self.assertEqual(dict(os.environ), initial)

    def test_disabled_tuning_preserves_external_runtime_configuration(self):
        with patch.dict(os.environ, {'PYTORCH_TUNABLEOP_ENABLED':'0'}, clear=True):
            with gemm_tuning_environment(None):
                self.assertEqual(dict(os.environ), {'PYTORCH_TUNABLEOP_ENABLED':'0'})
        settings = inference_settings()
        self.assertIsNone(settings['attention_backend'])
        self.assertIsNone(settings['gemm_tuning_file'])


if __name__ == '__main__':
    unittest.main()
