"""Shared terminal classification, independent of engine/provider."""
import copy
import unittest

from training.generation import output_error


class GenerationTests(unittest.TestCase):
    def test_complete_calls_survive_limits_but_revoked_and_faulted_calls_never_dispatch(self):
        call=dict(id='one',type='function',function=dict(name='observe',arguments='{}'))
        complete=dict(message=dict(role='assistant',content=None,tool_calls=[call]),parse_error=None)
        for reason in ('stop','time_limit','length'):
            sample=dict(copy.deepcopy(complete),finish_reason=reason,engine_finish_reason=reason)
            self.assertIsNone(output_error(sample))
            self.assertIn('normalized_finish_reason',sample)
            self.assertEqual(sample['engine_finish_reason'],reason)
        for reason,code in (('abort','generation_revoked'),('world_time_budget','world_time_budget'),('error','generation_failure')):
            self.assertEqual(output_error(dict(copy.deepcopy(complete),finish_reason=reason)).code,code)
        incomplete=dict(message=dict(role='assistant',content=None),parse_error='incomplete')
        for reason,code in (('stop','invalid_model_output'),('time_limit','generation_time_limit'),('length','generation_token_limit')):
            self.assertEqual(output_error(dict(incomplete,finish_reason=reason)).code,code)
        malformed=copy.deepcopy(complete);malformed['message']['tool_calls'][0]['function']['arguments']='{"x":'
        self.assertEqual(output_error(dict(malformed,finish_reason='length')).code,'generation_token_limit')


if __name__=='__main__':unittest.main()
