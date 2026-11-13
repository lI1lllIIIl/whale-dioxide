"""Evaluate the saved stage1 adapter in the real three-mode harness and game."""
import asyncio, json, sys, time, traceback
from pathlib import Path
from harness.runner import HarnessOptions, Mode, ModeOptions, HarnessError, TransportError, run_harness
from stage1.generator import generate
from training.config import read_policy
from training.environment import MinecraftEnv
from training.interface import model_tools
from training.policy import HFPolicy

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'runs/harness-stage1-adapter-20261107-v2'
ADAPTER = ROOT/'runs/stage1-train-3task-20261105-v2/group-0005/adapter'

class EndEpisode(TransportError):
    def __init__(self): super().__init__('episode_ended', 'Game evaluator ended the episode')

class Model:
    def __init__(self, policy, seed, log): self.policy, self.seed, self.log, self.n = policy, seed, log, 0
    async def complete(self, messages, tools):
        specs = model_tools(tools)
        ids = self.policy.encode(messages, specs)
        sample = self.policy.sample(ids, specs, self.seed+self.n, max_time=110)
        self.n += 1
        self.log('generation', {k:v for k,v in sample.items() if k not in ('prompt_ids','completion_ids','completion_mask','old_logprobs','reference_logprobs')})
        if sample['parse_error']:
            raise HarnessError('invalid_model_output', 'Native tool syntax could not be parsed: ' + sample['parse_error'])
        if not sample['eos_reached'] and not sample['message'].get('tool_calls'):
            raise HarnessError('invalid_model_output', 'Generation ended before a complete function call or final response')
        return {'message': sample['message']}

def run_case(policy, family, seed):
    directory = OUT/(family+'-'+str(seed)); directory.mkdir()
    spec = generate(family, 'eval', seed)
    record = {'family':family,'seed':seed,'scenario':spec,'status':'running','policy_version':policy.version}
    env = None
    def save(): (directory/'result.json').write_text(json.dumps(record, indent=2, ensure_ascii=False)+'\n')
    try:
        with (directory/'events.jsonl').open('x') as f:
            def log(kind, data):
                f.write(json.dumps({'type':kind, 'data':data},ensure_ascii=False)+'\n'); f.flush()
            env = MinecraftEnv(ROOT/'configs/rl/environment-stage1-harness-p5.json',ROOT/'configs/rl/tasks-stage1.json',directory)
            initial = env.reset('stage1-'+family, 'eval', scenario_seed=seed)
            record['initial'] = initial; save()
            state = {'observation':initial['observation'], 'transition':None}
            model = Model(policy, seed, log)
            tools = [x for x in initial['tools'] if x['name'] != 'switch_mode']
            async def observe(): return state['observation']
            async def execute(call, args):
                transition = env.step(call['function']['name'], args, call['id'])
                state['observation'], state['transition'] = transition['observation'], transition
                log('game_transition', transition)
                if transition['terminated'] or transition['truncated']: raise EndEpisode()
                return transition['tool_result']
            task_prompt = (ROOT/'configs/policy/stage1-system-prompt.txt').read_text().replace('This ends the atomic rollout; the thinking model is not executed.', 'The thinking mode will receive only your explicit payload.').replace('Do not use mode="interrupt" in this phase; emergency detection and recovery will be trained later.', 'Interrupt mode is available by explicit switch only.')
            prompts = {Mode.TASK:task_prompt, Mode.THINKING:(ROOT/'configs/harness/prompts/thinking.txt').read_text(), Mode.INTERRUPT:(ROOT/'configs/harness/prompts/interrupt.txt').read_text()}
            modes = {m:ModeOptions(model=model,prompt=prompts[m],tools=tools if m==Mode.TASK else ([] if m==Mode.THINKING else [t for t in tools if t['name'] in ('observe','navigate','equip_inventory_item','attack_entity','ranged_attack')]),execute=execute,observe=observe) for m in Mode}
            record['prompts'] = {m.value:prompts[m] for m in Mode}; save()
            async def run():
                try:
                    ending = await run_harness(HarnessOptions(modes=modes,max_turns=32,history_turns=3,max_context_chars=100000,run_timeout_seconds=600,log=log), initial['task']['goal'])
                    if not state['transition'] or not (state['transition']['terminated'] or state['transition']['truncated']):
                        state['transition'] = env.finish(); log('game_transition', state['transition'])
                    return ending
                except EndEpisode:
                    return {'reason':'game_evaluator_ended'}
            ending = asyncio.run(run())
            record.update(status='finished', harness_ending=ending, transition=state['transition'])
    except BaseException:
        record.update(status='failed',error=traceback.format_exc())
    finally:
        if env: env.close()
        if (directory/'cleanup-errors.json').exists(): record['cleanup_errors'] = json.loads((directory/'cleanup-errors.json').read_text())
        save()
    print(json.dumps({'family':family,'seed':seed,'status':record['status'],'reason':(record.get('transition') or {}).get('reason'),'success':(record.get('transition') or {}).get('success'),'error':record.get('error')},ensure_ascii=False),flush=True)
    return record['status']=='finished' and not record.get('cleanup_errors')

def main():
    OUT.mkdir(exist_ok=False)
    (OUT/'protocol.json').write_text(json.dumps({'checkpoint':str(ADAPTER.relative_to(ROOT)),'source_commit':'e51923dd543fe50148b8d6020affa444dae66500','split':'eval','cases':'three solvable generated cases, navigation/gathering/inventory','budget':'32 turns, 600 seconds per episode, 2100 seconds total','model':'same frozen adapter in all modes','harness':'actual harness.runner.run_harness; explicit mode transitions, no automatic interrupt','scoring':'stage1 game evaluator; mode switches are handled by harness'},indent=2)+'\n')
    config=read_policy('configs/policy/qwen35.json')
    policy=HFPolicy(config, 20261107, trainable=False, adapter_dir=ADAPTER)
    (OUT/'model.json').write_text(json.dumps(policy.metadata,indent=2)+'\n')
    for family in ('navigation','gathering','inventory'):
        seed=next(i for i in range(20261107,20261363) if generate(family,'eval',i)['outcome']=='solvable')
        if not run_case(policy,family,seed): break

if __name__=='__main__': main()
