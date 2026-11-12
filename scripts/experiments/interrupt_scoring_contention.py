"""Replay real saved tokens to measure generation/scoring GPU contention."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
from pathlib import Path
import signal
import time
import traceback

from training.config import ROOT, read_policy
from training.interrupt_grpo import gpu_idle
from training.interrupt_metrics import atomic_json


def scorer(connection, sample):
    import torch
    from training.policy import HFPolicy
    torch.set_num_threads(2)
    policy = HFPolicy(read_policy('configs/policy/qwen35-08b-bf16.json'), 20261111, trainable=False)
    def score():
        value = copy.deepcopy(sample)
        value.update(scoring_pending=True, reference_requested=True)
        start = time.time()
        policy.score_sample(value)
        torch.cuda.synchronize()
        return dict(start=start, end=time.time(), seconds=value['scoring_seconds'])
    score()  # Warm the same policy/reference scoring path before measurement.
    connection.send(dict(status='ready'))
    while True:
        command = connection.recv()
        if command['command'] == 'quit':
            return
        intervals = []
        connection.send(dict(status='scoring', trial=command['trial']))
        while time.time() < command['deadline']:
            intervals.append(score())
            if connection.poll():
                stop = connection.recv()
                if stop['command'] != 'stop':
                    raise ValueError('Expected matching stop command')
                break
        connection.send(dict(status='done', intervals=intervals))


def receive(connection, process, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if connection.poll(.1):
            return connection.recv()
        if not process.is_alive():
            raise RuntimeError(f'Scoring worker exited with {process.exitcode}')
    raise TimeoutError('Scoring worker handshake budget exhausted')


def benchmark(source, output, result):
    import torch
    from training.policy import HFPolicy
    torch.set_num_threads(2)
    steps = json.loads((source / 'policy-samples.json').read_text())
    request = json.loads((source / 'model-requests.jsonl').read_text().splitlines()[0])
    sample = steps[0]['sample']
    tools = [dict(type='function', function=t) for t in request['tools']]
    policy = HFPolicy(read_policy('configs/policy/qwen35-08b-bf16.json'), 20261111, trainable=False)
    atomic_json(output / 'policy-metadata.json', policy.metadata)
    # Fixed input, fixed seeds, same generation limits; no likelihood scoring.
    def generate(seed):
        return policy.sample(sample['prompt_ids'], tools, seed=seed, max_time=20, defer_scoring=True)
    generate(20261110)  # Explicit untimed generation warm-up.
    context = multiprocessing.get_context('spawn')
    connection, child_connection = context.Pipe()
    child = context.Process(target=scorer, args=(child_connection, sample))
    child.start()
    child_connection.close()
    try:
        if receive(connection, child, 60)['status'] != 'ready':
            raise RuntimeError('Scoring worker did not become ready')
        # ABBA: paired seeds plus reverse order, with both models resident.
        for index, (mode, seed) in enumerate((('isolated', 20261111), ('contended', 20261111),
                                             ('contended', 20261112), ('isolated', 20261112))):
            if mode == 'contended':
                connection.send(dict(command='score', trial=index, deadline=time.time() + 45))
                if receive(connection, child, 5)['status'] != 'scoring':
                    raise RuntimeError('Scoring did not start')
            torch.cuda.synchronize()
            start = time.time()
            generated = generate(seed)
            torch.cuda.synchronize()
            end = time.time()
            intervals = []
            if mode == 'contended':
                connection.send(dict(command='stop'))
                response = receive(connection, child, 30)
                if response['status'] != 'done':
                    raise RuntimeError('Scoring did not stop')
                intervals = response['intervals']
            overlap = sum(max(0, min(end, i['end']) - max(start, i['start'])) for i in intervals)
            row = dict(mode=mode, seed=seed, seconds=end - start,
                       completion_tokens=len(generated['completion_ids']),
                       completion_sha256=hashlib.sha256(json.dumps(generated['completion_ids']).encode()).hexdigest(),
                       prompt_tokens=len(sample['prompt_ids']), scoring_intervals=intervals,
                       scoring_overlap_seconds=overlap, eos_reached=generated['eos_reached'])
            result['trials'].append(row)
            atomic_json(output / 'summary.json', result)
        for seed in (20261111, 20261112):
            isolated, contended = [next(r for r in result['trials'] if r['seed'] == seed and r['mode'] == mode)
                                   for mode in ('isolated', 'contended')]
            result['pairs'].append(dict(seed=seed,
                identical_completions=isolated['completion_sha256'] == contended['completion_sha256'],
                latency_ratio=contended['seconds'] / isolated['seconds']))
        result['status'] = 'complete'
    finally:
        if child.is_alive():
            try:
                connection.send(dict(command='quit'))
            except (BrokenPipeError, OSError):
                pass
            child.join(10)
        if child.is_alive():
            child.terminate()
            child.join(10)
        if child.is_alive():
            child.kill()
            child.join(5)
        result['scoring_worker_exit_code'] = child.exitcode
        connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-seconds', type=int, default=240)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if not source.is_relative_to(ROOT / 'runs') or output.parent != ROOT / 'runs' or not 60 <= args.max_seconds <= 240:
        parser.error('Expected existing run source, fresh direct child of runs/, and 60..240 seconds')
    preflight = gpu_idle()
    output.mkdir(exist_ok=False)
    result = dict(status='running', training=False, game_episodes=0, optimizer_steps=0,
                  source=str(source.relative_to(ROOT)), gpu_preflight=preflight,
                  started_at=datetime.now(timezone.utc).isoformat(), trials=[], pairs=[],
                  scoring='Repeated policy + reference likelihood passes on a real saved sample; no optimizer',
                  scope='Two seed pairs, ABBA order; prompt replay measures contention, not game success',
                  source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in (Path(__file__).resolve(), source / 'policy-samples.json', source / 'model-requests.jsonl')})
    atomic_json(output / 'summary.json', result)
    def stop(signum, frame):
        raise TimeoutError('Contention measurement deadline or cancellation')
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGALRM, stop)
    signal.alarm(args.max_seconds)
    try:
        benchmark(source, output, result)
    except BaseException:
        result.update(status='failed', error=traceback.format_exc())
    finally:
        signal.alarm(0)
        result['finished_at'] = datetime.now(timezone.utc).isoformat()
        atomic_json(output / 'summary.json', result)
    return 0 if result['status'] == 'complete' and result.get('scoring_worker_exit_code') == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
