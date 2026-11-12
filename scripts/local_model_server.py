#!/usr/bin/env python3
"""BF16 Transformers server with serialized generation for registered Qwen models.

Uses each checkpoint's native chat template. Parses native tool syntax without
repairing model output. Schema enforcement remains in the game's tool registry.
No remote inference, training, quantization, or automatic model fallback.
"""
import argparse
import json
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def eos_ids(model_eos, tokenizer_eos, chat_end):
    values = model_eos if isinstance(model_eos, list) else [model_eos]
    return list(dict.fromkeys(value for value in [*values, tokenizer_eos, chat_end] if isinstance(value, int)))


def parse_tools(text, family, tools):
    calls = []
    schemas = {t['function']['name']: t['function']['parameters'] for t in tools}
    spans = list(re.finditer(r'<tool_call>\s*(.*?)\s*</tool_call>', text, re.S))
    if text.count('<tool_call>') != len(spans):
        raise ValueError('Incomplete native tool call')
    for span in spans:
        body = span.group(1)
        if family == 'qwen3':
            value = json.loads(body)
            name, arguments = value['name'], value['arguments']
            if not isinstance(arguments, dict):
                raise ValueError('Tool arguments must be an object')
        else:
            function = re.fullmatch(r'<function=([^>\s]+)>\s*(.*?)\s*</function>', body, re.S)
            if not function:
                raise ValueError('Malformed Qwen3.5 function block')
            name, parameters = function.groups()
            arguments = {}
            matches = list(re.finditer(r'<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>', parameters, re.S))
            if re.sub(r'<parameter=[^>\s]+>\s*.*?\s*</parameter>', '', parameters, flags=re.S).strip():
                raise ValueError('Unparsed Qwen3.5 parameter text')
            for match in matches:
                key, raw = match.groups()
                if key in arguments:
                    raise ValueError('Duplicate parameter')
                kind = schemas.get(name, {}).get('properties', {}).get(key, {}).get('type')
                kinds = kind if isinstance(kind, list) else [kind]
                # The official Qwen3.5 template renders scalar None with Jinja's
                # string filter, so native nullable parameters may contain None.
                if raw in ('null', 'None') and 'null' in kinds:
                    arguments[key] = None
                elif 'string' in kinds:
                    arguments[key] = raw
                else:
                    arguments[key] = json.loads(raw)
        calls.append({'id': 'call_' + uuid.uuid4().hex, 'type': 'function',
                      'function': {'name': name, 'arguments': json.dumps(arguments)}})
    content = re.sub(r'<tool_call>\s*.*?\s*</tool_call>', '', text, flags=re.S).strip()
    return {'role': 'assistant', 'content': content or None, **({'tool_calls': calls} if calls else {})}


def verify_model(model_id, revision, family, directory):
    """Reject mislabeled or modified weights before allocating GPU memory."""
    import hashlib
    root = Path(__file__).resolve().parents[1]
    entries = []
    for name in ('local-baseline-models.json', 'training-models.json'):
        path = root / 'environments' / name
        if path.exists():
            entries.extend(json.loads(path.read_text())['models'])
    matches = [entry for entry in entries if entry['id'] == model_id and entry['revision'] == revision]
    if len(matches) != 1 or matches[0]['family'] != family or directory.resolve().name != revision:
        raise ValueError('Model identity does not match the pinned catalogue')
    for filename, expected in matches[0]['weight_sha256'].items():
        with (directory / filename).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                raise ValueError('Model weight checksum mismatch: ' + filename)


class InvalidGenerationRequest(ValueError):
    pass


class Generation:
    def __init__(self):
        self.cancelled, self.finished = threading.Event(), threading.Event()
        self.lock = threading.Lock()
        self.running = self.claimed = False

    def start(self):
        with self.lock:
            if self.cancelled.is_set(): return False
            self.running = True
            return True

    def finish(self):
        with self.lock:
            self.running = False
            self.finished.set()

    def cancel(self):
        with self.lock:
            self.cancelled.set()
            if not self.running: self.finished.set()
        self.finished.wait()


def create_server(address, complete, reset_seed, metadata, record):
    """Serialize model work while allowing a scoped cancellation to be acknowledged."""
    generations, registry_lock, model_lock = {}, threading.Lock(), threading.Lock()
    metadata = {**metadata, 'generation_cancellation': 'reserved-generation-v1'}

    class Handler(BaseHTTPRequestHandler):
        def send(self, code, body):
            data = json.dumps(body).encode()
            try:
                self.send_response(code); self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data))); self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                record({'type': 'client_disconnected'})

        def do_GET(self):
            self.send(200 if self.path == '/health' else 404, metadata)

        def do_POST(self):
            try:
                size = int(self.headers.get('Content-Length', 0))
                if not 0 < size <= 250000:
                    return self.send(400, {'error': 'Invalid body size'})
                body = json.loads(self.rfile.read(size))
                if self.path == '/control/generation':
                    identity = body['generation_id']
                    if not isinstance(identity, str) or not identity:
                        return self.send(400, {'error': 'Expected a generation ID'})
                    with registry_lock:
                        if identity in generations:
                            return self.send(409, {'error': 'Generation ID is already reserved'})
                        generations[identity] = Generation()
                    return self.send(200, {'generation_id': identity})
                if self.path == '/control/cancel':
                    identity = body['generation_id']
                    with registry_lock: generation = generations.pop(identity, None)
                    # Removing the reservation also prevents a delayed request
                    # from starting. An admitted request retains this object.
                    if generation is not None: generation.cancel()
                    return self.send(200, {'generation_id': identity, 'stopped': True})
                if self.path == '/control/seed':
                    seed = body.get('seed')
                    if type(seed) is not int or not 0 <= seed < 2**31:
                        return self.send(400, {'error': 'Invalid seed'})
                    with model_lock: reset_seed(seed)
                    return self.send(200, {'seed': seed})
                if self.path != '/v1/chat/completions':
                    return self.send(404, {'error': 'Unknown path'})
                if body['model'] != metadata['model'] or body.get('parallel_tool_calls') is not False:
                    return self.send(400, {'error': 'Wrong model or unsupported parallel mode'})
                identity = self.headers.get('X-AIMC-Generation-ID')
                with registry_lock:
                    generation = generations.get(identity) if identity else Generation()
                    if generation is None or generation.claimed:
                        return self.send(409, {'error': 'Generation reservation is unavailable'})
                    generation.claimed = True
                try:
                    with model_lock:
                        if not generation.start():
                            return self.send(409, {'error': 'Generation cancelled'})
                        try: response = complete(body, generation.cancelled)
                        finally: generation.finish()
                    if generation.cancelled.is_set():
                        record({'type': 'generation_cancelled', 'generation_id': identity})
                        return self.send(409, {'error': 'Generation cancelled'})
                    self.send(200, response)
                finally:
                    if identity:
                        with registry_lock: generations.pop(identity, None)
            except InvalidGenerationRequest as error:
                self.send(400, {'error': str(error)})
            except Exception as error:
                record({'type': 'error', 'error': repr(error)})
                self.send(500, {'error': type(error).__name__})

    server = ThreadingHTTPServer(address, Handler)
    server.daemon_threads = False
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=['Qwen/Qwen3-4B-Instruct-2507', 'Qwen/Qwen3.5-4B', 'Qwen/Qwen3.5-9B', 'Qwen/Qwen3.5-0.8B'])
    parser.add_argument('--revision', required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--family', required=True, choices=['qwen3', 'qwen35'])
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--seed', type=int, default=101)
    parser.add_argument('--max-context', type=int, default=8192)
    parser.add_argument('--max-generation-seconds', type=float, default=110)
    parser.add_argument('--log', type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.max_generation_seconds <= 110:
        parser.error('Generation time must be between 1 and 110 seconds')
    verify_model(args.model, args.revision, args.family, args.model_dir)
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForImageTextToText, set_seed
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
    loader = AutoModelForCausalLM if args.family == 'qwen3' else AutoModelForImageTextToText
    model = loader.from_pretrained(args.model_dir, local_files_only=True, dtype=torch.bfloat16,
                                  device_map='cuda:0', attn_implementation='sdpa', trust_remote_code=False)
    model.eval()
    model.requires_grad_(False)
    stop_ids = eos_ids(model.generation_config.eos_token_id, tokenizer.eos_token_id,
                      tokenizer.convert_tokens_to_ids('<|im_end|>'))
    args.log.parent.mkdir(parents=True, exist_ok=True)
    log = args.log.open('x', encoding='utf-8')
    metadata = {'model': args.model, 'revision': args.revision, 'family': args.family,
                'torch': torch.__version__, 'transformers': transformers.__version__, 'dtype': 'bfloat16',
                'device': torch.cuda.get_device_name(0), 'max_context_tokens': args.max_context,
                'eos_token_ids': stop_ids,
                'max_generation_seconds': args.max_generation_seconds,
                'base_weights_verified': True, 'thinking': False, 'temperature': 0.7, 'top_p': 0.8, 'top_k': 20,
                'schema_enforcement': 'game tool validator; no constrained decoding', 'training': False}
    log_lock = threading.Lock()
    def record(value):
        with log_lock:
            log.write(json.dumps({'time': time.time(), **value}, ensure_ascii=False) + '\n'); log.flush()
    record({'type': 'loaded', **metadata})
    counter = 0

    def reset_seed(seed):
        nonlocal counter
        args.seed = seed; counter = 0
        record({'type': 'seed_reset', 'seed': seed})

    def complete(body, cancelled):
        nonlocal counter
        from transformers import StoppingCriteria, StoppingCriteriaList
        class Cancelled(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs): return cancelled.is_set()
        stopping = StoppingCriteriaList([Cancelled()])
        started = time.monotonic()
        try:
            # Tokenizer templates expect deserialized historical tool arguments.
            messages = json.loads(json.dumps(body['messages']))
            for message in messages:
                for call in message.get('tool_calls', []):
                    if isinstance(call['function']['arguments'], str):
                        call['function']['arguments'] = json.loads(call['function']['arguments'])
            inputs = tokenizer.apply_chat_template(messages, tools=body.get('tools', []), tokenize=True,
                add_generation_prompt=True, enable_thinking=False, return_dict=True, return_tensors='pt').to('cuda:0')
            if cancelled.is_set(): return None
            prompt_tokens = inputs['input_ids'].shape[1]
            limit = body.get('max_completion_tokens', 1024)
            if not isinstance(limit, int) or not 1 <= limit <= 1024 or prompt_tokens + limit > args.max_context:
                record({'type': 'request_rejected', 'reason': 'context_or_completion_limit',
                        'prompt_tokens': prompt_tokens, 'completion_limit': limit})
                raise InvalidGenerationRequest('Context or completion limit exceeded')
            seed = args.seed + counter
            counter += 1
            set_seed(seed)
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                result = model.generate(**inputs, max_new_tokens=limit, do_sample=True, temperature=0.7,
                    top_p=0.8, top_k=20, repetition_penalty=1.0, max_time=args.max_generation_seconds,
                    eos_token_id=stop_ids,
                    pad_token_id=tokenizer.eos_token_id, stopping_criteria=stopping)
            if cancelled.is_set(): return None
            output = result[0, prompt_tokens:]
            raw = tokenizer.decode(output, skip_special_tokens=False)
            text = tokenizer.decode(output, skip_special_tokens=True)
            # Non-thinking templates may still emit an empty thinking prefix.
            if '<think>' in text or '</think>' in text:
                text = text.split('</think>', 1)[-1].strip() if '</think>' in text else text
            parse_error = None
            try:
                message = parse_tools(text, args.family, body.get('tools', []))
            except (ValueError, KeyError, TypeError) as error:
                parse_error = str(error)
                message = {'role': 'assistant', 'content': text}
            usage = {'prompt_tokens': prompt_tokens, 'completion_tokens': len(output),
                     'total_tokens': prompt_tokens + len(output)}
            response_id = 'local_' + uuid.uuid4().hex
            record({'type': 'generation', 'id': response_id, 'seed': seed, 'raw': raw,
                    'parse_error': parse_error, 'usage': usage, 'wall_s': time.monotonic() - started,
                    'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                    'eos_reached': int(output[-1]) in stop_ids})
            return {'id': response_id, 'model': args.model, 'choices': [{'message': message}], 'usage': usage}
        finally:
            if cancelled.is_set(): torch.cuda.synchronize()

    print(json.dumps({'ready': True, **metadata}), flush=True)
    with create_server(('127.0.0.1', args.port), complete, reset_seed, metadata, record) as server:
        server.serve_forever()


if __name__ == '__main__':
    main()
