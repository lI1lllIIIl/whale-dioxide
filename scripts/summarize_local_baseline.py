#!/usr/bin/env python3
"""Aggregate the six finalized episodes, retaining failures and provenance checks."""
import collections
import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def main():
    destination = ROOT / 'runs/local-baseline-comparison-20261031'
    if destination.exists():
        raise RuntimeError('Refusing to overwrite an existing comparison')
    rows = []
    source_hashes = []
    for model in ['qwen3', 'qwen35']:
        for seed in [101, 102, 103]:
            tag = 'v2' if model == 'qwen3' else 'v4'
            directory = ROOT / 'runs' / f'baseline-{model}-s{seed}-{tag}'
            manifest = json.loads((directory / 'manifest.json').read_text())
            if manifest['status'] not in ['completed', 'failed', 'interrupted']:
                raise RuntimeError('Episode has not finalized: ' + str(directory))
            result = json.loads((directory / 'result.json').read_text())
            runtime = json.loads((directory / 'model-runtime.json').read_text())
            events = [json.loads(line) for line in (directory / 'events.jsonl').read_text().splitlines()]
            generations = [json.loads(line) for line in (directory / 'logs/model-generations.jsonl').read_text().splitlines()]
            responses = [event['data'] for event in events if event['type'] == 'model_response']
            tools = [event['data'] for event in events if event['type'] == 'tool_result']
            errors = collections.Counter(tool.get('error', {}).get('code', 'unknown') for tool in tools if tool['status'] != 'succeeded')
            critical = {name: sha for name, sha in manifest['workspace_snapshot']['files_sha256'].items()
                        if name.startswith('src/') or name in ['configs/local-model-baseline.json',
                        'scripts/baseline_fixture.py']}
            source_hashes.append(critical)
            rows.append({'run_id': directory.name, 'model': model, 'seed': seed,
                         'status': manifest['status'], 'success': result['success'], 'reason': result['reason'],
                         'wall_seconds': result['wall_ms'] / 1000, 'model_calls': result['model_calls'],
                         'tool_calls': result['tool_calls'], 'tool_errors': dict(errors),
                         'prompt_tokens': sum(reply.get('usage', {}).get('prompt_tokens', 0) for reply in generations),
                         'completion_tokens': sum(reply.get('usage', {}).get('completion_tokens', 0) for reply in generations),
                         'inference_seconds': sum(reply.get('wall_s', 0) for reply in generations),
                         'parse_errors': sum(bool(reply.get('parse_error')) for reply in generations),
                         'truncated_generations': sum(reply.get('eos_reached') is False for reply in generations if reply['type'] == 'generation'),
                         'peak_torch_allocated_bytes': max((reply.get('peak_allocated_bytes', 0) for reply in generations), default=0),
                         'initial_state': result['initial_state'], 'final_inventory': (result['final_state'] or {}).get('inventory'),
                         'ending': result['ending'], 'score_evidence': result['evidence'],
                         'fixture_manifest_sha256': runtime['fixture_manifest_sha256'],
                         'native_adapter_sha256': manifest['workspace_snapshot']['files_sha256']['scripts/local_model_server.py'],
                         'inference_settings': {key: runtime['model_server'][key] for key in
                             ['dtype', 'thinking', 'temperature', 'top_p', 'top_k', 'max_context_tokens']},
                         'model_revision': runtime['model_server']['revision']})
    assert all(value == source_hashes[0] for value in source_hashes), 'Critical evaluation source differs between episodes'
    assert len({row['fixture_manifest_sha256'] for row in rows}) == 1, 'Fixture snapshot differs'
    assert all(row['inference_settings'] == rows[0]['inference_settings'] for row in rows), 'Sampling or budget differs'
    initial = lambda row: {key: row['initial_state'][key] for key in ['version', 'dimension', 'position', 'health', 'food', 'inventory', 'time_of_day']}
    assert all(initial(row) == initial(rows[0]) for row in rows), 'Initial player or world observation differs'
    def qwen3_json_branch(text):
        tree = ast.parse(text)
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'parse_tools')
        branch = next(node for node in ast.walk(function) if isinstance(node, ast.If) and ast.unparse(node.test) == "family == 'qwen3'")
        return ast.dump(ast.Module(body=branch.body, type_ignores=[]), include_attributes=False)
    with ZipFile(ROOT / 'runs/baseline-qwen3-s101-v2/workspace-source.zip') as archive:
        older = archive.read('aimc/scripts/local_model_server.py').decode()
    with ZipFile(ROOT / 'runs/baseline-qwen35-s101-v4/workspace-source.zip') as archive:
        newer = archive.read('aimc/scripts/local_model_server.py').decode()
    assert qwen3_json_branch(older) == qwen3_json_branch(newer), 'Qwen3 parser changed'
    checkpoint = ROOT / 'models/Qwen3-4B-Instruct-2507/cdbee75f17c01a7cc42f958dc650907174af0554/generation_config.json'
    assert json.loads(checkpoint.read_text())['eos_token_id'] == [151645, 151643], 'Unexpected Qwen3 default EOS'
    summary = {}
    for model in ['qwen3', 'qwen35']:
        selected = [row for row in rows if row['model'] == model]
        summary[model] = {'successes': sum(row['success'] is True for row in selected), 'episodes': len(selected),
                          'mean_wall_seconds': statistics.mean(row['wall_seconds'] for row in selected),
                          'mean_model_calls': statistics.mean(row['model_calls'] for row in selected),
                          'total_prompt_tokens': sum(row['prompt_tokens'] for row in selected),
                          'total_completion_tokens': sum(row['completion_tokens'] for row in selected),
                          'tool_errors': dict(sum((collections.Counter(row['tool_errors']) for row in selected), collections.Counter()))}
    document = {'created_at_utc': datetime.now(timezone.utc).isoformat(), 'summary': summary, 'episodes': rows,
                'checks': {'same_game_and_agent_source': True, 'same_inference_settings': True,
                           'same_fixture_snapshot': True, 'same_initial_observation': True,
                           'qwen3_json_branch_unchanged': True, 'qwen3_effective_eos_unchanged': True},
                'adapter_note': 'Qwen3.5 v4 fixes native None/null decoding and adds tokenizer ChatML EOS. Qwen3 JSON parsing and its effective EOS list are unchanged.',
                'excluded_diagnostics': ['baseline-qwen3-s101-v1', 'baseline-qwen3-s102-v1',
                                         'baseline-qwen35-s101-v2', 'baseline-qwen35-s102-v2',
                                         'baseline-qwen35-s101-v3', 'baseline-qwen35-s102-v3', 'baseline-qwen35-s103-v3'],
                'calibration_pass': 'baseline-script-20261031-v4', 'training': False}
    destination.mkdir(exist_ok=False)
    (destination / 'results.json').write_text(json.dumps(document, ensure_ascii=False, indent=2) + '\n')
    lines = ['# 本地模型初始基线 · 2026-10-31', '',
             '任务：在平坦原木平台上，从空背包出发，采集原木并制作至少一个新增工作台。', '',
             '两个模型各 3 局，恢复同一份已校验的独立世界快照。BF16、未做本项目的专项训练、关闭思考模式；'
             'temperature=0.7、top_p=0.8、top_k=20，种子 101/102/103，每次请求使用该局种子加请求序号。'
             '每局最多 32 轮、600 秒；每次最多输出 1024 tokens；服务上下文上限 16384 tokens，'
             'agent 上下文仍受 32000 字符和最近 4 轮限制。使用 Transformers/SDPA 和各模型官方工具模板，'
             '没有约束解码，工具参数由游戏执行层验证。', '',
             '## 正式结果', '']
    for model, label in [('qwen3', 'Qwen3-4B-Instruct-2507'), ('qwen35', 'Qwen3.5-4B')]:
        values = summary[model]
        lines += [f"### {label}", '', f"成功 {values['successes']}/{values['episodes']}；平均耗时 {values['mean_wall_seconds']:.1f} 秒；"
                  f"平均模型请求 {values['mean_model_calls']:.1f} 次。", '']
        for row in rows:
            if row['model'] == model:
                outcome = '成功' if row['success'] is True else '未成功'
                lines.append(f"- [{row['run_id']}]({ROOT / 'runs' / row['run_id'] / 'report.md'})：{outcome}，"
                             f"{row['wall_seconds']:.1f} 秒，结束原因 `{row['reason']}`，"
                             f"工具错误 {json.dumps(row['tool_errors'], ensure_ascii=False)}；最终背包 "
                             f"`{json.dumps(row['final_inventory'], ensure_ascii=False)}`。")
        lines += ['']
    lines += ['## 验收与范围', '',
              '公共游戏、agent、工具和评测配置源码哈希、采样设置、世界快照哈希及初始位置/背包/生命/食物/时间一致性检查均通过。'
              '成功由游戏背包工作台新增量判定，不采信模型宣称。完整结果、tokens、原始输出解析错误、'
              '显存张量峰值和轨迹索引保存在本目录 results.json 和各局 logs/model-generations.jsonl。', '',
              '手写链 baseline-script-20261031-v4 已完成原木→木板→工作台，单局验收不代表全部技能或所有网络条件可靠。'
              '此前执行层调试记录 v1/v2/v3 均保留，分别暴露拾取位置与重复合成同步问题；修复在两个正式模型评测中相同。', '',
              '两局 Qwen3 诊断记录 baseline-qwen3-s101-v1、baseline-qwen3-s102-v1 不计入正式 3 局：'
              '前者为任务失败，后者因 8K 推理上下文上限不匹配中断。随后统一 16K 并重新执行全部正式局；未针对模型表现调整提示词。', '',
              'Qwen3.5 的 s101-v2、s102-v2 同样排除：官方原生模板会把空值序列化为 None，初版 XML 解析器未兼容，'
              's101 因此漏掉工作台合成调用；s102 在确认此问题后主动停止服务，中断记为 model_connection_error。'
              'v3 重测时进一步发现默认 EOS 仅含 endoftext，而 tokenizer 的 ChatML im_end 没有加入，'
              '会跨对话回合继续生成。v3 三局均保留为诊断，不计入最终结果，包括其中的成功局。'
              '最终 v4 兼容 None/null，并显式联合模型与 tokenizer 的停止符，再重新执行三局。'
              'Qwen3 JSON 分支 AST 一致，实际 EOS 列表始终为 [151645,151643]；Qwen3.5 最终为 [248044,248046]。'
              '各局保留实际适配器哈希，没有声称两个适配器文件版本完全相同。', '',
              '只有一个简化场景和每模型 3 个采样种子，不能推断自然地形探索、通关能力或统计显著的模型优劣。'
              '世界快照固定不等于所有服务端随机过程完全确定；两模型原生模板和 tokenizer 不同，实际输入 token 数不同。'
              '耗时是当前 Transformers 实现下的观测值，不代表优化推理引擎的性能。没有调用付费 API、更新权重或启动 RL。', '']
    lines += ['Qwen3.5 当前使用未安装 causal_conv1d / flash-linear-attention 时的 PyTorch 参考路径；'
              '两个架构的内核优化程度不同，不能据此公平比较模型推理速度。', '',
              '本轮表现建议：先以 Qwen3.5-4B 作为后续推理基线。它仍会错误命名、误判合成需求或过量制作；'
              '下一步先扩大任务与初态、统计错误恢复和资源效率，再决定训练方案。', '']
    (destination / 'report.md').write_text('\n'.join(lines))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
