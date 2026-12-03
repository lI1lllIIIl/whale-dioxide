"""Stitch complete Day-1 fresh-spawn -> the_nether natural trajectories from checkpoint lineage.

For every terminal Nether-entered natural world run, traces `source_ckpt` -> `meta.json` back to
the original fresh-seed spawn, slices each parent segment's raw `events.jsonl` at the exact
`saved_utc` checkpoint snapshot timestamp (checking position continuity across every seam!),
and writes a complete stitched full-episode `events.jsonl` + `lineage.json` BEFORE SFT filtering.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def _parse_iso_utc(ts: str | None) -> float | None:
    if not ts or not isinstance(ts, str):
        return None
    try:
        return datetime.fromisoformat(ts.replace('Z', '+00:00')).timestamp()
    except Exception:
        return None


def _last_obs_pos(events: list[dict]) -> dict | None:
    for ev in reversed(events):
        if ev.get('type') == 'game_tool_result' and (ev.get('data') or {}).get('tool') == 'observe':
            r = ((ev.get('data') or {}).get('data') or {}).get('result')
            if isinstance(r, dict) and 'position' in r:
                return r
    return None


def _first_obs_pos(events: list[dict]) -> dict | None:
    for ev in events:
        if ev.get('type') == 'game_tool_result' and (ev.get('data') or {}).get('tool') == 'observe':
            r = ((ev.get('data') or {}).get('data') or {}).get('result')
            if isinstance(r, dict) and 'position' in r:
                return r
    return None


def _resolve_chain(terminal_world_dir: Path, source_ckpt_dir: Path) -> list[dict]:
    """Return ordered list of segments from FRESH spawn -> terminal Nether world."""
    chain_rev = [{
        'stage': 'terminal_nether',
        'world_dir': terminal_world_dir,
        'cutoff_utc': None,
        'ckpt_name': None,
    }]
    cur_ckpt = source_ckpt_dir
    seen = set()
    while cur_ckpt is not None:
        cur_ckpt = cur_ckpt.resolve()
        if str(cur_ckpt) in seen:
            break
        seen.add(str(cur_ckpt))
        meta_path = cur_ckpt / 'meta.json'
        if not meta_path.is_file():
            raise FileNotFoundError(f'Missing meta.json in {cur_ckpt}')
        meta = json.loads(meta_path.read_text())
        wdir = Path(meta['run_dir']) / str(meta['tag'])
        if not (wdir / 'events.jsonl').is_file():
            raise FileNotFoundError(f'Missing events.jsonl for {cur_ckpt.name}: {wdir}')
        chain_rev.append({
            'stage': str(meta.get('milestone') or cur_ckpt.name),
            'ckpt_name': cur_ckpt.name,
            'world_dir': wdir,
            'cutoff_utc': float(meta['saved_utc']) if meta.get('saved_utc') is not None else None,
            'seed': meta.get('seed'),
            'advancement': meta.get('advancement'),
        })
        src = meta.get('source_ckpt')
        cur_ckpt = Path(src) if src else None
    chain = list(reversed(chain_rev))
    return chain


def stitch_episode(name: str, terminal_world_dir: Path, source_ckpt_dir: Path, out_root: Path) -> dict:
    chain = _resolve_chain(terminal_world_dir, source_ckpt_dir)
    out_dir = out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_events_path = out_dir / 'events.jsonl'

    stitched_count = 0
    seg_reports = []
    prev_end_pos = None

    with out_events_path.open('w', encoding='utf-8') as outf:
        for seg_idx, seg in enumerate(chain):
            ev_path = seg['world_dir'] / 'events.jsonl'
            cutoff = seg['cutoff_utc']
            kept: list[dict] = []
            for raw_line in ev_path.open(encoding='utf-8', errors='replace'):
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                try:
                    ev = json.loads(raw_line)
                except Exception:
                    continue
                if cutoff is not None:
                    ts_val = _parse_iso_utc(ev.get('timestamp'))
                    # Allow +1.5s tolerance matching save-all flush delay in _snapshot_world_safe
                    if ts_val is not None and ts_val > cutoff + 1.5:
                        break
                ev['_stitched_segment'] = seg_idx
                ev['_stitched_stage'] = seg['stage']
                kept.append(ev)
                outf.write(json.dumps(ev, ensure_ascii=True) + '\n')
            stitched_count += len(kept)

            first_obs = _first_obs_pos(kept)
            last_obs = _last_obs_pos(kept)
            first_pos = first_obs.get('position') if isinstance(first_obs, dict) else None
            last_pos = last_obs.get('position') if isinstance(last_obs, dict) else None
            seam_gap = None
            if prev_end_pos and first_pos:
                seam_gap = round(
                    ((float(first_pos['x']) - float(prev_end_pos['x'])) ** 2
                     + (float(first_pos['y']) - float(prev_end_pos['y'])) ** 2
                     + (float(first_pos['z']) - float(prev_end_pos['z'])) ** 2) ** 0.5,
                    2,
                )
            prev_end_pos = last_pos
            seg_reports.append({
                'segment': seg_idx,
                'stage': seg['stage'],
                'ckpt_name': seg.get('ckpt_name'),
                'source_world_dir': str(seg['world_dir']),
                'cutoff_utc': cutoff,
                'events_kept': len(kept),
                'start_pos': first_pos,
                'end_pos': last_pos,
                'end_dim': last_obs.get('dimension') if isinstance(last_obs, dict) else None,
                'seam_gap_blocks': seam_gap,
            })

    # Copy terminal config.json if present (for seed metadata compatibility with curator!)
    src_cfg = terminal_world_dir / 'config.json'
    if src_cfg.is_file():
        (out_dir / 'config.json').write_text(src_cfg.read_text(), encoding='utf-8')

    lineage = {
        'episode_name': name,
        'seed': next((s.get('seed') for s in chain if s.get('seed') is not None), None),
        'provenance': 'stitched_natural_full_episode',
        'total_segments': len(chain),
        'total_events': stitched_count,
        'events_bytes': out_events_path.stat().st_size,
        'segments': seg_reports,
    }
    (out_dir / 'lineage.json').write_text(json.dumps(lineage, indent=2) + '\n', encoding='utf-8')
    return lineage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--episode', action='append', nargs=3, metavar=('NAME', 'TERMINAL_WORLD_DIR', 'SOURCE_CKPT_DIR'), required=True)
    args = ap.parse_args()

    out_root = args.out_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    summaries = []
    for name, wdir, ckpt in args.episode:
        summaries.append(stitch_episode(name, Path(wdir).resolve(), Path(ckpt).resolve(), out_root))
    (out_root / 'stitched_index.json').write_text(json.dumps(summaries, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    main()
