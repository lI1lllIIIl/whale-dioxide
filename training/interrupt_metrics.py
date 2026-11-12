"""Append-only experiment metrics and real-data SVG learning curves (stdlib only)."""
import csv
import html
import json
import math
from pathlib import Path


def atomic_json(path, value):
    path=Path(path); temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    temporary.replace(path)


def curve(path, rows, series, title, *, x_key='group', x_label='GRPO group', y_label=None):
    width,height=900,420;left,right,top,bottom=80,30,55,80
    points=[(row[x_key],row[key]) for row in rows for key,_ in series if row.get(key) is not None]
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
         '<rect width="100%" height="100%" fill="white"/>',
         f'<text x="{left}" y="28" font-family="sans-serif" font-size="19">{html.escape(title)}</text>']
    if points:
        xmax=max(1,max(x for x,y in points));lo=min(y for x,y in points);hi=max(y for x,y in points)
        pad=max((hi-lo)*.12,abs(hi)*.05,1e-6);lo-=pad;hi+=pad
        x=lambda n:left+(width-left-right)*n/xmax
        y=lambda n:top+(height-top-bottom)*(hi-n)/(hi-lo)
        for index in range(6):
            value=lo+(hi-lo)*index/5; py=y(value)
            svg.extend([f'<path d="M {left} {py} H {width-right}" stroke="#e5e7eb"/>',f'<text x="{left-8}" y="{py+4}" text-anchor="end" font-family="sans-serif" font-size="12">{value:.4g}</text>'])
        for i,(key,color) in enumerate(series):
            values=[(r[x_key],r.get(key)) for r in rows]
            # Missing optimizer values create gaps; they are never fabricated zeros.
            segment=[]
            for gx,gy in values+[(0,None)]:
                if gy is None:
                    if segment: svg.append(f'<polyline points="{" ".join(segment)}" fill="none" stroke="{color}" stroke-width="2"/>')
                    segment=[];continue
                segment.append(f'{x(gx):.2f},{y(gy):.2f}')
                svg.append(f'<circle cx="{x(gx):.2f}" cy="{y(gy):.2f}" r="3" fill="{color}"><title>{html.escape(x_key)} {gx}: {gy:.8g}</title></circle>')
            svg.append(f'<text x="{left+i*190}" y="{height-12}" fill="{color}" font-family="sans-serif" font-size="13">{html.escape(key)}</text>')
        for gx in sorted({p[0] for p in points}):
            svg.append(f'<text x="{x(gx)}" y="{height-bottom+22}" text-anchor="middle" font-family="sans-serif" font-size="12">{gx:g}</text>')
        svg.append(f'<text x="{width/2}" y="{height-35}" text-anchor="middle" font-family="sans-serif" font-size="13">{html.escape(x_label)}</text>')
        if y_label:
            svg.append(f'<text transform="translate(19,{(top+height-bottom)/2}) rotate(-90)" text-anchor="middle" font-family="sans-serif" font-size="13">{html.escape(y_label)}</text>')
    else:
        svg.append('<text x="80" y="180" font-family="sans-serif">Waiting for a complete group; no measurements yet.</text>')
    svg.append('</svg>');temporary=Path(str(path)+'.tmp');temporary.write_text('\n'.join(svg));temporary.replace(path)


def write_metrics(directory, rows):
    directory=Path(directory)
    columns=['group','algorithm','policy_version_before','policy_version_after','reward_mean','reward_min','reward_max','reward_std','success_rate','deaths','kills','health_lost','loss','value_loss','value_explained_variance','optimizer_steps','gradient_norm','approx_kl','clip_fraction','elapsed_seconds']
    path=directory/'metrics.csv';temporary=directory/'metrics.csv.tmp'
    with temporary.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        writer.writerows({key:row.get(key) for key in columns} for row in rows)
    temporary.replace(path)
    curve(directory/'reward.svg',rows,[('reward_mean','#2563eb'),('reward_min','#dc2626'),('reward_max','#16a34a')],'Interrupt GRPO: observed episode reward')
    curve(directory/'loss.svg',rows,[('loss','#7c3aed')],'Interrupt GRPO: actor loss (actual optimizer objective)')
    (directory/'curves.html').write_text('<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="30"><title>Interrupt GRPO curves</title><style>body{font-family:sans-serif;max-width:1000px;margin:30px auto}img{width:100%}</style><h1>Interrupt GRPO</h1><p>Recorded measurements only. Refreshes every 30 seconds. A missing loss means no optimizer step; training reward alone does not establish generalization.</p><img src="reward.svg"><img src="loss.svg"><p><a href="metrics.csv">metrics.csv</a> · <a href="manifest.json">run manifest</a></p>')
    if rows and (directory/f'group-{rows[-1]["group"]:04d}'/'update.json').is_file():
        write_training_progress(directory,rows)


def write_training_progress(directory, rows):
    """Expand saved optimizer updates; reward belongs to the sampling policy.

    Historical per-update timestamps were not recorded. Only group-completion
    times are exported; no per-step time or reward samples are interpolated.
    """
    directory=Path(directory);steps=[];reward=[]
    name=rows[-1].get('algorithm','grpo').upper()
    for row in rows:
        update=json.loads((directory/f'group-{row["group"]:04d}'/'update.json').read_text())
        updates=update.get('updates',[])
        if len(updates)!=row['optimizer_steps'] or row['policy_version_after']!=row['policy_version_before']+len(updates):
            raise ValueError('Optimizer logs disagree with policy-version boundaries')
        for offset,raw in enumerate(updates,1):
            steps.append(dict(global_step=row['policy_version_before']+offset,group=row['group'],
                              epoch=raw['epoch'],loss=raw['actor_loss'],gradient_norm=raw['gradient_norm'],
                              value_loss=raw.get('value_loss') if row.get('algorithm')=='ppo' else None,
                              approx_kl=raw['approx_kl'],reference_kl=raw['reference_kl'],clip_fraction=raw['clip_fraction']))
        reward.append(dict(sampling_policy_step=row['policy_version_before'],group=row['group'],
                           **{key:row[key] for key in ('reward_mean','reward_min','reward_max','reward_std','success_rate','elapsed_seconds')}))
    for filename,values,columns in [
        ('optimizer-steps.csv',steps,['global_step','group','epoch','loss','value_loss','gradient_norm','approx_kl','reference_kl','clip_fraction']),
        ('reward-progress.csv',reward,['sampling_policy_step','group','reward_mean','reward_min','reward_max','reward_std','success_rate','elapsed_seconds'])]:
        path=directory/filename;temporary=Path(str(path)+'.tmp')
        with temporary.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(values)
        temporary.replace(path)
    curve(directory/'loss-steps.svg',steps,[('loss','#7c3aed')],
          f'{name} actor loss: every optimizer update',x_key='global_step',
          x_label='Optimizer global step',y_label='Actor loss including KL')
    curve(directory/'reward-progress.svg',reward,[('reward_mean','#2563eb'),('reward_min','#dc2626'),('reward_max','#16a34a')],
          'Training reward: observed trajectories per sampling policy',x_key='sampling_policy_step',
          x_label='Completed optimizer steps when trajectories were sampled',y_label='Episode reward')
    critic=''
    if any(s['value_loss'] is not None for s in steps):
        curve(directory/'value-loss-steps.svg',steps,[('value_loss','#d97706')],
            'PPO critic loss: every optimizer update',x_key='global_step',x_label='Optimizer global step',y_label='Value loss')
        critic='<img src="value-loss-steps.svg">'
    (directory/'curves.html').write_text(f'<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="30"><title>Interrupt {name} training progress</title><style>body{{font-family:sans-serif;max-width:1000px;margin:30px auto}}img{{width:100%}}</style><h1>Interrupt {name} training progress</h1>'
        f'<p>{len(steps)} optimizer updates · {len(rows)} sampling groups · {rows[-1]["elapsed_seconds"]/60:.2f} minutes elapsed at last group completion</p>'
        '<img src="loss-steps.svg">'+critic+'<img src="reward-progress.svg"><p>Loss: one recorded optimizer objective per step. Reward: observed trajectories at the policy version that generated them. No reward was measured for the final updated policy unless separately evaluated.</p>'
        '<p><a href="optimizer-steps.csv">Optimizer step data</a> · <a href="reward-progress.csv">Reward data</a> · <a href="metrics.csv">Group summary</a></p>')
    return steps,reward
