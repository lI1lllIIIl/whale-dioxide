"""Recount frame deadlines and the ten executed actions from the actual game trace."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics

from training.interrupt_metrics import atomic_json


def pct(values,q):
    return sorted(values)[math.ceil(len(values)*q)-1] if values else None


def audit(paths):
    latency=[]; reads=[]; outcomes=Counter(); lengths=[];forced_gaps=[]
    ticks=0;seconds=0.; worst100=100; longest_missed=0; packet_actions=Counter()
    deaths=kills=0; damage=0.
    for path in paths:
        trace=[json.loads(s) for s in path.read_text().splitlines()]
        assert len(trace)==json.loads((path.parent/'summary.json').read_text())['ticks']
        window=[];history=['<nop>']*10; streak=0
        seconds+=(trace[-1]['end']-trace[0]['start'])/1000
        for i,s in enumerate(trace):
            assert s['tick']==i and s['history']==history
            forced=s['forced']
            history=[*history[1:],s['action']]
            if forced:
                assert s['action']=='<nop>' and s['lp'] is None
                forced_gaps.append(s['end']-s['start'])
            else:
                assert s['lp']==s['prediction']['lp'] and s['a']==s['prediction']['a']
                latency.append(s['latency'])
            assert s['end']>=s['start'] and (forced or s['latency']>=0)
            streak=streak+1 if forced else 0;longest_missed=max(longest_missed,streak)
            window.append(int(not forced))
            if len(window)>=100:worst100=min(worst100,sum(window[-100:]))
            outcomes[s['action']]+=1;packet_actions[s['dispatch']]+=1;reads.append(s['read_ms'])
            lengths.append(len(s['ids']));deaths+=s['dead'];kills+=s['kills'];damage+=s['damage']
        ticks+=len(trace)
    return dict(episodes=len(paths),ticks=ticks,seconds=seconds,callback_hz=ticks/seconds,
          dispatch_hz=len(latency)/seconds,policy_decisions=len(latency),
          ontime=sum(x<50 for x in latency),over_50ms=sum(x>=50 for x in latency),
          forced_nop=len(forced_gaps),forced_tick_interval_under_5ms=sum(x<5 for x in forced_gaps),
          longest_consecutive_forced=longest_missed,worst_sliding_100_issued=worst100,
          latency_ms=dict(p50=statistics.median(latency),p95=pct(latency,.95),p99=pct(latency,.99),max=max(latency)),
          map_entities_read_p95_ms=pct(reads,.95),tokens=[min(lengths),max(lengths)],
          protocol_history_checked=ticks,actions=dict(outcomes),dispatch=dict(packet_actions),
          deaths=deaths,kills=kills,damage=damage)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('path',type=Path);d=p.parse_args().path
    result={stage:audit(sorted(d.glob(f'{stage}-*/trajectory.jsonl'))) for stage in ('train','post')}
    print(json.dumps(result,ensure_ascii=False))
    atomic_json(d/'tick-audit.json',result)

