"""Select the legal labels of the frozen imitation pack for a signed native action scope."""
from collections import Counter
import gzip
import hashlib
import json

from .action_scope import allows_label,stamp
from .retrain_data import read,version_fields
from .retrain_selection import write_once
from .survival_food import PROTOCOL_V3


def prepare(source,out,scope):
    from .policy import FIRST_BLOCK,HANDOFF_ACTIONS
    sig=stamp(scope)
    metadata=read(source.parent/'actor-data.json')
    source_sha=hashlib.sha256(source.read_bytes()).hexdigest()
    if metadata['protocol']!=PROTOCOL_V3 or metadata['sha256']!=source_sha:
        raise ValueError('Scoping requires the signed V3 dataset')
    kept,excluded=[],[]
    groups,history=Counter(),Counter()
    for r in map(json.loads,gzip.decompress(source.read_bytes()).splitlines()):
        a,obs=r['action'],r['observation']
        reason=None
        if not allows_label(a,obs,scope):
            reason='outside_scope'
        elif a.startswith(('<放','<挖')) and not obs['block_mask'] & (1<<(HANDOFF_ACTIONS.index(a)-FIRST_BLOCK)):
            reason='physically_unavailable_block'
        if reason:
            excluded.append({k:r[k] for k in ('site','split','source','episode','tick','action','group')}|dict(reason=reason))
            continue
        kept.append(dict(r,**sig))
        groups[r['split']+'/'+r['group']]+=1
        if any(t.startswith(('<挖','<放')) for t in r['history']):
            history[r['split']]+=1
    dst=out/'actor-examples.jsonl.gz'
    write_once(dst,gzip.compress(b''.join((json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n').encode() for r in kept),mtime=0))
    manifest=dict(protocol=PROTOCOL_V3,**version_fields(PROTOCOL_V3),**sig,sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),
                  source_sha256=source_sha,source_manifest_sha256=hashlib.sha256((source.parent/'actor-data.json').read_bytes()).hexdigest(),
                  groups=dict(groups),retained=len(kept),excluded=excluded,splits=dict(Counter(r['split'] for r in kept)),
                  excluded_by_split_action=dict(Counter(r['split']+'/'+r['action'] for r in excluded)),
                  retained_real_histories_with_past_block_edits=dict(history))
    write_once(out/'actor-data.json',(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode())
    return dst
