"""Batch-one Qwen action latency. Run from the AIMC root with the run-local deps on PYTHONPATH."""
import argparse
import json
import math
import statistics
import time
from pathlib import Path

START = time.perf_counter()
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

ROOT = Path.cwd()
OUT = Path(__file__).resolve().parent
REV = "2fc06364715b967f1860aea9cf38778875588b17"
MODEL = ROOT / "models/Qwen3.5-0.8B" / REV
SLOTS = "ABCDEFGH"
DIRECTIONS = "东西南北"
ACTIONS = ([f"<向{d}>" for d in DIRECTIONS]
           + [f"<{op}{d}{h:+d}>" for op in ("挖", "放") for d in DIRECTIONS for h in (-1, 0, 1)]
           + [f"<攻击{s}>" for s in SLOTS])


def write(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2))


def xyz(point):
    return tuple(point[a] for a in "xyz")


def frame(observation):
    grid = observation["local_map"]
    origin = grid["origin"]
    rows = []
    assert grid["radius"] == 4 and [layer["dy"] for layer in grid["layers"]] == [-1, 0, 1]
    for layer in grid["layers"]:
        assert len(layer["rows"]) == 9 and all(len(row.split()) == 9 for row in layer["rows"])
        rows.append(f'y={layer["dy"]:+d}')
        rows.extend(layer["rows"])
    rows.append("实体 dx dy dz")
    hostiles = [e for e in observation["nearby_entities"] if e["type"] == "hostile"]
    player = xyz(observation["position"])
    hostiles.sort(key=lambda e: (math.dist(xyz(e["position"]), player), e["id"]))
    for slot, e in zip(SLOTS, hostiles):
        offset = [math.floor(x) - o for x, o in zip(xyz(e["position"]), origin)]
        rows.append(f'{slot} {e["name"]} ' + ' '.join(f'{v:+d}' for v in offset))
    rows.append("动作")
    return "\n".join(rows), min(8, len(hostiles))


def corpus():
    cases = []
    seen = set()
    for path in sorted(ROOT.glob("runs/*2026111[78]*/evaluation/world-*/events.jsonl")):
        for lineno, line in enumerate(path.open(), 1):
            if '"type": "interrupt_entered"' not in line[:160]:
                continue
            o = json.loads(line)["data"]["entry_observation"]
            prompt, count = frame(o)
            if prompt not in seen:
                cases.append(dict(source=str(path.relative_to(ROOT)), line=lineno,
                                  observed_at=o["observed_at"], prompt=prompt, slots=count))
                seen.add(prompt)
    assert len(cases) >= 8
    return cases


def summary(rows):
    times = sorted(r["ms"] for r in rows)
    return dict(n=len(rows), p50=statistics.median(times), p95=times[math.ceil(.95*len(times))-1],
                max=max(times), mean=statistics.mean(times))


@torch.inference_mode()
def run(mode):
    torch.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained(MODEL)
    cases = corpus()
    write("frames.json", cases)
    start_load = time.perf_counter()
    model = Qwen3_5ForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16,
                                                            device_map="cuda:0", attn_implementation="sdpa").eval()
    decoder = model.model.language_model
    head = model.lm_head.weight
    old_ids = [tok.encode(t[1:-1], add_special_tokens=False) for t in ACTIONS]
    assert tok.add_tokens(ACTIONS, special_tokens=True) == len(ACTIONS)
    ids = [tok.convert_tokens_to_ids(a) for a in ACTIONS]
    assert all(tok.encode(a, add_special_tokens=False) == [i] for a,i in zip(ACTIONS,ids))
    if max(ids) >= len(head):
        model.resize_token_embeddings(max(ids)+1, mean_resizing=False)
        head = model.lm_head.weight
    # Init the dedicated (untrained) action rows from their names for a reproducible latency-only policy.
    for i, parts in zip(ids, old_ids):
        head[i].copy_(head[parts].float().mean(0))
    pick = torch.tensor(ids, device="cuda")
    small_head = head.index_select(0, pick)
    indices = torch.arange(len(ids), device="cuda")
    write("actions.json", dict(zip(ACTIONS, ids)))
    torch.cuda.synchronize()
    print("loaded", round(time.perf_counter()-start_load,3), flush=True)
    graphs = {}

    def scores(inputs, last, reference):
        if reference:
            full = model(input_ids=inputs, logits_to_keep=1, use_cache=False).logits[0,0]
            return full.index_select(0, pick)
        hidden = decoder(input_ids=inputs, use_cache=False).last_hidden_state[0].index_select(0,last)
        return F.linear(hidden, small_head)[0]

    def selected(logits, limit):
        return logits.masked_fill(indices >= limit, -torch.inf).argmax()

    def bucket(n):
        return math.ceil(n/32)*32

    def capture(width):
        x = torch.zeros((1,width),device="cuda",dtype=torch.long)
        end = torch.tensor([width-1],device="cuda")
        limit = torch.tensor(len(ids),device="cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4): selected(scores(x,end,False),limit)
        torch.cuda.current_stream().wait_stream(stream)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            logits = scores(x,end,False)
            index = selected(logits,limit)
        return g,x,end,limit,index,logits

    def infer(case, how, raw=None):
        start = time.perf_counter()
        prompt, slots = (case["prompt"],case["slots"]) if raw is None else frame(raw)
        seq = tok.encode(prompt, add_special_tokens=False)
        n = len(seq)
        limit = len(ids)-8+slots
        if how == "graph":
            width = bucket(n)
            g,x,end,bound,index,logits = graphs[width]
            packed = torch.tensor(seq + [0]*(width-n) + [n-1,limit], dtype=torch.long)
            batch = packed.to(device="cuda", non_blocking=True)
            x.copy_(batch[:width].view(1,-1))
            end.copy_(batch[width:width+1])
            bound.copy_(batch[-1])
            g.replay()
        else:
            x = torch.tensor(seq,device="cuda").view(1,-1)
            end = torch.tensor([n-1],device="cuda")
            logits = scores(x,end,how=="reference")
            index = selected(logits,limit)
        action = index.item()
        ms = (time.perf_counter()-start)*1000
        return dict(ms=ms,tokens=n,action=ACTIONS[action]), logits

    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, revision=REV,
                  actions=len(ids), frames=len(cases), mode=mode, stats={})
    cold, _ = infer(cases[0],"reference")
    report["first_resident"] = cold
    report["process_to_first_s"] = time.perf_counter()-START
    print("first",cold,flush=True)
    originals = []
    if mode == "fused":
        for c in cases:
            _, values = infer(c,"reference")
            originals.append(values.detach().float().clone())
        from fused import install
        install(decoder)
    methods = ["reference"] if mode == "native" else ["reference","eager","graph"]
    for how in methods:
        if how == "graph":
            t=time.perf_counter()
            for width in sorted({bucket(len(tok.encode(c["prompt"],add_special_tokens=False))) for c in cases}):
                graphs[width]=capture(width)
            torch.cuda.synchronize()
            report["capture_s"]=time.perf_counter()-t
        for c in cases: infer(c,how)
        rows=[]
        for _ in range(3 if mode=="native" else 8):
            for j,c in enumerate(cases):
                row,_=infer(c,how); rows.append(dict(frame=j,**row))
        report["stats"][how]=summary(rows)
        write(f"{mode}-{how}-samples.json",rows)
        print(how,report["stats"][how],flush=True)
        write(f"{mode}-results.json",report)
    if mode != "native":
        checks=[]
        for j,c in enumerate(cases):
            a,ref=infer(c,"reference")
            b,got=infer(c,"graph")
            checks.append(dict(frame=j,same_action=a["action"]==b["action"],
                               max_logit_diff=(ref.float()-got.float()).abs().max().item()))
            if originals:
                checks[-1]["max_diff_from_unfused"]=(originals[j]-got.float()).abs().max().item()
                checks[-1]["same_as_unfused"]=bool(originals[j][:len(ids)-8+c["slots"]].argmax().item()==ACTIONS.index(b["action"]))
        report["checks"]=checks
        raw = []
        for c in cases:
            with open(ROOT/c["source"]) as records:
                event = next(line for number,line in enumerate(records,1) if number==c["line"])
            raw.append(json.loads(event)["data"]["entry_observation"])
        hot=[]
        for _ in range(8):
            for j,c in enumerate(cases):
                row,_=infer(c,"graph",raw[j]); hot.append(dict(frame=j,**row))
        report["stats"]["graph_from_observation"]=summary(hot)
        write(f"{mode}-observation-samples.json",hot)

        paced=[]
        for _ in range(4):
            for j,c in enumerate(cases):
                time.sleep(.2)
                row,_=infer(c,"graph",raw[j]);paced.append(dict(frame=j,**row))
        report["stats"]["graph_200ms_idle"]=summary(paced)
        write(f"{mode}-paced-samples.json",paced)
    write(f"{mode}-results.json",report)
    print("done",report["stats"],flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["native","optimized","fused"])
    run(p.parse_args().mode)

