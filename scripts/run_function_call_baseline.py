#!/usr/bin/env python3
"""Evaluate frozen policies sequentially through the same HFPolicy used by GRPO.

No HTTP server, optimizer or training is started. Every child owns and closes
its optional game environment. Historical BF16 HTTP results remain unchanged.
"""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag',required=True)
    parser.add_argument('--only-live',action='store_true')
    parser.add_argument('--live-case',choices=['craft','equip','find','navigate','collect','place'])
    parser.add_argument('--validate',action='store_true')
    args=parser.parse_args()
    if not args.tag.replace('-','').isalnum(): raise ValueError('Use an alphanumeric tag')
    for model in ['qwen3','qwen35']:
        output=ROOT/'runs'/f'function-call-{model}-{args.tag}'
        command=[sys.executable,'-u','scripts/evaluate_function_calls.py','--model',model,
                 '--policy',f'configs/policy/{model}.json','--output',str(output),'--live']
        if args.only_live: command.append('--only-live')
        if args.live_case: command.extend(['--live-case',args.live_case])
        if args.validate: command.append('--validate')
        subprocess.run(command,cwd=ROOT,check=True)


if __name__=='__main__': main()
