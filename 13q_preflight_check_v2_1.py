#!/usr/bin/env python3
"""Phase 8C strict preflight + actual pilot inference; never launches full evaluation."""
import argparse, subprocess, sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True,choices=['classifier','yolo_pretrained','yolo_scratch','mamba_yolo','detectors'])
    a=p.parse_args();script=Path(__file__).resolve().with_name('13q_phase8c_composite_evaluation_v2_1.py')
    models=('yolo_pretrained','yolo_scratch','mamba_yolo') if a.model=='detectors' else (a.model,)
    for model in models:
        print(f'=== STRICT PREFLIGHT + PILOT: {model} ===',flush=True)
        subprocess.run([sys.executable,str(script),'--model',model,'--stage','pilot'],check=True)
    print('PILOT PASS for: '+', '.join(models)+'; review artifacts before any full run.',flush=True)
    return 0
if __name__=='__main__':sys.exit(main())
