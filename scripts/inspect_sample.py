from __future__ import annotations
import argparse, yaml
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset_loader import discover_dataset
from src.inspection_engine import inspect, export

def main() -> None:
 p=argparse.ArgumentParser();p.add_argument('--data',default='AI_sample_CAD');p.add_argument('--sample','--assembly',default='root');p.add_argument('--real-index',type=int,default=0);p.add_argument('--image');p.add_argument('--output',default='outputs/inspection');p.add_argument('--config',default='config.yaml');a=p.parse_args()
 config=yaml.safe_load(open(a.config)) if a.config else {}; samples=discover_dataset(a.data)
 sample=next((x for x in samples if x.identifier==a.sample),None)
 if sample is None: raise SystemExit(f'No sample {a.sample}; choose from {[x.identifier for x in samples]}')
 real=next((x for x in sample.real_paths if x.name==a.image),None) if a.image else sample.real_paths[a.real_index]
 if real is None:raise SystemExit(f'Image {a.image} not found in {sample.identifier}')
 r=inspect(sample,real,config.get('detection',{})|config.get('registration',{})); report=export(r,a.output)
 print(f"Inspection complete: reliable registration={r.registration.reliable}; outputs={a.output}; summary={report['summary']}")
if __name__=='__main__': main()
