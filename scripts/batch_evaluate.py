from __future__ import annotations
import argparse, yaml
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset_loader import discover_dataset
from src.inspection_engine import inspect, export
def main() -> None:
 p=argparse.ArgumentParser();p.add_argument('--data',default='AI_sample_CAD');p.add_argument('--output',default='outputs/batch');p.add_argument('--config',default='config.yaml');a=p.parse_args();cfg=yaml.safe_load(open(a.config))
 for sample in discover_dataset(a.data):
  for i,real in enumerate(sample.real_paths):
   result=inspect(sample,real,cfg.get('detection',{})|cfg.get('registration',{})); export(result,Path(a.output)/sample.identifier.replace('/','_')/f'real_{i}')
if __name__=='__main__':main()
