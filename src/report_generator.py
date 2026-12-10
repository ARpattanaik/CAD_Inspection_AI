from __future__ import annotations
import csv, json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .component_detector import ComponentResult
from .registration import RegistrationResult

def report_dict(identifier: str, results: list[ComponentResult], registration: RegistrationResult, source: dict[str,str]) -> dict[str, Any]:
    counts={s:sum(x.status==s for x in results) for s in ("PRESENT","ABSENT","NOT_VISIBLE","UNCERTAIN")}
    visible=len(results)-counts['NOT_VISIBLE']; verified=counts['PRESENT']+counts['ABSENT']
    return {"assembly_id":identifier,"source_files":source,"registration":{"method":registration.method,"reliable":registration.reliable,"warning":registration.warning,"match_count":registration.match_count,"inlier_count":registration.inlier_count,"inlier_ratio":registration.inlier_ratio,"reprojection_error_px":registration.reprojection_error,"matrix":registration.matrix.tolist() if registration.matrix is not None else None},"summary":{"expected_components":len(results),"reference_visible_components":visible,**counts,"inspection_coverage":verified/visible if visible else None,"verified_completeness":counts['PRESENT']/verified if verified else None,"note":"Scores are heuristic evidence measures. Verified completeness covers only classified visible components."},"components":[asdict(x) for x in results]}

def save_reports(output: Path, report: dict[str,Any]) -> None:
    output.mkdir(parents=True,exist_ok=True)
    (output/'inspection_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    fields=['component_id','name','status','matching_confidence','cad_bbox','expected_real_bbox','detected_real_bbox','localization_method','localization_reliability','expected_bbox','detected_bbox','visible_area','metrics','reason','processing_ms']
    with (output/'inspection_report.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(report['components'])
    s=report['summary']; r=report['registration']
    rows=''.join(f"<tr><td>{x['name']}</td><td>{x['status']}</td><td>{x['matching_confidence']:.3f}</td><td>{x['reason']}</td></tr>" for x in report['components'])
    (output/'inspection_summary.html').write_text(f"<html><body><h1>CADInspect AI: {report['assembly_id']}</h1><pre>{json.dumps(s,indent=2)}</pre><p>Registration: {r['method']}; reliable={r['reliable']}; {r['warning'] or ''}</p><table border=1><tr><th>Component</th><th>Status</th><th>Score</th><th>Evidence</th></tr>{rows}</table></body></html>",encoding='utf-8')
