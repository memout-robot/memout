"""Read-only independent evidence audit; never invokes a robot or a model."""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import zipfile

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PUBLIC_KEYS={"front_rgb","wrist_rgb","front_depth","wrist_depth","front_intrinsic",
             "wrist_intrinsic","front_extrinsic","wrist_extrinsic","eef","joints",
             "fingers","step","pose_check"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def zero_usage(summary):
    return all(key in summary and summary[key]==0
               for key in ("model_calls","tokens_in","tokens_out","cost_usd"))


def video_complete(frames,steps,fps,expected_frames=None):
    return bool(np.isfinite([frames,steps,fps]).all() and frames>=steps>0 and abs(fps-20)<.01
                and (expected_frames is None or frames==expected_frames))


def source_mismatches(root,hashes):
    return [name for name,value in hashes.items()
            if not (Path(root)/name).is_file() or digest(Path(root)/name)!=value]


def coverage_matches(jobs,rows):
    def counts(items):
        return Counter((r["kind"],r["task"],r["episode"],r.get("repeat",0)) for r in items)
    expected=counts(jobs)
    return len(expected)==len(jobs) and counts(rows)==expected


def budget_matches(text,config):
    return (f"Budget: {config['max_steps']} physics steps and {config['timeout']:g} seconds"
            in text)


def npz_keys(path):
    with zipfile.ZipFile(path) as archive:
        return {name.removesuffix(".npy") for name in archive.namelist()}


def audit_cell(job,source_hashes):
    path=Path(job["out"])
    summary=json.loads((path/"summary.json").read_text())
    config=json.loads((path/"config.json").read_text())
    implementation=json.loads((path/"implementation.json").read_text())
    checks={"zero_usage":zero_usage(summary),
            "local_val_only":config.get("split")=="val" and config.get("stage")=="development"
                and config.get("model")=="local:codex-development"
                and bool(config.get("local_program")) and not config.get("formal"),
            "controller_hash":digest(path/"controller.py")==summary.get("controller_sha256")}
    sources=implementation["source_sha256"]
    checks["frozen_implementation"]=bool(sources) and all(
        name in source_hashes and source_hashes[name]==value for name,value in sources.items())
    actions=[json.loads(line) for line in (path/"actions.jsonl").read_text().splitlines()]
    executed=[a for a in actions if a.get("executed")]
    steps=int(summary.get("steps",0))
    checks["complete_action_trace"]=(len(executed)==steps and
        [a["step"] for a in executed]==list(range(1,steps+1)))
    capture=cv2.VideoCapture(str(path/"episode.mp4"))
    frames=int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps=float(capture.get(cv2.CAP_PROP_FPS))
    first_ok,_=capture.read()
    capture.set(cv2.CAP_PROP_POS_FRAMES,max(0,frames-1))
    last_ok,_=capture.read()
    capture.release()
    count=re.search(r", (\d+) frames\)",summary.get("video",""))
    expected_frames=int(count.group(1)) if count else None
    checks["full_control_video"]=(count is not None and
        video_complete(frames,steps,fps,expected_frames=expected_frames) and first_ok and last_ok)
    snapshots=[path/"initial_observation.npz",path/"final_observation.npz",
               *sorted((path/"execution/observations").glob("*.npz"))]
    checks["public_observations_only"]=all(npz_keys(p)<=PUBLIC_KEYS for p in snapshots)
    memory=path/"execution/inputs/memory.npz"
    checks["no_extra_memory_fields"]=npz_keys(memory)<={"goal_variants","demonstration_sheet"}
    messages=json.loads((path/"model_input.json").read_text())
    checks["prompt_matches_runtime_budget"]=budget_matches(messages[0]["content"][0]["text"],config)
    images=[p["image_url"]["url"] for p in messages[0]["content"] if p["type"]=="image_url"]
    expected=([path/"demo_sheet.png"] if (path/"demo_sheet.png").exists() else [])+[path/"initial.png"]
    same=len(images)==len(expected)
    if same:
        for encoded,image in zip(images,expected):
            decoded=cv2.imdecode(np.frombuffer(base64.b64decode(encoded.split(",",1)[1]),
                                               dtype=np.uint8),cv2.IMREAD_COLOR)
            same &= np.array_equal(decoded,cv2.imread(str(image)))
    checks["same_saved_input_images"]=bool(same)
    return {"task":job["task"],"kind":job["kind"],"episode":job["episode"],
            "repeat":job.get("repeat",0),"out":str(path),"checks":checks,
            "evidence_pass":all(checks.values()),"steps":steps,"video_frames":frames,
            "expected_video_frames":expected_frames,
            "video_fps":fps,"video_seconds":frames/fps if fps else None,
            "public_snapshots_checked":len(snapshots)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    manifest=json.loads((args.root/"manifest.json").read_text())
    progress=json.loads((args.root/"progress.json").read_text())
    rows=[]
    for job in progress["results"]:
        try:
            rows.append(audit_cell(job,manifest["source_sha256"]))
        except Exception as exc:
            rows.append({"task":job["task"],"out":job["out"],"evidence_pass":False,
                         "error":f"{type(exc).__name__}: {exc}"})
    drift=source_mismatches(ROOT,manifest["source_sha256"])
    coverage=coverage_matches(manifest["jobs"],progress["results"])
    report={"audited_at":datetime.now(timezone.utc).isoformat(),
            "audit_source_sha256":digest(__file__),"frozen_commit":manifest["git_commit"],
            "completed":len(rows),"expected":len(manifest["jobs"]),
            "evidence_passes":sum(r["evidence_pass"] for r in rows),"source_drift":drift,
            "exact_manifest_coverage":coverage,
            "acceptance_pass":bool(progress.get("acceptance_pass")) and not drift
                and coverage and all(r["evidence_pass"] for r in rows),
            "scope":"Artifact integrity, not additional model or robot execution","results":rows}
    output=args.out or args.root/"audit.json"
    output.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!="results"}))
    raise SystemExit(0 if report["acceptance_pass"] else 1)


if __name__=="__main__":
    main()
