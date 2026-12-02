"""Zero-API, frozen-source, developer skill acceptance. Never runs the test split."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from _robomme_tasks import TASKS

PROGRAMS={"SwingXtimes":"swing.py","BinFill":"bin_fill.py",
          "ButtonUnmask":"button_unmask.py","ButtonUnmaskSwap":"button_unmask.py",
          "PickXtimes":"repeated_pick.py","StopCube":"stop_cube.py",
          "PickHighlight":"pick_highlight.py"}

# Explicit developer-supplied semantics; these are control checks, not model scores.
SUPPLIED_CASES=(("InsertPeg",0,"insert_val0.py"),("InsertPeg",3,"insert_val3.py"),
                ("InsertPeg",4,"insert_val4.py"),("PatternLock",0,"pattern_lock.py"),
                ("PatternLock",3,"pattern_val3.py"),("RouteStick",3,"route_val3.py"))
REMAINING_FAMILIES=(("VideoUnmask",0,"unmask_val0.py"),
                    ("VideoUnmaskSwap",0,"unmask_swap_val0.py"),
                    ("VideoRepick",0,"repick_val0.py"),
                    ("VideoPlaceButton",0,"place_button_val0.py"),
                    ("VideoPlaceOrder",0,"place_order_val0.py"),
                    ("MoveCube",0,"move_tool.py"))

REGRESSION_CASES=(("PickXtimes",8),("PickXtimes",3),("BinFill",30),("BinFill",11),("BinFill",20),("BinFill",23),
                  ("ButtonUnmaskSwap",11),("StopCube",18),
                  ("ButtonUnmask",39),("PickHighlight",38),("BinFill",46))


def ordered_jobs(jobs):
    """Failed regressions first; interleave families to expose failures early."""
    priority={"regression":0,"motion":1,"task":2,"supplied_semantics":3}
    return sorted(jobs,key=lambda row:(priority[row["kind"]],
                                      row["episode"] if row["kind"]=="task" else 0))


def write_json(path,value):
    temporary=path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value,indent=2))
    temporary.replace(path)


def source_hashes():
    files=sorted((ROOT/"src/robomem/code_controller").glob("*.py"))
    files+=sorted((ROOT/"examples/robomme_skills").glob("*.py"))
    files+=[ROOT/"scripts/run_code_controller_episode.py",Path(__file__),
            ROOT/"scripts/_robomme_tasks.py",
            ROOT/"scripts/audit_skill_acceptance.py",
            ROOT/"src/robomem/perception/contact_sheet.py",
            ROOT/"scripts/run_multichoice_episode.py",ROOT/"scripts/make_episode_video.py"]
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def aggregate(rows,expected):
    groups={}
    for row in rows:
        name=row["kind"]+"/"+row["task"]
        group=groups.setdefault(name,{"completed":0,"physical_passes":0,"task_successes":0})
        group["completed"]+=1
        group["physical_passes"]+=int(bool(row.get("physical_pass")))
        group["task_successes"]+=int(bool(row.get("success"))) if row["kind"]!="motion" else 0
    calls=sum(int(r.get("model_calls") or 0) for r in rows)
    cost=sum(float(r.get("cost_usd") or 0) for r in rows)
    passes=sum(bool(r.get("physical_pass")) for r in rows)
    return {"updated_at":datetime.now(timezone.utc).isoformat(),"completed":len(rows),
            "expected":expected,"physical_passes":passes,
            "task_successes":sum(bool(r.get("success")) for r in rows if r["kind"]!="motion"),
            "model_calls":calls,"cost_usd":cost,"groups":groups,
            "acceptance_pass":len(rows)==expected and passes==expected and calls==0 and cost==0,
            "interpretation":"Developer physical rehearsal, NOT evaluated-model memory success",
            "results":rows}


def run_cell(root,job,gpu,command_prefix=None):
    stem=f"val{job['episode']:03d}_rep{job.get('repeat',0)}"
    out=Path(root)/job["kind"]/job["task"]/stem
    summary_path=out/"summary.json"
    if not summary_path.exists() and not out.exists():
        out.parent.mkdir(parents=True,exist_ok=True)
        log_path=out.parent/(stem+".log")
        command=[*(command_prefix or [sys.executable,"-u",str(ROOT/"scripts/run_code_controller_episode.py")]),
                 "--task",job["task"],"--split","val","--episode",str(job["episode"]),
                 "--local-program",job["program"],"--out",str(out),
                 "--max-steps","2000","--timeout","240"]
        environment=dict(os.environ)
        environment.update(CUDA_VISIBLE_DEVICES=str(gpu),ROBOMEM_SECRETS="/dev/null",
                           OPEN_ROUTER_KEY="",OPENROUTER_API_KEY="",ABAKA_API_KEY="",
                           ROBOMEM_API_KEY="",OPENAI_API_KEY="")
        with log_path.open("x") as log:
            process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,
                                     cwd=ROOT,env=environment,start_new_session=True)
            try:
                process.wait(timeout=300)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGKILL)
                    process.wait()
        out.mkdir(exist_ok=True)
        write_json(out/"process.json",{"returncode":process.returncode,"command":command,"gpu":gpu})
    if not summary_path.exists():
        out.mkdir(parents=True,exist_ok=True)
        write_json(summary_path,{"success":False,"status":"interrupted_or_crashed",
                                 "model_calls":0,"cost_usd":0,"error":"No automatic retry"})
    summary=json.loads(summary_path.read_text())
    physical=bool((summary.get("result") or {}).get("skill_pass")) if job["kind"]=="motion" else bool(summary.get("success"))
    row={**summary,"kind":job["kind"],"task":job["task"],"episode":job["episode"],
         "repeat":job.get("repeat",0),"out":str(out),"physical_pass":physical}
    return row


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",required=True)
    ap.add_argument("--start-episode",type=int,default=10)
    ap.add_argument("--episodes",type=int,default=10)
    ap.add_argument("--probe-episodes",type=int,default=3)
    ap.add_argument("--workers",type=int,choices=(1,2),default=2)
    ap.add_argument("--include-highlight",action="store_true")
    ap.add_argument("--include-supplied-semantics",action="store_true")
    ap.add_argument("--include-all-families",action="store_true")
    args=ap.parse_args()
    if min(args.start_episode,args.episodes,args.probe_episodes)<0 or args.episodes==0:
        ap.error("positive episode counts and nonnegative start are required")
    root=Path(args.out).resolve()
    root.mkdir(parents=True,exist_ok=True)
    examples=ROOT/"examples/robomme_skills"
    jobs=[]
    for task in TASKS:
        for episode in range(args.start_episode,args.start_episode+args.probe_episodes):
            jobs.append({"kind":"motion","task":task,"episode":episode,
                         "program":str(examples/"motion_probe.py"),"repeat":0})
    for task,program in PROGRAMS.items():
        if task=="PickHighlight" and not args.include_highlight:
            continue
        for episode in range(args.start_episode,args.start_episode+args.episodes):
            jobs.append({"kind":"task","task":task,"episode":episode,
                         "program":str(examples/program),"repeat":0})
    if args.include_supplied_semantics:
        cases=SUPPLIED_CASES+(REMAINING_FAMILIES if args.include_all_families else ())
        for task,episode,program in cases:
            for repeat in range(3):
                jobs.append({"kind":"supplied_semantics","task":task,"episode":episode,
                             "program":str(examples/program),"repeat":repeat})
    if args.include_all_families:
        for task,episode in REGRESSION_CASES:
            jobs.append({"kind":"regression","task":task,"episode":episode,
                         "program":str(examples/PROGRAMS[task]),"repeat":0})
    jobs=ordered_jobs(jobs)
    manifest={"protocol":{k:v for k,v in vars(args).items() if k!="out"},
              "jobs":jobs,"source_sha256":source_hashes(),
              "git_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
              "api_policy":"local programs only; known API credentials cleared; secrets file disabled",
              "split":"val","stage":"developer-acceptance; no formal authorization"}
    path=root/"manifest.json"
    if path.exists():
        old=json.loads(path.read_text())
        if any(old[k]!=manifest[k] for k in ("protocol","jobs","source_sha256")):
            raise ValueError("Frozen acceptance protocol/source mismatch; use a NEW output root")
    else:
        write_json(path,manifest)
    rows=[]
    frozen=manifest["source_sha256"]
    def execute(index,job):
        if source_hashes()!=frozen:
            raise RuntimeError("Source drift detected; acceptance must stay frozen")
        return run_cell(root,job,index%args.workers)
    # One queue per GPU prevents environments within this run from sharing a GPU.
    queues=[[(i,j) for i,j in enumerate(jobs) if i%args.workers==worker]
            for worker in range(args.workers)]
    def work(queue):
        for index,job in queue:
            yield execute(index,job)
    generators=[work(queue) for queue in queues]
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            pending={pool.submit(next,generator,None):generator for generator in generators}
            while pending:
                done,_=wait(pending,timeout=10,return_when=FIRST_COMPLETED)
                for future in done:
                    generator=pending.pop(future)
                    result=future.result()
                    if result is None:
                        continue
                    rows.append(result)
                    print(f"{len(rows)}/{len(jobs)} {result['kind']} {result['task']} val/{result['episode']} "
                          f"pass={result['physical_pass']}",flush=True)
                    pending[pool.submit(next,generator,None)]=generator
                report=aggregate(rows,len(jobs))
                report["state"]="running" if pending else "complete"
                report["protocol_minimums_met"]=(args.episodes>=10 and args.probe_episodes>=3
                    and args.include_highlight and args.include_supplied_semantics
                    and args.include_all_families)
                report["artifacts_complete"]=all(all((Path(row["out"])/name).exists() for name in
                    ("controller.py","config.json","implementation.json","initial_observation.npz",
                     "final_observation.npz","episode.mp4","actions.jsonl","execution/rpc.jsonl")) for row in rows)
                report["acceptance_pass"] &= report["protocol_minimums_met"] and report["artifacts_complete"]
                write_json(root/"progress.json",report)
    except BaseException as exc:
        report=aggregate(rows,len(jobs))
        report.update(state="stopped_error",error=f"{type(exc).__name__}: {exc}",acceptance_pass=False)
        write_json(root/"progress.json",report)
        raise


if __name__=="__main__":
    main()
