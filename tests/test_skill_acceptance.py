"""Acceptance distinguishes physical checks, task outcomes and API-budget violations."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest


class AcceptanceTests(unittest.TestCase):
    def module(self):
        path=Path(__file__).resolve().parents[1]/"scripts/run_skill_acceptance.py"
        self.assertTrue(path.exists(),"local acceptance entrypoint is missing")
        spec=importlib.util.spec_from_file_location("skill_acceptance",path)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_primitive_checks_never_inflate_task_success_and_missing_cases_fail(self):
        m=self.module()
        rows=[{"kind":"motion","task":"PatternLock","episode":10,"success":False,
               "model_calls":0,"cost_usd":0,"physical_pass":True}]
        report=m.aggregate(rows,expected=2)
        self.assertEqual(report["physical_passes"],1)
        self.assertEqual(report["task_successes"],0)
        self.assertFalse(report["acceptance_pass"])

    def test_full_protocol_exercises_task_actions_in_every_family_not_just_free_space(self):
        m=self.module()
        self.assertIn("scripts/audit_skill_acceptance.py",m.source_hashes())
        covered=set(m.PROGRAMS)|{task for task,_,_ in (*m.SUPPLIED_CASES,*m.REMAINING_FAMILIES)}
        self.assertEqual(covered,set(m.TASKS))
        for _,_,program in (*m.SUPPLIED_CASES,*m.REMAINING_FAMILIES):
            self.assertTrue((m.ROOT/"examples/robomme_skills"/program).is_file())

    def test_final_protocol_explicitly_retains_all_known_failed_seed_regressions(self):
        m=self.module()
        self.assertEqual(set(m.REGRESSION_CASES),{("BinFill",11),("BinFill",20),
            ("BinFill",23),("ButtonUnmaskSwap",11),("StopCube",18),
            ("ButtonUnmask",39),("PickHighlight",38),("BinFill",46),("BinFill",30),
            ("PickXtimes",3),("PickXtimes",8)})

    def test_jobs_exercise_failed_regressions_first_and_interleave_task_families(self):
        m=self.module()
        jobs=[{"kind":"task","task":"a","episode":0},
              {"kind":"task","task":"a","episode":1},
              {"kind":"task","task":"b","episode":0},
              {"kind":"regression","task":"b","episode":46},
              {"kind":"motion","task":"a","episode":0}]
        ordered=m.ordered_jobs(jobs)
        self.assertEqual([(x["kind"],x["task"],x["episode"]) for x in ordered],
            [("regression","b",46),("motion","a",0),("task","a",0),
             ("task","b",0),("task","a",1)])

    def test_any_paid_call_invalidates_an_otherwise_successful_acceptance(self):
        m=self.module()
        rows=[{"kind":"task","task":"BinFill","episode":10,"success":True,
               "model_calls":1,"cost_usd":0.1,"physical_pass":True}]
        self.assertFalse(m.aggregate(rows,expected=1)["acceptance_pass"])

    def test_runner_really_executes_local_only_with_keys_disabled_and_retains_result(self):
        m=self.module()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            fake=root/"fixture.py"
            fake.write_text("import sys,os,json\nfrom pathlib import Path\n"
                            "assert '--local-program' in sys.argv and '--formal' not in sys.argv\n"
                            "assert sys.argv[sys.argv.index('--split')+1]=='val'\n"
                            "assert os.environ['OPEN_ROUTER_KEY']==''\n"
                            "assert os.environ['ROBOMEM_SECRETS']=='/dev/null'\n"
                            "out=Path(sys.argv[sys.argv.index('--out')+1]);out.mkdir()\n"
                            "(out/'summary.json').write_text(json.dumps({'success':True,'model_calls':0,'cost_usd':0}))\n")
            job={"kind":"task","task":"BinFill","episode":10,"program":str(fake),"repeat":0}
            result=m.run_cell(root,job,0,command_prefix=[sys.executable,str(fake)])
            self.assertTrue(result["physical_pass"])
            self.assertEqual(result["model_calls"],0)
            summary=Path(result["out"])/"summary.json"
            before=summary.stat().st_mtime_ns
            again=m.run_cell(root,job,0,command_prefix=[sys.executable,str(fake)])
            self.assertTrue(again["physical_pass"])
            self.assertEqual(before,summary.stat().st_mtime_ns)
            self.assertEqual(json.loads(summary.read_text())["cost_usd"],0)


if __name__=="__main__":
    unittest.main()
