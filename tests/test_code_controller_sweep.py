"""Formal sweep must preserve every one-shot outcome and its frozen protocol."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest


class SweepTests(unittest.TestCase):
    def module(self):
        script = Path(__file__).resolve().parents[1] / "scripts/run_code_controller_sweep.py"
        self.assertTrue(script.exists(), "formal sweep entrypoint is missing")
        spec = importlib.util.spec_from_file_location("code_sweep", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def run_sweep(self, root, behavior="normal", guarded=False):
        # A real subprocess supplies the episode boundary without a simulator or paid API.
        fake = root / "episode_fixture.py"
        fake.write_text(
            "import sys,json\nfrom pathlib import Path\n"
            "out=Path(sys.argv[sys.argv.index('--out')+1]); out.mkdir()\n"
            "ep=int(sys.argv[sys.argv.index('--episode')+1])\n"
            "assert '--formal' in sys.argv and sys.argv[sys.argv.index('--split')+1]=='test'\n"
            "assert '--feedback-run' not in sys.argv and '--replay-run' not in sys.argv\n"
            + ("raise SystemExit(9)\n" if behavior == "crash" else
               "(out/'summary.json').write_text(json.dumps({'success':ep==0,'status':'returned',"
               "'cost_usd':0.5,'tokens_in':10,'tokens_out':20,'generation_s':2,"
               "'controller_sha256':'fixture'+str(ep)}))\n"))
        module = self.module()
        out = root / "results"
        protocol = {"tasks": ["PickXtimes"], "episodes": [0, 1],
                    "model": "fixture", "provider": "auto", "max_tokens": 14000,
                    "max_steps": 1300, "timeout": 180}
        if guarded:
            protocol.update(episodes=[0,1,2],skill_library=True,stop_on_failure=True)
        module.run_sweep(out, protocol, [sys.executable, str(fake)], [fake],
                         heartbeat_s=0.01, episode_timeout_s=10)
        return out, protocol, fake, module

    def test_guarded_evaluation_stops_at_first_failure_and_passes_skill_flag(self):
        with tempfile.TemporaryDirectory() as directory:
            out,_,_,_=self.run_sweep(Path(directory),guarded=True)
            p=json.loads((out/'progress.json').read_text())
            self.assertEqual(p['state'],'stopped_unreviewed_failure')
            self.assertEqual(p['completed'],2)
            self.assertFalse((out/'PickXtimes/test002').exists())
            process=json.loads((out/'PickXtimes/test000/process.json').read_text())
            self.assertIn('--skill-library',process['command'])

    def test_reviewed_model_error_can_resume_without_changing_or_recalling_the_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            out,protocol,fake,module=self.run_sweep(Path(directory),guarded=True)
            self.assertFalse((out/'PickXtimes/test002').exists())
            failed=out/'PickXtimes/test001/summary.json'
            before=failed.read_bytes()
            review=out/'reviews/PickXtimes/test001.json'
            review.parent.mkdir(parents=True)
            review.write_text(json.dumps({'attribution':'model_semantic',
                'controller_sha256':'fixture1','resume_evaluation':True,
                'evidence':['video shows selected blue cube lifted correctly but requested green']}))
            module.run_sweep(out,protocol,[sys.executable,str(fake)],[fake],heartbeat_s=.01)
            p=json.loads((out/'progress.json').read_text())
            # Episode 2 is another failure: only episode 1 has been reviewed.
            self.assertEqual(p['state'],'stopped_unreviewed_failure')
            self.assertEqual(p['completed'],3)
            self.assertEqual(p['current']['episode'],2)
            self.assertEqual(p['successes'],1)
            self.assertEqual(failed.read_bytes(),before)

    def test_skill_failure_or_mismatched_controller_review_never_releases_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            out,protocol,fake,module=self.run_sweep(Path(directory),guarded=True)
            review=out/'reviews/PickXtimes/test001.json'
            review.parent.mkdir(parents=True)
            for attribution,digest in [('skill_execution','fixture1'),('model_semantic','wrong')]:
                review.write_text(json.dumps({'attribution':attribution,
                    'controller_sha256':digest,'resume_evaluation':True,'evidence':['diagnostic']}))
                module.run_sweep(out,protocol,[sys.executable,str(fake)],[fake],heartbeat_s=.01)
                p=json.loads((out/'progress.json').read_text())
                self.assertEqual(p['state'],'stopped_unreviewed_failure')
                self.assertFalse((out/'PickXtimes/test002').exists())

    def test_failed_controller_is_counted_once_and_resume_never_retries(self):
        with tempfile.TemporaryDirectory() as directory:
            out, protocol, fake, module = self.run_sweep(Path(directory))
            progress = json.loads((out / "progress.json").read_text())
            self.assertEqual(progress["completed"], 2)
            self.assertEqual(progress["successes"], 1)
            self.assertEqual(progress["cost_usd"], 1.0)
            before = (out / "PickXtimes/test001/summary.json").stat().st_mtime_ns
            module.run_sweep(out, protocol, [sys.executable, str(fake)], [fake])
            self.assertEqual((out / "PickXtimes/test001/summary.json").stat().st_mtime_ns, before)

    def test_source_or_protocol_changes_cannot_resume_into_same_experiment(self):
        with tempfile.TemporaryDirectory() as directory:
            out, protocol, fake, module = self.run_sweep(Path(directory))
            with self.assertRaisesRegex(ValueError, "protocol"):
                module.run_sweep(out, {**protocol, "max_tokens": 1},
                                 [sys.executable, str(fake)], [fake])
            fake.write_text(fake.read_text()+"\n# changed\n")
            with self.assertRaisesRegex(ValueError, "source"):
                module.run_sweep(out, protocol, [sys.executable, str(fake)], [fake])

    def test_infrastructure_crash_is_retained_and_stops_the_sweep_without_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            out, protocol, fake, module = self.run_sweep(Path(directory), "crash")
            progress = json.loads((out / "progress.json").read_text())
            self.assertEqual(progress["state"], "stopped_infrastructure_error")
            self.assertEqual(progress["completed"], 1)
            self.assertFalse((out / "PickXtimes/test001").exists())
            module.run_sweep(out, protocol, [sys.executable, str(fake)], [fake])
            self.assertFalse((out / "PickXtimes/test001").exists())


if __name__ == "__main__":
    unittest.main()
