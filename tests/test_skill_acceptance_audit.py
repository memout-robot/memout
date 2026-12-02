"""Independent acceptance audit must reject missing usage and truncated videos."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
import hashlib


class AuditTests(unittest.TestCase):
    def module(self):
        path=Path(__file__).resolve().parents[1]/"scripts/audit_skill_acceptance.py"
        self.assertTrue(path.is_file(),"independent artifact audit missing")
        spec=importlib.util.spec_from_file_location("acceptance_audit",path)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_missing_or_nonzero_model_usage_cannot_pass(self):
        m=self.module()
        self.assertFalse(m.zero_usage({}))
        clean={key:0 for key in ("model_calls","tokens_in","tokens_out","cost_usd")}
        self.assertTrue(m.zero_usage(clean))
        self.assertFalse(m.zero_usage({**clean,"tokens_in":1}))

    def test_one_second_video_cannot_pass_for_a_long_control_episode(self):
        m=self.module()
        self.assertFalse(m.video_complete(20,500,20))
        self.assertTrue(m.video_complete(596,500,20))
        self.assertFalse(m.video_complete(596,500,0))
        self.assertFalse(m.video_complete(500,500,500))

    def test_demo_frames_cannot_hide_a_partially_truncated_control_video(self):
        m=self.module()
        self.assertFalse(m.video_complete(550,500,20,expected_frames=596))
        self.assertTrue(m.video_complete(596,500,20,expected_frames=596))

    def test_source_drift_is_detected_independently_of_runner_result(self):
        m=self.module()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/"source.py").write_text("frozen\n")
            good=hashlib.sha256(b"frozen\n").hexdigest()
            self.assertEqual(m.source_mismatches(root,{"source.py":good}),[])
            self.assertEqual(m.source_mismatches(root,{"source.py":"bad"}),["source.py"])

    def test_duplicate_result_cannot_replace_an_untested_job(self):
        m=self.module()
        a={"kind":"task","task":"BinFill","episode":20,"repeat":0}
        b={**a,"episode":21}
        self.assertTrue(m.coverage_matches([a,b],[b,a]))
        self.assertFalse(m.coverage_matches([a,b],[a,a]))

    def test_prompt_budget_must_equal_recorded_runtime(self):
        m=self.module()
        config={"max_steps":2000,"timeout":240.0}
        self.assertTrue(m.budget_matches("Budget: 2000 physics steps and 240 seconds",config))
        self.assertFalse(m.budget_matches("Budget: 1300 physics steps and 180 seconds",config))


if __name__=="__main__":
    unittest.main()
