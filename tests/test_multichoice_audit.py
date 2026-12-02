"""Native success must not hide unsafe or incomplete physical trajectories."""
import importlib.util
from pathlib import Path
import unittest


class MotionAuditTests(unittest.TestCase):
    def module(self):
        path = Path(__file__).resolve().parents[1]/'scripts/audit_multichoice_skills.py'
        self.assertTrue(path.exists(), 'independent motion audit entrypoint is missing')
        spec = importlib.util.spec_from_file_location('motion_audit', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def row(self, step, x, ik=.1):
        return {'step': step, 'executed': True, 'action': [x,0,.2,0,0,0,1],
                'eef': [x,0,.2,0,0,0], 'numerical_ik': {'selected_delta': ik}}

    def test_native_success_does_not_excuse_a_134mm_joint_branch_jump(self):
        trace = [self.row(1, .006), self.row(2, .140, 4.474)]
        r = self.module().trace_sanity(trace, [0,0,.2,0,0,0], 2)
        self.assertFalse(r['pass'])
        self.assertFalse(r['checks']['eef_continuity'])
        self.assertFalse(r['checks']['joint_continuity'])

    def test_first_physics_step_is_checked_against_initial_observation(self):
        r = self.module().trace_sanity([self.row(1, .134)], [0,0,.2,0,0,0], 1)
        self.assertFalse(r['pass'])
        self.assertAlmostEqual(r['max_eef_step_m'], .134)

    def test_smooth_complete_trajectory_passes(self):
        trace = [self.row(1, .006), self.row(2, .012)]
        r = self.module().trace_sanity(trace, [0,0,.2,0,0,0], 2)
        self.assertTrue(r['pass'])
        self.assertAlmostEqual(r['max_eef_step_m'], .006)

    def test_missing_or_rejected_steps_do_not_pass(self):
        for trace in ([self.row(2, .006)], [dict(self.row(1, .006), executed=False)]):
            with self.subTest(trace=trace):
                r = self.module().trace_sanity(trace, [0,0,.2,0,0,0], 1)
                self.assertFalse(r['pass'])


if __name__ == '__main__':
    unittest.main()
