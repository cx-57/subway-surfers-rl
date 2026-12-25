"""Orchestrator tests: fabricated data and runner outputs, never expert results."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import subprocess
import numpy as np

from pixel_bc.model import VERSION
from pixel_bc.workflow import args_for, data_coverage, evaluate_summary, workflow


class TestWorkflow(unittest.TestCase):
    def args(self, root, *extra):
        return args_for(["--output", str(root/"results"), "--data", str(root/"data"),
                         "--minimum-per-class", "2", "--min-sessions", "3",
                         "--episodes", "2", *extra])

    def demo(self, path):
        path.mkdir(parents=True)
        np.savez(path/"demo.npz", version=VERSION, labels=np.tile(np.arange(5),4))
        (path/"summary.json").write_text('{"status":"finished"}')

    def fake_runner(self, commands, fail=None, survival=12.):
        def call(cmd):
            module=cmd[2]
            kind=cmd[3] if module=="pixel_bc" else "train"
            commands.append(kind)
            path=Path(cmd[cmd.index("--output")+1])
            if kind=="record":
                self.demo(path)
            else:
                path.mkdir(parents=True)
            if kind==fail:
                if kind!="train":
                    (path/"summary.json").write_text('{"status":"failed","error":"fixture failure"}')
                raise subprocess.CalledProcessError(1,cmd)
            if kind=="probe":
                assert "--require-gameplay" in cmd
                (path/"summary.json").write_text('{"status":"finished","gameplay_probe":{"passed":true,"distinct_fresh_fps":15,"fresh_recognized_fraction":1}}')
            if kind=="train":
                (path/"policy.pt").write_bytes(b"fixture only")
                (path/"report.json").write_text('{"best_epoch":2}')
            if kind=="play":
                (path/"summary.json").write_text(json.dumps({"status":"finished",
                    "completed_episode_observed_seconds":[survival,survival+1],
                    "partial_observed_seconds":0,"verified_keys":10}))
        return call

    def test_full_stage_order_and_result(self):
        with TemporaryDirectory() as directory:
            a=self.args(Path(directory))
            commands=[]
            self.assertEqual(workflow(a,self.fake_runner(commands)),0)
            self.assertEqual(commands,["probe","record","record","record","train","play"])
            report=json.loads((a.output/"workflow.json").read_text())
            self.assertTrue(report["evaluation"]["target_met"])
            self.assertEqual(len(report["recordings_added"]),3)

    def test_reuses_existing_sessions(self):
        with TemporaryDirectory() as directory:
            a=self.args(Path(directory))
            for i in range(3):
                self.demo(a.data/str(i))
            commands=[]
            self.assertEqual(workflow(a,self.fake_runner(commands)),0)
            self.assertEqual(commands,["probe","train","play"])

    def test_preflight_failure_never_trains(self):
        with TemporaryDirectory() as directory:
            a=self.args(Path(directory))
            commands=[]
            self.assertEqual(workflow(a,self.fake_runner(commands,fail="probe")),1)
            self.assertEqual(commands,["probe"])

    def test_record_failure_reports_specific_session(self):
        with TemporaryDirectory() as directory:
            a=self.args(Path(directory))
            commands=[]
            self.assertEqual(workflow(a,self.fake_runner(commands,fail="record")),1)
            report=json.loads((a.output/"workflow.json").read_text())
            self.assertEqual(report["stage_error"],"fixture failure")
            self.assertEqual(commands,["probe","record"])

    def test_quality_rejection_retries_within_budget(self):
        with TemporaryDirectory() as directory:
            a=self.args(Path(directory),"--max-new-sessions","4")
            commands=[]
            base=self.fake_runner(commands)
            def runner(cmd):
                base(cmd)
                if commands==["probe","record"]:
                    path=Path(cmd[cmd.index("--output")+1])
                    (path/"summary.json").write_text(json.dumps({
                        "status":"failed","error":"Recording quality: low FPS"}))
                    raise subprocess.CalledProcessError(1,cmd)
            self.assertEqual(workflow(a,runner),0)
            self.assertEqual(commands,["probe","record","record","record","record","train","play"])
            report=json.loads((a.output/"workflow.json").read_text())
            self.assertEqual(len(report["rejected_recordings"]),1)
            self.assertEqual(len(report["recordings_added"]),3)
            self.assertEqual(report["coverage"]["sessions"],3)

    def test_insufficient_sessions_never_trains(self):
        with TemporaryDirectory() as directory:
            a=self.args(Path(directory),"--max-new-sessions","1")
            commands=[]
            self.assertEqual(workflow(a,self.fake_runner(commands)),1)
            self.assertEqual(commands,["probe","record"])

    def test_actual_survival_below_target_not_success(self):
        with TemporaryDirectory() as directory:
            a=self.args(Path(directory))
            commands=[]
            self.assertEqual(workflow(a,self.fake_runner(commands,survival=3.)),2)
            report=json.loads((a.output/"workflow.json").read_text())
            self.assertEqual(report["status"],"target_not_met")

    def test_unfinished_gameplay_not_claimed_as_completed(self):
        result=evaluate_summary({"status":"finished","completed_episode_observed_seconds":[],
                                 "partial_observed_seconds":100.,"verified_keys":50},10.,2)
        self.assertEqual(result["best_observed_seconds"],100.)
        self.assertFalse(result["target_met"])


if __name__=="__main__":
    unittest.main()
