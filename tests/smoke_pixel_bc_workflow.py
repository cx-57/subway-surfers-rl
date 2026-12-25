"""End-to-end workflow subprocess test, using authorized local fixture only."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse, asyncio, json, os, subprocess, sys
from pixel_bc.workflow import workflow, args_for
from pixel_bc.__main__ import run, args_for as browser_args
from smoke_pixel_bc_pipeline import FixtureBrowser, make_config, ROOT_URL, WIDTH, HEIGHT

def browser_main():
    # Parse actual production CLI args, then explicitly substitute only the local
    # network-denied fixture and headless test environment.
    a=browser_args()
    a.config=Path(os.environ["BC_TEST_CONFIG"])
    a.headed=False
    a.canvas_url="/fixture"
    a.game_url=ROOT_URL
    a.viewport=(WIDTH,HEIGHT+32)
    a.fullscreen_button=""
    a.profile=None
    a.simulate_probe_input=(a.mode=="probe")
    a.stall_record=(a.mode=="record" and a.output.name.endswith("-demo-01") and os.environ.get("BC_TEST_STALL")=="1")
    asyncio.run(run(a,browser_factory=FixtureBrowser))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--executable")
    parser.add_argument("--reject-first",action="store_true")
    args=parser.parse_args()
    chrome=args.executable
    with TemporaryDirectory() as temp:
        root=Path(temp)
        config=make_config(root)
        a=args_for(["--data",str(root/"data"),"--output",str(root/"results"),
                    "--probe-seconds","6.5","--record-seconds","5.5" if args.reject_first else "4.5",
                    "--min-sessions","2","--max-new-sessions","3" if args.reject_first else "2","--minimum-per-class","1",
                    "--epochs","2","--eval-seconds","12","--episodes","2","--min-survival","1"]
                   + (["--executable",chrome] if chrome else []))
        env={**os.environ,"BC_TEST_CONFIG":str(config),"BC_TEST_DRIVER":"1","BC_TEST_STALL":"1" if args.reject_first else "0"}
        script=str(Path(__file__).resolve())
        def runner(command):
            cmd=[str(part) for part in command]
            if cmd[2]=="pixel_bc":
                cmd=[sys.executable,script,*cmd[3:]]
            print("TEST SUBPROCESS",cmd,flush=True)
            subprocess.run(cmd,check=True,env=env)
        code=workflow(a,runner)
        report=json.loads((a.output/"workflow.json").read_text())
        print("WORKFLOW_SUBPROCESS_RESULT",json.dumps(report),flush=True)
        assert code==0 and report["status"]=="passed" and len(report["recordings_added"])==2,report
        assert len(report["rejected_recordings"])==int(args.reject_first),report
        assert report["evaluation"]["completed"]==2 and report["evaluation"]["verified_actions"]>0,report

if __name__=="__main__":
    if os.environ.get("BC_TEST_DRIVER")=="1":
        browser_main()
    else:
        main()
