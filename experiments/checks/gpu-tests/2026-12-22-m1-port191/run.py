"""Run the remaining four Splash tests and record per-test logs beside this file."""
import datetime, errno, json, os, pathlib, pty, shlex, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
folder = pathlib.Path(__file__).resolve().parent
root = folder.parents[2]
def stamp():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")
def record(label, values):
    tmp = folder / (label + ".json.tmp")
    tmp.write_text(json.dumps(values, indent=2) + "\n")
    tmp.replace(folder / (label + ".json"))
def run(name):
    plain = name == "q8-flash-attention"
    validation = "0" if plain else "1"
    lib = "build/port191/engine-tests/q8-attention.metallib" if plain else "build/port191/splash.metallib"
    command = ["build/port191/engine-tests/"+name, lib]
    env = dict(os.environ, MTL_SHADER_VALIDATION=validation)
    info = {"test":name, "command":"MTL_SHADER_VALIDATION="+validation+" "+shlex.join(command),
            "start":stamp(), "log":name+".log", "status":"started"}
    t = time.monotonic()
    with (folder/info["log"]).open("xb",buffering=0) as log:
        log.write((info["start"]+"  "+info["command"]+"\n").encode())
        readfd,writefd = pty.openpty()
        try:
            proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=writefd, stderr=writefd, cwd=root, env=env)
            os.close(writefd)
            info["pid"] = proc.pid
            record(name,info)
            while True:
                try:
                    data = os.read(readfd,65536)
                except OSError as ex:
                    if ex.errno == errno.EIO: break
                    raise
                if not data: break
                log.write(data.replace(b"\r\n",b"\n"))
            rc = proc.wait()
            info.update(exit_code=rc, status="passed" if rc == 0 else "failed")
        except Exception as ex:
            info.update(status="runner error",error=str(ex))
        finally:
            os.close(readfd)
        info.update(end=stamp(),seconds=round(time.monotonic()-t,1))
        log.write(("\n"+json.dumps(info)+"\n").encode())
        os.fsync(log.fileno())
        record(name,info)
        print(json.dumps(info),flush=True)
    return info
tests = ["gdn-decode","target-sampling","target-sampling-16","q8-flash-attention"]
with ThreadPoolExecutor(max_workers=3) as pool:
    results = list(pool.map(run, tests))
record("results", results)
sys.exit(int(any(item["status"] != "passed" for item in results)))
