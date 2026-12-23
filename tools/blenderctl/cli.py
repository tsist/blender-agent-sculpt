"""Single-product command line. No remote services or general script execution."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from protocol import ROOT, SCHEMA, Failure, atomic_json, digest, envelope, read_json, timeout_value
from sculpt_actions import ACTIONS
from batch_contract import launch_binding
from runner import normalize, supervise


def require(condition, message):
    if not condition:
        raise Failure("INVALID_REQUEST", message)


def discover():
    rows = []
    editions = [
        ("viewport", "0.7.0", "默认", "同窗实时视口雕刻、组合选区排除、刚性跟随地标、中线护栏、在线体检与截面"),
        ("batch", "0.2.1", "可用", "同拓扑查询、预演、应用、重放和按笔撤回（默认 X 对称与穿层拦截）"),
        ("studio", "0.5.2", "试用", "有序批次、局部重算和独立重开"),
        ("pinpoint", "view-mark/1", "只读", ACTIONS["pinpoint"]),
        *((action, "0.1.0", "冻结", title) for action, title in ACTIONS.items() if action != "pinpoint")]
    for action, version, status, label in editions:
        rows.append(dict(action_id="sculpt." + action, cli_command="sculpt " + action,
                         version=version, status=status, label=label))
    return envelope("discover", data=dict(
        platform="Windows x64", selected_blender=dict(version="5.3.0", build="02f0899d78e3"),
        actions=dict(product="sculpt", matched=len(rows), items=rows)))


def parse():
    p = argparse.ArgumentParser(description="Agent Sculpt | Windows Blender 5.3.0")
    p.add_argument("--jobs-dir", type=Path, default=ROOT / "runtime" / "jobs")
    p.add_argument("--timeout", type=int, default=300, help="Seconds")
    p.add_argument("--compact", action="store_true", help="Compact single-line JSON output")
    p.add_argument("--async", dest="background", action="store_true",
                   help="Submit an isolated disk operation and return its job ID")
    commands = p.add_subparsers(dest="product", required=True)
    d = commands.add_parser("discover", help="List the installed sculpt commands")
    d.add_argument("--product", dest="requested_product", choices=["sculpt"], default="sculpt")
    d.add_argument("--actions", action="store_true")
    d.add_argument("--limit", type=int, default=100)
    jobs = commands.add_parser("job", help="Inspect a disk job or request cancellation")
    jobs.add_argument("action", choices=["status", "result", "cancel"])
    jobs.add_argument("id")
    # Let the viewport and studio clients own their complete option grammars.
    sc = commands.add_parser("sculpt", help="Edit a separate Blender working copy")
    modes = sc.add_subparsers(dest="action", required=True)
    for action, title in {"batch": "0.2.1 query / preview / apply / replay / undo", **ACTIONS}.items():
        cmd = modes.add_parser(action, help=title, description=title)
        cmd.add_argument("--manifest", type=Path, required=True)
    modes.add_parser("viewport", help="0.7.0 interactive isolated-viewport sculpting", add_help=False)
    modes.add_parser("studio", help="0.5.2 ordered editing sessions", add_help=False)
    ext = commands.add_parser("extension", help="Only the packaged read-only sheet sampler")
    ext.add_argument("action", choices=["run"])
    ext.add_argument("--manifest", type=Path, required=True)
    argv = sys.argv[1:]
    for i in range(len(argv) - 1):
        if argv[i] == "sculpt" and argv[i + 1] in ("studio", "viewport"):
            opts = p.parse_args(argv[:i + 2])
            return opts, argv[i + 2:]
    return p.parse_args(argv), []


def blender():
    exe = Path(os.environ.get("BLENDER_EXE", ""))
    require(os.name == "nt" and exe.is_absolute() and exe.is_file()
            and exe.name.lower() == "blender.exe", "Set BLENDER_EXE to an absolute Blender 5.3.0 blender.exe path")
    return exe.resolve()


def session(args, rest):
    require(not args.background, "Studio manages its own background session")
    require(not any(x.split("=")[0] in ("--jobs-dir", "--blender", "--timeout")
                    for x in rest), "Pass global options before sculpt studio")
    sys.path.insert(0, str(HERE.parent / "sculpt_studio"))
    import client
    host = "blender.exe" if any(x in rest for x in ("--help", "-h")) else str(blender())
    os.environ["BLENDER_AGENT_SCULPT_ROOT"] = str(ROOT)
    sys.argv = ["sculpt studio", *rest, "--blender", host, "--jobs-dir", str(args.jobs_dir.resolve()),
                "--timeout", str(args.timeout)]
    a = client.parse()
    try:
        return client.run(a)
    except Exception as exc:
        return dict(ok=False, id=a.id, error=str(exc))


def viewport_session(args, rest):
    require(not args.background, "Viewport manages its own isolated desktop session")
    require(not any(x.split("=")[0] in ("--jobs-dir", "--blender")
                    for x in rest), "Pass --jobs-dir and BLENDER_EXE before sculpt viewport")
    sys.path.insert(0, str(HERE.parent))
    from sculpt_studio import viewport_client
    is_help = any(x in rest for x in ("--help", "-h"))
    host = "blender.exe" if is_help else str(blender())
    os.environ["BLENDER_AGENT_SCULPT_ROOT"] = str(ROOT)
    has_timeout = any(x.split("=")[0] == "--timeout" for x in rest)
    forwarded = [*rest, "--blender", host, "--jobs-dir", str(args.jobs_dir.resolve())]
    if not has_timeout:
        forwarded.extend(["--timeout", str(args.timeout)])
    sys.argv = ["sculpt viewport", *forwarded]
    try:
        return viewport_client.main()
    except SystemExit as exc:
        if exc.code in (0, None):
            raise
        return dict(ok=False, error=f"Invalid sculpt viewport arguments (exit {exc.code})")
    except Exception as exc:
        return dict(ok=False, error=str(exc))


def inspect_job(args):
    require(re.fullmatch("[a-f0-9]{32}", args.id), "Expected a submitted job ID")
    folder = args.jobs_dir.resolve() / args.id
    require(folder.resolve() == folder and (folder / "launch.json").is_file(), "Unknown job")
    result = folder / "result.json"
    if result.is_file():
        return read_json(result)
    if args.action == "cancel":
        (folder / "cancel").touch(exist_ok=True)
    status = folder / "status.json"
    row = read_json(status) if status.is_file() else dict(state="queued")
    row["cancel_requested"] = (folder / "cancel").is_file()
    row["finished"] = False
    return envelope("job." + args.action, args.id, data=row)


def execute():
    args, rest = parse()
    if args.product == "discover":
        return discover(), args.compact
    if args.product == "job":
        return inspect_job(args), args.compact
    timeout_value(args.timeout)
    if args.action == "viewport":
        return viewport_session(args, rest), args.compact
    if args.action == "studio":
        return session(args, rest), args.compact
    exe = blender()
    command = args.product + "." + args.action
    require(args.manifest.stat().st_size <= 12 << 20, "Manifest exceeds 12 MiB")
    params = normalize(dict(manifest=read_json(args.manifest)), command)
    request = dict(schema_version=SCHEMA, command=command, params=params)
    launch = dict(timeout=args.timeout, submitted=time.time(), **launch_binding(request))
    name = uuid.uuid4().hex
    job = args.jobs_dir.resolve() / name
    job.mkdir(parents=True, exist_ok=False)
    atomic_json(job / "request.json", request)
    atomic_json(job / "launch.json", launch)
    stamp = digest(job / "launch.json")
    if not args.background:
        return supervise(job, exe, stamp), args.compact
    with (job / "supervisor.log").open("xb") as log:
        subprocess.Popen([sys.executable, "-B", "-I", "-X", "utf8", str(HERE / "runner.py"),
                          str(job), str(exe), stamp], cwd=job, stdin=subprocess.DEVNULL,
                         stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
    return envelope("job.submit", name, data=dict(command=command), artifacts=dict(job_directory=str(job))), args.compact


if __name__ == "__main__":
    compact = False
    try:
        answer, compact = execute()
    except SystemExit:
        raise
    except Exception as exc:
        answer = envelope(error=dict(code=getattr(exc, "code", "INVALID_REQUEST"), message=str(exc)))
    print(json.dumps(answer, ensure_ascii=False, allow_nan=False,
                     separators=(",", ":") if compact else None))
    sys.exit(0 if answer["ok"] else 4)
