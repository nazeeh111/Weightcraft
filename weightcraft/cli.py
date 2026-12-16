import argparse
import json
import sys
from pathlib import Path


def local(name):
    if (
        not isinstance(name, str)
        or not name.endswith(".safetensors")
        or Path(name).name != name
    ):
        raise ValueError("expected a local .safetensors filename")
    p = Path(name)
    if p.is_symlink():
        raise ValueError("symlinks disabled")
    return p


def run(job, rollback=False, export=None, remote=False):
    from . import Session, load_hf, load_safe, synthesize

    if remote and ("hf" in job or len(json.dumps(job)) > 65536):
        raise ValueError("use the CLI for transformer directories or large jobs")
    model = load_hf(job["hf"]) if "hf" in job else synthesize(job["layers"])
    if "source" in job:
        model = load_safe(model, local(job["source"]) if remote else job["source"])
    session = Session(model)
    probes = job.get("probes", [])
    report = dict(
        initial=session.revision, before=list(map(session.probe, probes)), events=[]
    )
    for step in job.get("steps", []):
        if set(step) - {"base", "targets", "retain", "program", "head"} or (
            "head" in step
        ) == ("program" in step):
            raise ValueError("invalid step")
        args = dict(
            base=step.get("base", session.revision),
            targets=step["targets"],
            retain=step["retain"],
        )
        event = (
            session.extend(step["head"], **args)
            if "head" in step
            else session.apply(step["program"], **args)
        )
        report["events"].append(event)
        if event["status"] == "abstain":
            break
    report["after"] = list(map(session.probe, probes))
    if rollback:
        while session.history:
            session.rollback()
    report.update(final=session.revision, outputs=list(map(session.probe, probes)))
    if export and all(e["status"] == "applied" for e in report["events"]):
        from safetensors.torch import save

        out = local(export) if remote else Path(export)
        if out.suffix != ".safetensors":
            raise ValueError("require .safetensors")
        payload = save(
            {k: v.contiguous().clone() for k, v in session.model.state_dict().items()},
            metadata={"revision": session.revision},
        )
        with out.open("xb") as stream:
            stream.write(payload)
        report["export"] = str(out)
    return report


def inventory(name, output=None):
    from . import inspect_state, inspector
    from safetensors.torch import load_file

    data = load_file(str(name))
    if output:
        with Path(output).open("x") as stream:
            stream.write(inspector(data))
    return inspect_state(data)


TOOLS = [
    dict(
        name="inspect",
        description="Read tensor metadata from a local safetensors file",
        inputSchema=dict(
            type="object",
            properties={"name": dict(type="string")},
            required=["name"],
            additionalProperties=False,
        ),
    ),
    dict(
        name="run",
        description="Synthesize or load a dense model, check edits and retention, optionally roll back or export",
        inputSchema=dict(
            type="object",
            properties=dict(
                job=dict(type="object"),
                rollback=dict(type="boolean"),
                export=dict(type="string"),
            ),
            required=["job"],
            additionalProperties=False,
        ),
    ),
]


def serve():
    for line in sys.stdin:
        ident = None
        try:
            req = json.loads(line)
            if "id" not in req:
                continue
            ident = req["id"]
            method = req["method"]
            params = req.get("params", {})
            if method == "initialize":
                version = params.get("protocolVersion")
                result = dict(
                    protocolVersion=version
                    if version
                    in ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25")
                    else "2025-06-18",
                    serverInfo=dict(name="weightcraft", version="0.1.0"),
                    capabilities={"tools": {}},
                )
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                name = params["name"]
                args = params.get("arguments", {})
                if name == "inspect":
                    value = inventory(local(args["name"]))
                elif name == "run":
                    value = run(**args, remote=True)
                else:
                    raise ValueError("unknown tool")
                result = {
                    "content": [
                        dict(type="text", text=json.dumps(value, allow_nan=False))
                    ]
                }
            else:
                print(
                    json.dumps(
                        dict(
                            jsonrpc="2.0",
                            id=ident,
                            error=dict(code=-32601, message="method not found"),
                        )
                    ),
                    flush=True,
                )
                continue
            response = dict(result=result)
        except Exception as exc:
            response = dict(error=dict(code=-32602, message=str(exc)[:350]))
        print(json.dumps(dict(jsonrpc="2.0", id=ident, **response)), flush=True)


def main():
    p = argparse.ArgumentParser()
    subs = p.add_subparsers(dest="mode", required=True)
    subs.add_parser("mcp")
    show = subs.add_parser("inspect")
    show.add_argument("path")
    show.add_argument("--html")
    execute = subs.add_parser("run")
    execute.add_argument("job", type=Path)
    execute.add_argument("--rollback", action="store_true")
    execute.add_argument("--export")
    args = p.parse_args()
    if args.mode == "mcp":
        return serve()
    result = (
        inventory(args.path, args.html)
        if args.mode == "inspect"
        else run(json.loads(args.job.read_text()), args.rollback, args.export)
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    if any(e["status"] == "abstain" for e in result.get("events", [])):
        sys.exit(2)


if __name__ == "__main__":
    main()
