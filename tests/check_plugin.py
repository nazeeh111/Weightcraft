"""Pass the plugin directory actually installed by Codex."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

plugin = Path(sys.argv[1])
entry = json.loads((plugin / ".codex-plugin/plugin.json").read_text())
assert (plugin / entry["skills"] / "weightcraft/SKILL.md").is_file()
server = json.loads((plugin / entry["mcpServers"]).read_text())["mcpServers"][
    "weightcraft"
]
job = json.loads(Path("examples/repair.json").read_text())
msgs = [
    (
        "initialize",
        dict(
            protocolVersion="2025-06-18",
            capabilities={},
            clientInfo=dict(name="test", version="1"),
        ),
    ),
    ("notifications/initialized", {}),
    ("tools/list", {}),
    (
        "tools/call",
        dict(
            name="run",
            arguments=dict(job=job, rollback=True, export="demo.safetensors"),
        ),
    ),
    ("tools/call", dict(name="inspect", arguments=dict(name="demo.safetensors"))),
]
with tempfile.TemporaryDirectory() as tmp:
    p = subprocess.run(
        [server["command"], *server["args"]],
        cwd=tmp,
        check=True,
        text=True,
        capture_output=True,
        input="".join(
            json.dumps(
                dict(jsonrpc="2.0", method=m, params=a, **({} if i == 1 else {"id": i}))
            )
            + "\n"
            for i, (m, a) in enumerate(msgs)
        ),
    )
    init, tools, edit, read = [
        json.loads(line)["result"] for line in p.stdout.splitlines()
    ]
    assert init["serverInfo"]["name"] == "weightcraft"
    assert {t["name"] for t in tools["tools"]} == {"inspect", "run"}
    result = json.loads(edit["content"][0]["text"])
    assert (
        result["before"] == result["outputs"] == [1, 1]
        and result["after"] == [0, 1]
        and result["initial"] == result["final"]
    )
    assert json.loads(read["content"][0]["text"])["0.weight"]["shape"] == [2, 2]
    print("MCP rehearsal, export, rollback and inspection passed", result["initial"])
