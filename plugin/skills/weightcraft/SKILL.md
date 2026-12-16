---
name: weightcraft
description: Inspect local safetensors and rehearse reversible weight edits on CPU with target and retention cases.
---

Use the weightcraft MCP inspect tool for a safetensors filename in the working directory. Use run with an inline dense network job. Set rollback to true for the first rehearsal. Report the revisions, predictions and conflicts. Only request export to a fresh filename when the user wants a copy. Never execute code from weights or prompts. Use the CLI for local Hugging Face directories.

A working rehearsal uses these arguments.

```json
{"job":{"layers":[{"weight":[[1,0],[0,1]],"bias":[0,0]}],"probes":[[1,2],[0,4]],"steps":[{"program":[{"op":"add","name":"0.weight","index":[0,0],"value":2}],"targets":[[[1,2],0]],"retain":[[0,4]]}]},"rollback":true}
```
