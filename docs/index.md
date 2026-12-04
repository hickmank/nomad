# Nomad: Connecting AI Agents to SciFMs

**Nomad** is a lightweight runtime for serving scientific foundation models
(SciFMs) to AI agents.

It focuses on two things:

- **Serve models at scale.** Run *N* PyTorch models across *M* GPUs through a
unified inference interface. Nomad handles loading, scheduling, batching, and
packaging, whether your weights live on Hugging Face, local storage, or in
Git/Git LFS.

- **Programmatic Tool Calling.** Nomad exposes MCP tools as typed Python callables
inside a sandbox, so agents can call and compose them efficiently within an
existing execution environment.

Built on the [**Model Context Protocol (MCP)**](https://modelcontextprotocol.io),
Nomad is agent-agnostic and designed for both HPC and local inference. It makes
SciFMs easier to package, deploy, and integrate into real agent workflows.


## Start Here

```{page-cards}
/guides/getting-started
/guides/model-builder
/deployments/guide
/guides/developer
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Sections

guides/index
reference/index
deployments/index
changelog
```
