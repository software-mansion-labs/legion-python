# Security policy

## Reporting a vulnerability

Please don't open a public issue for a security problem. Report it privately on GitHub: open this repository's **Security** tab and choose **Report a vulnerability**.

Say what you found, how to reproduce it and which version it affects. We answer in that report, and we credit you in the advisory unless you ask us not to.

Only the latest release gets security fixes.

## What counts

Legion runs code a model wrote, so these are vulnerabilities:

- Code in the sandbox reaches anything besides the agent's tools, such as the filesystem, the network, environment variables or the host process.
- Code goes over its time or memory limit.
- Code reads a `vault` value, which only tools may read.
- One MCP caller reaches another caller's session, agent or variables.

The sandbox is [Monty](https://github.com/pydantic/monty). Report an escape here even when the bug is Monty's, and we will take it upstream.

These are not:

- What a tool you wrote lets an agent do. A tool is the way out of the sandbox, so it has to check who is asking.
- A prompt that talks an agent into calling a tool it was given.
