# Support

Thanks for your interest in smid. This page explains where to ask questions and what details help maintainers reproduce build, bundle, and measurement problems.

## Start with the documentation

Check the [README](README.md), [CLAIMS.md](CLAIMS.md), and the material in `docs` and `documentation` first. Search existing issues and discussions before opening a new thread.

## Questions and design discussion

Use GitHub Discussions for questions about the research direction, bundle format, supported deployments, and how results should be interpreted. Link to the relevant crate, document, or claim where possible.

## Reporting a bug

Open an issue when code or documentation does not behave as described. Please include:

- The commit or release you are using.
- Your operating system, Rust version, and whether you built with Cargo or Docker.
- The GPU model, driver version, and CUDA version for runtime or measurement problems.
- The pinned model, workload, and bundle configuration, without private data or credentials.
- The exact command you ran and the full error message.
- A small reproduction, or the smallest configuration that still shows the problem.

## Reporting a measurement difference

Performance and quality results depend on the full deployment. Include the hardware, model revision, workload, sampling settings, comparison setup, and the raw summary values. Say whether the difference appears on a repeated run, and avoid comparing runs that used different quality settings.

## Security reports

Do not report security vulnerabilities in a public issue. Follow the route in [SECURITY.md](SECURITY.md) so that details stay private until a fix is available.
