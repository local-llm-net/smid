# Security

Smid is an experimental research prototype. Treat it as untrusted code for
production serving until you have audited it yourself.

## Reporting

Please report security issues privately to **hello@neul-labs.com** with:

- affected revision (git SHA)
- impact description
- minimal reproduction if available

Do not open a public GitHub issue for credential leaks, remote code execution,
or provider-account takeover paths until we confirm a fix or disclosure plan.

## Operational notes

- Never commit `.env`, keys, or provider credentials. Use `.env.example` as the
  shape only and pass `--env-file` explicitly.
- Paid GPU workflows require `--confirm-spend`. Destructive provider cleanup
  requires `--destroy --confirm-destroy`.
- Prefer typed clients over hand-built provider URLs. Do not put secrets in
  query strings.
- Campaign and smoke onstart paths are designed to use short-lived presigned
  object URLs rather than long-lived storage keys on rented machines.
