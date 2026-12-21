# Security

Smid’s default surface is research libraries for offline specialization and
exactness tooling. Treat the runtime and especially the optional `ops/` lab
harness as **untrusted for production** until you have audited them yourself.

## Reporting

Please report security issues privately through GitHub:
**[Report a vulnerability](https://github.com/local-llm-net/smid/security/advisories/new)**
(Security tab → "Report a vulnerability"). You can also write to
**hello@neul-labs.com**. Include:

- affected revision (git SHA)
- impact description
- minimal reproduction if available

Do not open a public GitHub issue for credential leaks, remote code execution,
or provider-account takeover paths until a fix or disclosure plan exists.

## Notes

- Never commit `.env`, keys, or provider credentials. Use `.env.example` as the
  shape only; lab tools take `--env-file` explicitly.
- Paid GPU workflows (`ops/`) require `--confirm-spend`. Destructive provider
  cleanup requires `--destroy --confirm-destroy`.
- Prefer typed clients over hand-built provider URLs. Do not put secrets in
  query strings.
- Campaign onstart paths are designed for short-lived presigned object URLs
  rather than long-lived storage keys on rented machines.
