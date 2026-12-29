# Security Policy

This project includes exchange connectors and trading code.

## Reporting a vulnerability

Report it privately with GitHub private vulnerability reporting: on this
repository, open **Security**, then **Report a vulnerability**. Please do not
open a public issue or publish exploit details before a fix is available.

Include the affected file or component, the impact, a minimal reproduction, and
whether credentials, accounts or orders could be affected. Do not include live
keys, tokens, account numbers or proprietary data.

## In scope

- Credential handling.
- Exchange and order-placement code.
- The checks on formulas and user strategy code. They reduce mistakes; they are
  not a security boundary for running untrusted code.

## Supported versions

Only the latest release.
