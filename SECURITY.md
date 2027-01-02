# Security Policy

## Report a security issue

Open [Security Advisories](https://github.com/motis-project/motis/security/advisories)
and click **Report a vulnerability**. If the button is missing, ask how to
contact a maintainer privately in the [MOTIS Matrix room](https://matrix.to/#/#motis:matrix.org).

> [!CAUTION]
> Do not post details in public issues, pull requests, or chat.

Please include:

- Your MOTIS version (`motis --version`) or commit hash.
- Which component is affected and which settings or input formats matter.
- What happened, what you expected, and who or what could be affected.

If you include logs, example data, or parts of your `config.yml`, remove
credentials and personal data. Do not attach private feeds.

## Scope and versions

This policy covers MOTIS and its official releases, including the HTTP API,
web UI, data importers, and handling of real-time feeds such as GTFS-RT, SIRI,
and GBFS. If the issue is specific to a deployment, contact its operator.
Only test instances you run or have permission to test.

Please check the [latest release](https://github.com/motis-project/motis/releases/latest)
if possible. You can still report issues in older versions, but fixes may not
be backported.

## What happens next

Please wait until a fix or workaround is available before sharing details
publicly. If we publish an advisory, it will list affected versions and what
users can do.
