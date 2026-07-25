# Security Policy

## Supported versions

GatedSemanticCache is a pre-1.0 open-source project. Security fixes are applied
to the latest commit on the default branch.

## Reporting a vulnerability

Please do not open a public issue for a suspected vulnerability or data leak.
Use GitHub's private vulnerability reporting for this repository. If that
feature is unavailable, contact the repository owner through the private
contact method on their GitHub profile.

Include the affected version or commit, reproduction steps, expected impact,
and any suggested mitigation. Please avoid including real customer prompts,
cached answers, API keys, or other sensitive data.

## Data-handling considerations

- Queries and cached answers may contain sensitive information. Callers must
  choose appropriate namespaces, scope keys, retention, and storage controls.
- OpenAI embedding, judge, and live-answer backends transmit configured prompt
  content to the selected provider.
- The optional neighbor judge can receive a bounded preview of cached answers.
- The default SQLite and FAISS files are local artifacts and are not encrypted
  by this project.

This project reduces unsafe answer reuse; it is not an authorization boundary
or a substitute for tenant isolation, access control, encryption, and audit
policy in the calling application.
