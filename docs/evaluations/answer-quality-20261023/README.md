# Answer-quality follow-ups, 23 October 2026

**The current E4 follow-up still fails: answer accuracy is 2/18 for both versions.**
The candidate is more selective, with fewer unsupported citations and more correct abstentions.
It does not demonstrate higher answer accuracy, better citation recall or readiness for production.

- [E4 inputs, protocol, baseline/candidate raw results and limits](e4/README.md).
- [Earlier E1/E2/E3 comparisons, including negative results and the E3 evidence-loss incident](history/README.md).
- [Current implementation notes](../../answer-quality-development.md).

The runtime evaluated in E4 is `ffeba12c4d4d64a1e1f003f211dfa1781c64515d`.
Later documentation commits preserve that implementation. The frozen historical v7 record is
unchanged; different datasets must not be treated as an accuracy trend.

The artifact manifests identify exact copies, explicit path redactions and generated summaries.
Git line-ending normalization is disabled for this directory so the published bytes preserve their
recorded hashes. No model weight files are redistributed.

## Dependency provenance

Security update (17 December 2026). The installable lock now pins filelock 4.3.0, msgpack 1.2.3, Mako 1.4.2 and pypdf 6.21.4. The original run used the [October lock](https://github.com/LuxuriantTech/evidencedesk/blob/9e2dd550237f5caedc3c25e80fb7cb460910c846/uv.lock) with SHA-256 `66e5f55726aa07b667cdf8911c95b836eb70c003cca4ef1c9b146370ee4c3372`. The historical results and fingerprints describe that run. No evaluation was rerun with these updates. The E2, E3 and E4 installable copies match the updated root lock. For historical verification, compare the archived bytes to the recorded source digest.
