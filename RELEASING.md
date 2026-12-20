# Releasing

Publishing runs only from `.github/workflows/release.yml`, when a GitHub release
is published, and each upload waits for an approval. Nothing is uploaded on push.

## One-time setup

1. Make the GitHub repository public (PyPI's page links to it).
2. On pypi.org, under Your account > Publishing, add a pending trusted publisher:
   project `torchaudio-compat`, owner `SebastianAbeSantoso`, repository
   `torchaudio-compat`, workflow `release.yml`, environment `pypi`.
3. In the repository's Settings > Environments, create `pypi` and add yourself as
   a required reviewer.

## Each release

1. Set `version` in `pyproject.toml` and `__version__` in
   `src/torchaudio_compat/__init__.py`, and give the version's entry in
   `CHANGELOG.md` its date.
2. Push, and wait for CI to pass.
3. Publish a GitHub release tagged `v<version>` (for example `v0.4.0`). The job
   stops if the tag and the version differ.
4. Approve the `pypi` deployment when GitHub asks.
