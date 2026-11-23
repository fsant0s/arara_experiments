"""Certified equivalence that lets a campaign keep artifacts across versions.

``scripts/certify_query_context_equivalence.py`` proves offline that preserved
episodes and runs remain valid under today's environment and appends a sealed
certificate to ``<output>/environment_equivalence.jsonl``.  The runner accepts
a preserved artifact whose identities differ from today's only when a
certificate binds its exact file, its recorded identities, and today's
environment, source, and policy identities, so any later divergence voids it.
"""

from hashlib import sha256
import json
from pathlib import Path


CERTIFICATE_FILE = "environment_equivalence.jsonl"
QUERY_CONTEXT_SCHEMA_EQUIVALENCE = "QUERY_CONTEXT_SCHEMA_EQUIVALENCE"
# Identity fields that differ by construction across a certified equivalence.
IDENTITY_FIELDS = ("code_revision", "working_tree_sha256", "source_sha256", "environment_version")


def canonical_sha256(value):
    return sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def seal(body):
    if "certificate_sha256" in body:
        raise ValueError("certificate body must not contain its own seal")
    return {**body, "certificate_sha256": canonical_sha256(body)}


def load_certificates(output_dir):
    path = Path(output_dir) / CERTIFICATE_FILE
    if not path.exists():
        return []
    certificates = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        certificate = json.loads(line)
        body = {key: value for key, value in certificate.items() if key != "certificate_sha256"}
        if canonical_sha256(body) != certificate.get("certificate_sha256"):
            raise ValueError(f"Equivalence certificate {path}:{line_number} is not intact")
        certificates.append(certificate)
    return certificates


def append_certificate(output_dir, certificate):
    """Append once; an identical certificate is never written twice."""
    if any(
        existing["certificate_sha256"] == certificate["certificate_sha256"]
        for existing in load_certificates(output_dir)
    ):
        return False
    path = Path(output_dir) / CERTIFICATE_FILE
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(certificate, ensure_ascii=False, sort_keys=True) + "\n")
    return True


def applicable_certificate(certificates, *, environment_sha256, source_sha256, policy_sha256):
    """The latest certificate issued for exactly today's identities."""
    today = {
        "environment_version": environment_sha256,
        "source_sha256": source_sha256,
        "policy_snapshot": policy_sha256,
    }
    matches = [certificate for certificate in certificates if certificate["to"] == today]
    return matches[-1] if matches else None


def certifies(certificate, artifacts, relative_path, file_sha256, configuration):
    """Whether ``certificate`` covers this exact preserved episode or run file."""
    if certificate is None:
        return False
    return (
        certificate[artifacts].get(relative_path) == file_sha256
        and configuration.get("source_sha256") == certificate["from"]["source_sha256"]
        and configuration.get("environment_version", {}).get("sha256")
        == certificate["from"]["environment_version"]
    )


def as_recorded(value):
    """The JSON form in which artifacts store a snapshot (tuples become lists)."""
    return json.loads(json.dumps(value, ensure_ascii=False))


def without_identities(configuration):
    return as_recorded({
        key: value for key, value in configuration.items() if key not in IDENTITY_FIELDS
    })
