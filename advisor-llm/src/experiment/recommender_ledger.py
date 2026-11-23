from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from completion import (
    complete,
    record_cache_usage,
    record_reused_llm_response,
    record_reused_llm_usage,
    response_usage,
)
from config import current_llm_provider


# Reuses a response only for an identical full external Recommender request.
class RecommenderResponseLedger:

    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        if not self.directory.is_dir():
            raise ValueError(
                f"Recommender response ledger is not a directory: {self.directory}"
            )

    def _environment_path(self, scope):
        canonical = json.dumps(scope, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return self.directory / f"environment-{sha256(canonical.encode()).hexdigest()}.json"

    def _canonical_registry_path(self, scope):
        canonical = json.dumps(scope, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return self.directory / f"canonical-registry-{sha256(canonical.encode()).hexdigest()}.json"

    @staticmethod
    def _require_environment_scope(scope):
        required = {"episode_id", "query_key", "environment_version"}
        if not isinstance(scope, dict) or set(scope) != required:
            raise ValueError(
                "Environment ledger scope must contain exactly episode_id, "
                "query_key, and environment_version"
            )
        if not all(isinstance(scope[field], str) and scope[field] for field in required):
            raise ValueError("Environment ledger scope values must be non-empty strings")

    @staticmethod
    def _require_recommender_scope(scope):
        required = {
            "episode_id", "query_key", "environment_version", "recommender_id",
        }
        if not isinstance(scope, dict) or set(scope) != required:
            raise ValueError(
                "Recommender ledger scope must contain exactly episode_id, "
                "query_key, environment_version, and recommender_id"
            )
        if not all(isinstance(scope[field], str) and scope[field] for field in required):
            raise ValueError("Recommender ledger scope values must be non-empty strings")

    @staticmethod
    def _require_canonical_registry_scope(scope):
        required = {"episode_id", "environment_version"}
        if not isinstance(scope, dict) or set(scope) != required:
            raise ValueError(
                "Canonical registry scope must contain exactly episode_id and "
                "environment_version"
            )
        if not all(isinstance(scope[field], str) and scope[field] for field in required):
            raise ValueError("Canonical registry scope values must be non-empty strings")

    def load_canonical_registries(self, scope):
        """Load the immutable Book truth shared by every paired policy arm."""
        self._require_canonical_registry_scope(scope)
        path = self._canonical_registry_path(scope)
        if not path.exists():
            return None
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("scope") != scope:
            raise ValueError("Canonical registry scope mismatch")
        registries = record.get("registries")
        if not isinstance(registries, dict) or set(registries) != {
            "canonical_profile_registry", "constraint_assessment_registry",
        } or not all(isinstance(value, dict) for value in registries.values()):
            raise ValueError("Invalid canonical registry ledger record")
        record_cache_usage("canonical_registry_ledger", True)
        return registries

    def store_canonical_registries(self, scope, registries):
        """Persist immutable canonical facts once per episode/environment."""
        self._require_canonical_registry_scope(scope)
        if not isinstance(registries, dict) or set(registries) != {
            "canonical_profile_registry", "constraint_assessment_registry",
        } or not all(isinstance(value, dict) for value in registries.values()):
            raise ValueError("Canonical registries must contain two dictionary records")
        path = self._canonical_registry_path(scope)
        record = {
            "schema_version": 1,
            "scope": scope,
            "registries": registries,
        }
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if existing.get("scope") != scope:
                raise ValueError("Canonical registry scope mismatch")
            merged = {
                name: dict(existing["registries"][name])
                for name in record["registries"]
            }
            for name, values in record["registries"].items():
                for key, value in values.items():
                    previous = merged[name].get(key)
                    if previous is not None and previous != value:
                        raise ValueError(
                            "Canonical registry diverged for a known Book"
                        )
                    merged[name][key] = value
            if merged == existing["registries"]:
                return
            record["registries"] = merged
        record_cache_usage("canonical_registry_ledger", False)
        path.write_text(
            json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def load_environment_unit(self, scope):
        self._require_environment_scope(scope)
        path = self._environment_path(scope)
        if not path.exists():
            return None
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("scope") != scope:
            raise ValueError("Environment ledger scope mismatch")
        record_cache_usage("recommender_environment_ledger", True)
        return record["unit"]

    def store_environment_unit(self, scope, unit):
        self._require_environment_scope(scope)
        path = self._environment_path(scope)
        record = {"schema_version": 1, "scope": scope, "unit": unit}
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != record:
                raise ValueError("Environment ledger unit mismatch")
            return
        record_cache_usage("recommender_environment_ledger", False)
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def complete(self, client, *, actor, task, **kwargs):
        ledger_scope = kwargs.pop("ledger_scope", None)
        self._require_recommender_scope(ledger_scope)
        request = {
            "provider": current_llm_provider(),
            "actor": actor,
            "task": task,
            "ledger_scope": ledger_scope,
            "kwargs": kwargs,
        }
        try:
            canonical = json.dumps(
                request,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        except TypeError as error:
            raise ValueError(
                f"Recommender request is not JSON serializable: {error}"
            ) from error

        path = self.directory / f"{sha256(canonical.encode('utf-8')).hexdigest()}.json"
        if path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("request") != request:
                raise ValueError(
                    f"Recommender ledger request mismatch at {path}"
                )
            response = record.get("response") or {}
            if not isinstance(response.get("content"), str):
                raise ValueError(f"Invalid Recommender ledger response at {path}")
            record_reused_llm_usage(
                actor=actor,
                task=task,
                model=kwargs.get("model"),
                max_tokens=kwargs.get("max_tokens"),
                usage=response.get("usage"),
            )
            record_cache_usage("recommender_response_ledger", True)
            replayed_response = SimpleNamespace(
                model=response.get("model"),
                choices=[SimpleNamespace(
                    message=SimpleNamespace(content=response["content"]),
                )],
            )
            record_reused_llm_response(
                actor,
                task,
                kwargs,
                replayed_response,
                response["usage"],
            )
            return replayed_response

        record_cache_usage("recommender_response_ledger", False)
        response = complete(client, actor=actor, task=task, **kwargs)
        content = response.choices[0].message.content
        if not isinstance(content, str):
            raise ValueError("Recommender response content must be a string")
        path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "request": request,
                    "response": {
                        "model": getattr(response, "model", None),
                        "content": content,
                        "usage": response_usage(response),
                    },
                },
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            ) + "\n",
            encoding="utf-8",
        )
        return response
