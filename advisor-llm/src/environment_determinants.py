"""A closed inventory of local code and data that defines an environment."""

import ast
from copy import deepcopy
from hashlib import sha256
import importlib.util
import inspect
from pathlib import Path
import sys

import advisor.context.query_context as query_context_module
import advisor.context.books.constraints as constraints_module
import advisor.context.books.enrichment as enrichment_module
import advisor.context.books.extractor as extractor_module
import advisor.context.books.knowledge as knowledge_module
import advisor.context.books.preparation as book_preparation_module
import advisor.context.books.profile as profile_module

from advisor.context.books.constraints import (
    BOOK_CONSTRAINT_ASSESSMENT_PROMPT,
    EVIDENCE_FIELDS,
)
from advisor.context.books.extractor import (
    BOOK_EXTRACTION_SYSTEM_PROMPT,
)
from advisor.context.books.knowledge import (
    BOOK_KNOWLEDGE_PROMPT,
    BOOK_KNOWLEDGE_SCHEMA,
    GOOGLE_BOOKS_URL,
    OPEN_LIBRARY_SEARCH_URL,
)
from advisor.context.books.profile import (
    BOOK_PROFILING_SYSTEM_PROMPT,
    BOOK_PROFILE_SCHEMA,
)
from advisor.context.query_context import (
    QUERY_CONTEXT_EXTRACTION_PROMPT,
    QUERY_CONTEXT_SCHEMA,
    SUPPORTED_CONSTRAINT_NAMES,
)
from config import (
    ADVISOR_LLM,
    STRUCTURED_OUTPUT_PARAMETERS,
    llm_options,
    llm_provider_configuration,
    llm_task_provider,
    use_llm_provider,
)
from feature_space import FEATURE_DEFINITIONS, FEATURE_DOMAINS, FEATURE_INFERENCE_RULES


CANONICAL_ENVIRONMENT_TASKS = frozenset({
    "book_extraction",
    "book_knowledge",
    "book_profile",
    "book_constraint_assessment",
})

_ENVIRONMENT_ROOT_MODULES = (
    query_context_module,
    extractor_module,
    knowledge_module,
    profile_module,
    constraints_module,
    enrichment_module,
    book_preparation_module,
)

_SOURCE_ROOT = Path(__file__).resolve().parent
ENVIRONMENT_IMPORT_EXCLUSIONS = {
    "config": (
        "Runtime configuration is recorded explicitly as task options, provider "
        "configuration, and feature domains rather than as source code."
    ),
    "llm_client": (
        "Client construction is transport plumbing; provider and task behavior "
        "are recorded explicitly."
    ),
}


def prompt_snapshot(prompt):
    return {
        "sha256": sha256(prompt.encode("utf-8")).hexdigest(),
        "text": prompt,
    }


def _module_source_path(module_name):
    module = sys.modules.get(module_name)
    try:
        source_path = inspect.getsourcefile(module) if module is not None else None
    except TypeError:
        source_path = None
    if source_path is None:
        specification = importlib.util.find_spec(module_name)
        source_path = None if specification is None else specification.origin
    if source_path is None:
        raise ValueError(f"Environment module has no source file: {module_name}")
    return Path(source_path)


def module_snapshot(module):
    module_name = module if isinstance(module, str) else module.__name__
    source_path = _module_source_path(module_name)
    source = source_path.read_bytes()
    return {
        "module": module_name,
        "path": source_path.name,
        "sha256": sha256(source).hexdigest(),
    }


def _imported_module_names(module_name):
    source_path = _module_source_path(module_name)
    syntax = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    package = module_name.rpartition(".")[0]
    imported = set()
    for node in ast.walk(syntax):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                prefix = "." * node.level + (node.module or "")
                base = importlib.util.resolve_name(prefix, package)
                if node.module is None:
                    imported.update(f"{base}.{alias.name}" for alias in node.names)
                else:
                    imported.add(base)
            elif node.module:
                imported.add(node.module)
    return imported


def _is_local_module(module_name):
    try:
        specification = importlib.util.find_spec(module_name)
        source_path = None if specification is None else specification.origin
        if source_path is None:
            return False
        Path(source_path).resolve().relative_to(_SOURCE_ROOT)
    except (ImportError, ModuleNotFoundError, ValueError):
        return False
    return True


def environment_module_names():
    """Derive the transitive local-import closure from environmental roots."""
    pending = {module.__name__ for module in _ENVIRONMENT_ROOT_MODULES}
    pending.add(__name__)
    covered = set()
    while pending:
        module_name = pending.pop()
        if module_name in covered:
            continue
        covered.add(module_name)
        for imported in _imported_module_names(module_name):
            if imported in ENVIRONMENT_IMPORT_EXCLUSIONS:
                continue
            if _is_local_module(imported):
                pending.add(imported)
    return tuple(sorted(covered))


def uncovered_local_environment_imports():
    covered = set(environment_module_names())
    uncovered = {}
    for module_name in covered:
        missing = sorted(
            imported for imported in _imported_module_names(module_name)
            if _is_local_module(imported)
            and imported not in covered
            and imported not in ENVIRONMENT_IMPORT_EXCLUSIONS
        )
        if missing:
            uncovered[module_name] = missing
    return uncovered


def environment_module_snapshots():
    """Hash the closed local-import set, so helpers cannot escape it."""
    uncovered = uncovered_local_environment_imports()
    if uncovered:
        raise RuntimeError(f"Uncovered local environment imports: {uncovered}")
    return [module_snapshot(module_name) for module_name in environment_module_names()]


def _provider_snapshot(configuration, task):
    provider = llm_task_provider(configuration, task)
    with use_llm_provider(provider):
        provider_configuration = llm_provider_configuration()
    return {
        "name": provider,
        **{
            field: deepcopy(provider_configuration[field])
            for field in (
                "base_url",
                "base_url_env",
                "request_extra_body",
                "structured_output_extra_body",
            )
            if field in provider_configuration
        },
    }


def task_options(configuration, task, model=None):
    provider = llm_task_provider(configuration, task)
    with use_llm_provider(provider):
        return llm_options(configuration, model=model, task=task)


def canonical_book_determinants(models, llm_configuration=ADVISOR_LLM):
    """Determinants of cached Book knowledge and profile truth."""
    return {
        "feature_domains": deepcopy(FEATURE_DOMAINS),
        "feature_definitions": {
            "definitions": deepcopy(FEATURE_DEFINITIONS),
            "rules": list(FEATURE_INFERENCE_RULES),
        },
        "structured_output": deepcopy(STRUCTURED_OUTPUT_PARAMETERS),
        "bibliographic_lookup": {
            "google_books_url": GOOGLE_BOOKS_URL,
            "open_library_search_url": OPEN_LIBRARY_SEARCH_URL,
            "module": module_snapshot(knowledge_module),
        },
        "knowledge": {
            "task_options": task_options(
                llm_configuration, "book_knowledge", models["book_knowledge"],
            ),
            "provider": _provider_snapshot(llm_configuration, "book_knowledge"),
            "prompt": prompt_snapshot(BOOK_KNOWLEDGE_PROMPT),
            "schema": deepcopy(BOOK_KNOWLEDGE_SCHEMA),
            "module": module_snapshot(knowledge_module),
        },
        "profile": {
            "task_options": task_options(
                llm_configuration, "book_profile", models["book_profile"],
            ),
            "provider": _provider_snapshot(llm_configuration, "book_profile"),
            "prompt": prompt_snapshot(BOOK_PROFILING_SYSTEM_PROMPT),
            "schema": deepcopy(BOOK_PROFILE_SCHEMA),
            "module": module_snapshot(profile_module),
        },
    }


def query_context_determinants(advisor_model, llm_configuration=ADVISOR_LLM):
    return {
        "prompt": prompt_snapshot(QUERY_CONTEXT_EXTRACTION_PROMPT),
        "schema": deepcopy(QUERY_CONTEXT_SCHEMA),
        "constraint_names": list(SUPPORTED_CONSTRAINT_NAMES),
        "task_options": task_options(
            llm_configuration, "query_context", advisor_model,
        ),
        "provider": _provider_snapshot(llm_configuration, "query_context"),
        "module": module_snapshot(query_context_module),
    }


def environment_determinants(advisor_model=None):
    models = {
        task: task_options(ADVISOR_LLM, task, advisor_model)["model"]
        for task in CANONICAL_ENVIRONMENT_TASKS
    }
    extraction_options = task_options(
        ADVISOR_LLM, "book_extraction", advisor_model,
    )
    constraint_options = task_options(
        ADVISOR_LLM, "book_constraint_assessment", advisor_model,
    )
    canonical_book = canonical_book_determinants(models)
    components = {
        "feature_domains": deepcopy(FEATURE_DOMAINS),
        "structured_output": deepcopy(STRUCTURED_OUTPUT_PARAMETERS),
        "canonical_task_options": {
            task: task_options(ADVISOR_LLM, task, advisor_model)
            for task in sorted(CANONICAL_ENVIRONMENT_TASKS)
        },
        "extraction": {
            "task_options": extraction_options,
            "provider": _provider_snapshot(ADVISOR_LLM, "book_extraction"),
            "prompt": prompt_snapshot(BOOK_EXTRACTION_SYSTEM_PROMPT),
            "module": module_snapshot(extractor_module),
        },
        "bibliographic_lookup": canonical_book["bibliographic_lookup"],
        "canonical_profile": {
            "feature_domains": canonical_book["feature_domains"],
            "feature_definitions": canonical_book["feature_definitions"],
            "structured_output": canonical_book["structured_output"],
            "knowledge": canonical_book["knowledge"],
            "profile": canonical_book["profile"],
        },
        "constraints": {
            "task_options": constraint_options,
            "provider": _provider_snapshot(
                ADVISOR_LLM, "book_constraint_assessment",
            ),
            "prompt": prompt_snapshot(BOOK_CONSTRAINT_ASSESSMENT_PROMPT),
            "evidence_fields": {
                name: sorted(fields) for name, fields in EVIDENCE_FIELDS.items()
            },
            "module": module_snapshot(constraints_module),
        },
        "query_context": query_context_determinants(advisor_model),
        "environment_modules": environment_module_snapshots(),
    }
    return components
