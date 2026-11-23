#!/usr/bin/env python3
"""Render recorded experiment runs as local, auditable HTML reports."""

import argparse
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advisor.selector_contract import (
    FORBIDDEN_ADVISOR_CONTEXT_FIELDS,
    is_forbidden_advisor_context_key,
    is_forbidden_advisor_context_value,
)


TRACE_PRIVATE_FIELDS = FORBIDDEN_ADVISOR_CONTEXT_FIELDS | {
    "counts",
    "probabilities",
    "expected_decision_change_probability",
    "sampled_value",
    "uniform_action_rng",
    "rng",
    "draws",
    "seeds",
    "perceived_utility_before",
    "perceived_utility_after",
    "previous_perceived_utility",
    "forced_by_attention_exhaustion",
    "choice_threshold",
    "choice_threshold_score",
    "choice_acceptance_k",
    "acceptance_k",
    "attention_budget_quantile",
    "attention_budget",
    "cognitive_units",
    "search_willingness",
    "continuation_draw",
    "continuation_index",
    "abandonment_draw",
    "abandonment_index",
    "private_random_draw_history",
    "current_query_key",
    "recommender_response_cache",
    "ledger_scope",
}


STYLE = """
body { background:#f6f7fb; color:#172033; font:15px/1.5 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; margin:0; }
main { max-width:1180px; margin:auto; padding:28px 20px 56px; }
h1,h2,h3 { line-height:1.2; } h1 { margin-bottom:4px; } h2 { margin-top:36px; }
a { color:#145cc5; } .muted { color:#637086; } .meta { display:flex; flex-wrap:wrap; gap:8px; margin:14px 0; }
.badge { background:#e7ebf4; border-radius:999px; padding:3px 9px; font-size:12px; } .chosen { background:#ccefd8; } .abandoned,.error { background:#ffd9d9; }
.card,.message,.decision { background:#fff; border:1px solid #dce1eb; border-radius:10px; box-shadow:0 1px 2px #16213a0a; margin:12px 0; padding:15px; }
.message { max-width:88%; white-space:pre-wrap; } .message.USER { margin-left:auto; background:#e9f2ff; } .message.ADVISOR { background:#f1ebff; }
.message.RECOMMENDERS { background:#eef8ed; } .message.SYSTEM { background:#fff9e8; }
.message-head { color:#506078; font-size:12px; font-weight:700; margin-bottom:8px; }
.decision { border-left:5px solid #7755bf; } .event { border-left:4px solid #b6c1d4; }
.grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr)); gap:10px; } .field { background:#f6f8fc; border-radius:7px; padding:9px; overflow-wrap:anywhere; }
.field strong { display:block; font-size:12px; color:#526078; } pre { background:#101827; color:#e7edf9; border-radius:8px; overflow:auto; padding:12px; white-space:pre-wrap; overflow-wrap:anywhere; }
details { margin-top:10px; } summary { cursor:pointer; font-weight:600; } table { width:100%; border-collapse:collapse; background:#fff; } th,td { border:1px solid #dce1eb; padding:8px; text-align:left; vertical-align:top; } th { background:#eef2f8; }
input { border:1px solid #b9c4d8; border-radius:7px; font:inherit; padding:9px; width:min(460px,100%); } .hidden { display:none; }
code { font-size:.9em; } .notice { border-left:4px solid #cc8e15; padding:8px 12px; background:#fff8e8; }
"""


def json_text(value):
    return escape(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def value_text(value):
    if isinstance(value, (dict, list)):
        return "<pre>" + json_text(value) + "</pre>"
    return escape(str(value))


def heading(title, level=2):
    return f"<h{level}>{escape(title)}</h{level}>"


def document(title, body):
    return "<!doctype html><html lang='pt-BR'><head><meta charset='utf-8'>" \
        f"<title>{escape(title)}</title><style>{STYLE}</style></head>" \
        f"<body><main>{body}</main></body></html>"


def metadata_grid(fields):
    rendered = []
    for name, value in fields.items():
        value = public_value(value)
        if value is None:
            continue
        rendered.append(
            "<div class='field'><strong>" + escape(name) + "</strong>"
            + value_text(value) + "</div>"
        )
    return "<div class='grid'>" + "".join(rendered) + "</div>"


def raw_details(label, value, open_by_default=False):
    attribute = " open" if open_by_default else ""
    return (
        f"<details{attribute}><summary>{escape(label)}</summary>"
        f"<pre>{json_text(public_value(value))}</pre></details>"
    )


def public_value(value):
    """Remove simulation-private and unrevealed canonical fields for display."""
    if isinstance(value, dict):
        return {
            key: public_value(nested)
            for key, nested in value.items()
            if key not in TRACE_PRIVATE_FIELDS
            and not is_forbidden_advisor_context_key(key)
            and not (
                key == "outcome"
                and value.get("request_decision") is not None
            )
        }
    if isinstance(value, list):
        return [public_value(item) for item in value]
    if is_forbidden_advisor_context_value(value):
        return None
    return value


def public_final_state(final_state):
    final_state = final_state if isinstance(final_state, dict) else {}
    user_state = final_state.get("final_user_state", {})
    book_states = user_state.get("book_states", {})
    return {
        "status": final_state.get("status"),
        "initiative": final_state.get("initiative"),
        "user_turns": final_state.get("user_turns"),
        "interaction_effort_units": final_state.get("interaction_effort_units"),
        "chosen_book_ids": final_state.get("chosen_book_ids", []),
        "revealed_preferences": user_state.get("revealed_preferences", {}),
        "books": {
            book_id: {
                "feedback": state.get("status"),
                "visible_features": state.get("visible_features", {}),
            }
            for book_id, state in book_states.items()
        },
    }


def render_visible_message(event):
    data = event.get("data", {})
    sender = str(data.get("sender", "SYSTEM"))
    recipient = str(data.get("recipient", ""))
    message_type = str(data.get("message_type", "MESSAGE"))
    return (
        f"<article class='message {escape(sender)}'><div class='message-head'>"
        f"{escape(sender)} → {escape(recipient)} · {escape(message_type)} · "
        f"evento {escape(str(event.get('event_id')))}</div>"
        f"{escape(str(data.get('text', '')))}</article>"
    )


def render_advisor_selection(event, events, index):
    data = event.get("data", {})
    selection = data.get("selection", {})
    context = data.get("policy_decision_context", {})
    decision_input = selection.get("decision_input", {})
    advisor_context = context.get(
        "advisor_context",
        decision_input.get("current_decision", {}).get("advisor_context", {}),
    )
    advisor_catalog = advisor_context.get("advisor_catalog", [])
    user_view = [
        {
            "book_id": book.get("book_id"),
            "title": book.get("title"),
            "author": book.get("author"),
            "presented_by_exposure": book.get("exposures", []),
            "incorporated_evidence": book.get(
                "user_incorporated_evidence", {}
            ),
            "advisor_reference_corrections": book.get(
                "advisor_reference_corrections", {}
            ),
            "feedback": book.get("user_feedback"),
        }
        for book in advisor_catalog
    ]
    completion = _decision_completion(events, index, data.get("action"))
    policy_fields = {
        "Ação selecionada": data.get("action"),
        "Parâmetro feature": data.get("feature_id", selection.get("feature_id")),
        "Ordem selecionada": data.get("guide_order", selection.get("guide_order")),
        "Features selecionadas no Guide": data.get(
            "guide_feature_ids", selection.get("guide_feature_ids")
        ),
        "Origem da seleção": data.get(
            "selection_origin",
            data.get("selector_selection_origin"),
        ),
        "Fonte dos parâmetros": data.get("parameter_source"),
        "Fonte da decisão executada": data.get("final_selection_source"),
        "Modelo": selection.get("model"),
        "Modo": data.get("selection_mode"),
        "Fallback por saída inválida": data.get("invalid_selection_fallback"),
        "Tipo de silêncio": data.get("silence_kind"),
        "Status de validação": data.get("selector_validation_status"),
        "Motivo de validação": data.get("selector_validation_reason"),
        "Tentativas do selector": data.get("selector_attempt_count"),
        "Chamadas lógicas totais": data.get("selector_logical_call_count"),
        "Trigger": data.get("trigger_type"),
        "Razão da solicitação": data.get("request_reason"),
        "Ações válidas": data.get("valid_actions"),
    }
    queue_fields = {
        "Fila anterior": data.get("queue_order_before"),
        "Fila nova": completion.get("queue_order_after"),
        "Próximo livro anterior": data.get("next_book_before"),
        "Próximo livro novo": completion.get("next_book_after"),
        "Identidade da ordem Guide": completion.get("guide_instance_id"),
    }
    outcome_fields = {
        "Produtiva": completion.get("productive"),
        "Redundante": completion.get("redundant"),
        "Produtividade por dimensão": completion.get("guide_productivity"),
        "Fatos novos": completion.get("revealed_book_facts"),
        "Preferência revelada": completion.get("revealed_preference"),
        "Mudanças de status": completion.get("book_status_changes"),
        "Resultado da query": completion.get("query_outcome"),
    }
    behavior_fields = {
        "Antes": data.get("user_behavior_before"),
        "Depois": completion.get("user_behavior_after"),
        "Custo de interação": completion.get("interaction_effort_units"),
    }
    cost_fields = {
        "Custo do selector": data.get("selector_decision_usage"),
        "Custo da execução da ação": completion.get("action_execution_usage"),
        "Custo total da decisão": completion.get("decision_usage"),
        "Chamadas lógicas totais": data.get("selector_logical_call_count"),
    }
    return (
        "<section class='decision'><h3>Decisão do Advisor · evento "
        + escape(str(event.get("event_id"))) + "</h3>"
        + heading("Policy decision", 4)
        + metadata_grid(policy_fields)
        + heading("Advisor knows", 4)
        + raw_details("Catálogo canônico", advisor_catalog, True)
        + raw_details("Action Cards", advisor_context.get("action_cards", []))
        + heading("User sees", 4)
        + raw_details("Evidência revelada e feedback", user_view, True)
        + raw_details("Estado observável da sessão", advisor_context.get("session", {}))
        + heading("Queue state", 4)
        + metadata_grid(queue_fields)
        + heading("User behavior", 4)
        + metadata_grid(behavior_fields)
        + heading("Decision outcome", 4)
        + metadata_grid(outcome_fields)
        + heading("Cost", 4)
        + metadata_grid(cost_fields)
        + "<p class='muted'>Estado privado do User não é renderizado.</p>"
        + "</section>"
    )


def _decision_completion(events, selected_index, action):
    for event in events[selected_index + 1:]:
        if event.get("type") == "ADVISOR_ACTION_SELECTED":
            break
        if (
            event.get("type") == "ADVISOR_ACTION_COMPLETED"
            and event.get("data", {}).get("action") == action
        ):
            return event.get("data", {})
    return {}


def render_nonvisible_event(event):
    event_type = event.get("type", "UNKNOWN")
    interesting = {
        "USER_ACTION_SELECTED", "USER_ACTION_COMPLETED", "PROCESS_DECIDED",
        "ITEM_DETAIL_DECIDED", "ITEM_DETAIL_RESPONSE_INTEGRATED",
        "ADVISOR_ACTION_COMPLETED", "GUIDED_REVIEW_ORDER_CREATED",
        "GUIDED_REVIEW_EMPTY", "GUIDED_REVIEW_ORDER_APPLIED",
        "INVALID_SELECTION",
        "CONSTRAINT_FILTER_APPLIED",
        "SESSION_ENDED",
    }
    if event_type not in interesting:
        return ""
    return (
        "<section class='card event'><strong>" + escape(event_type) + "</strong>"
        + " · evento " + escape(str(event.get("event_id")))
        + raw_details("Dados registrados", event.get("data", {})) + "</section>"
    )


def render_run(run, source_path):
    condition = run.get("condition", "UNKNOWN")
    terminal = run.get("terminal_status", "UNKNOWN")
    terminal_class = str(terminal).lower()
    header = (
        f"<h1>Conversa e decisões · {escape(str(run.get('episode_id', '')))}</h1>"
        "<p class='muted'>Relatório derivado exclusivamente do run serializado. "
        "Nenhuma explicação foi inferida pelo renderizador.</p>"
        "<div class='meta'><span class='badge'>Política: " + escape(str(condition))
        + "</span><span class='badge " + escape(terminal_class) + "'>Status: "
        + escape(str(terminal)) + "</span><span class='badge'>Fonte: "
        + escape(str(source_path)) + "</span></div>"
    )
    body = header + heading("Linha do tempo")
    events = run.get("events", [])
    for index, event in enumerate(events):
        if event.get("type") == "VISIBLE_MESSAGE":
            body += render_visible_message(event)
        elif event.get("type") == "ADVISOR_ACTION_SELECTED":
            body += render_advisor_selection(event, events, index)
        else:
            body += render_nonvisible_event(event)
    body += heading("Estado público e artefatos")
    body += raw_details("Estado final público", public_final_state(run.get("final_state", {})))
    body += raw_details("Uso e custos", run.get("usage", {}))
    return document(f"Trace {run.get('episode_id', '')}", body)


def output_name(path):
    digest = sha256(str(path).encode("utf-8")).hexdigest()[:10]
    slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", path.stem)
    return f"{slug}_{digest}.html"


def read_run(path):
    with path.open(encoding="utf-8") as handle:
        run = json.load(handle)
    if not isinstance(run, dict) or not isinstance(run.get("events"), list):
        raise ValueError(f"{path} is not a serialized run with events")
    return run


def render_index(entries, output_dir, summary_path=None):
    rows = []
    for path, run, report_name in entries:
        status = str(run.get("terminal_status", "UNKNOWN"))
        actions = sum(
            event.get("type") == "ADVISOR_ACTION_SELECTED"
            for event in run.get("events", [])
        )
        rows.append(
            "<tr class='run-row' data-search='" + escape(
                " ".join([str(run.get("episode_id", "")), str(run.get("condition", "")), status, path.name]).lower()
            ) + "'><td><a href='" + escape(report_name) + "'>"
            + escape(str(run.get("episode_id", ""))) + "</a></td><td>"
            + escape(str(run.get("condition", ""))) + "</td><td>"
            + escape(status) + "</td><td>" + str(actions) + "</td><td>"
            + escape(path.name) + "</td></tr>"
        )
    summary = ""
    if summary_path:
        summary = f"<p class='muted'>Summary informado: {escape(str(summary_path))}</p>"
    body = (
        "<h1>Índice de traces do Advisor</h1><p class='muted'>"
        "Abra uma execução para ver a conversa e o payload literal de cada decisão.</p>"
        + summary + "<input id='search' placeholder='Filtrar por episódio, política, status ou arquivo'>"
        + "<table><thead><tr><th>Episódio</th><th>Política</th><th>Status</th><th>Decisões</th><th>Arquivo</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table>"
        + "<script>document.querySelector('#search').addEventListener('input',e=>document.querySelectorAll('.run-row').forEach(r=>r.classList.toggle('hidden',!r.dataset.search.includes(e.target.value.toLowerCase()))));</script>"
    )
    (output_dir / "index.html").write_text(document("Índice de traces", body), encoding="utf-8")


def render_one(run_path, output_path):
    run_path = Path(run_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_run(read_run(run_path), run_path), encoding="utf-8")
    return output_path


def render_directory(runs_dir, output_dir, summary_path=None):
    runs_dir = Path(runs_dir)
    output_dir = Path(output_dir)
    candidates = sorted(runs_dir.rglob("*.json"))
    entries = []
    for path in candidates:
        try:
            run = read_run(path)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        report_name = output_name(path)
        (output_dir / report_name).parent.mkdir(parents=True, exist_ok=True)
        (output_dir / report_name).write_text(render_run(run, path), encoding="utf-8")
        entries.append((path, run, report_name))
    if not entries:
        raise ValueError(f"No serialized run JSON files found in {runs_dir}")
    render_index(entries, output_dir, summary_path)
    return output_dir / "index.html", len(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path, help="One serialized run JSON file")
    source.add_argument("--runs-dir", type=Path, help="Directory containing run JSON files")
    parser.add_argument("--output", type=Path, help="Output HTML for --run")
    parser.add_argument("--output-dir", type=Path, help="Output directory for --runs-dir")
    parser.add_argument("--summary", type=Path, help="Optional experiment summary, shown only as provenance")
    args = parser.parse_args()
    if args.run:
        if args.output_dir or not args.output:
            parser.error("--run requires --output and does not accept --output-dir")
        print(f"report: {render_one(args.run, args.output).resolve()}")
        return
    if args.output or not args.output_dir:
        parser.error("--runs-dir requires --output-dir and does not accept --output")
    index, count = render_directory(args.runs_dir, args.output_dir, args.summary)
    print(f"reports: {count}")
    print(f"index: {index.resolve()}")


if __name__ == "__main__":
    main()
