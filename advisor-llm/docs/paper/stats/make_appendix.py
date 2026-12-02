"""Appendix tables, generated from the recorded runs, episodes and analysis outputs (offline).

    uv run python docs/paper/stats/make_appendix.py

Writes docs/paper/sections/9-appendix-supplementary.tex. Requires sessions.csv and results_numbers.json.
"""

import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from clustered_tests import boot_ci, holm, perm_p
from community_decomposition import session_classes
from make_tables import interval, pvalue, signed

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCES = {"goodreads": "Goodreads", "librarything": "LibraryThing", "suggestmeabook": "r/suggestmeabook"}
ORDER = ("VERA", "Fixed", "Uniform", "Silent", "Heuristic")
ARMS = {"LLM_ADVISOR_POLICY": "VERA", "FIXED_PRIORITY_POLICY": "Fixed", "UNIFORM_ACTION_POLICY": "Uniform",
        "ALWAYS_SILENT": "Silent", "HEURISTIC_ACTION_POLICY": "Heuristic"}
EPISODE_CAMPAIGN = {"development": "results/development_one_shot_f6f15508b/{}", "test": "results/test_final/{}"}
ENVIRONMENT_RECORDS = {"development": ("results/development_one_shot_f6f15508b/{}",),
                       "test": ("results/test_final/{}", "results/test_frozen_q0/{}")}
RUN_CAMPAIGN = {("test", "goodreads"): "results/test_goodreads_d", ("test", "librarything"): "results/test_final/librarything",
                ("test", "suggestmeabook"): "results/test_final/suggestmeabook",
                ("development", "goodreads"): "results/development_goodreads_d",
                ("development", "librarything"): "results/development_librarything_d",
                ("development", "suggestmeabook"): "results/development_suggestmeabook_d"}
MODEL_NAMES = {"claude-sonnet-4.6-m2": "Claude Sonnet 4.6", "claude-opus-4.8-m2": "Claude Opus 4.8",
               "mistral-large-3-m2": "Mistral Large 3", "gpt-oss-120b-m2": "gpt-oss-120b",
               "anthropic/claude-sonnet-4.6": "Claude Sonnet 4.6", "google/gemini-3.8-flash": "Gemini 3.8 Flash",
               "openai/gpt-5.4": "GPT-5.4", "openai/gpt-5.4-mini": "GPT-5.4 mini", "openai/gpt-5.4-nano": "GPT-5.4 nano"}
PROVIDER_NAMES = {"openrouter": "OpenRouter", "litellm": "LiteLLM"}
ENVIRONMENT_TASKS = (("Request-derived public context", "query_context"), ("Book extraction", "book_extraction"),
                     ("Book identification", "book_knowledge"), ("Book profiling", "book_profile"),
                     ("Constraint assessment", "book_constraint_assessment"))
VERA_TASKS = (("VERA planner", "selector"), ("VERA evidence selector", "guide_specialist"))
ENDINGS = (("Robust correct choice", lambda r: r["status"] == "CHOSEN" and r["robust_correct"] == "1"),
           ("Forced choice", lambda r: r["status"] == "CHOSEN" and r["robust_correct"] == "0"
            and int(r["forced_selection_count"]) > 0),
           ("Robust but incorrect choice", lambda r: r["status"] == "CHOSEN" and r["robust_correct"] == "0"
            and int(r["forced_selection_count"]) == 0),
           ("Attention exhausted before a choice", lambda r: r["end_reason"] == "USER_ATTENTION_EXHAUSTED"),
           ("Browsing limit $B$", lambda r: r["end_reason"] == "USER_BROWSING_PATIENCE_EXHAUSTED"),
           ("Question limit $A$", lambda r: r["end_reason"] == "USER_QUESTION_FATIGUE"),
           ("Disengagement", lambda r: r["end_reason"] == "USER_DISENGAGED"),
           ("Non-intervention after a help request", lambda r: r["end_reason"] in (
               "ADVISOR_DECLINED_WHILE_USER_STUCK", "ADVISOR_DECLINED_AFTER_CHOICE_FAILED_NO_UNSEEN")),
           ("Horizon", lambda r: r["status"] == "HORIZON_END"))
VARIANTS = {"without PREFERENCE_ELICITATION": "Elicitation removed", "without GUIDED_REVIEW": "Guided review removed",
            "without ENDORSE_BOOK": "Endorsement removed", "only PREFERENCE_ELICITATION": "Elicitation only",
            "only GUIDED_REVIEW": "Guided review only", "only ENDORSE_BOOK": "Endorsement only"}
SETTINGS = (("3|3", "$A=3$"), ("4|3", "$A=4$"), ("5|3", "$A=5$"), ("6|3", "$A=6$, $B=3$ (base)"), ("8|3", "$A=8$"),
            ("None|3", "Unlimited questions"), ("6|2", "$B=2$"), ("6|4", "$B=4$"), ("6|5", "$B=5$"),
            ("6|None", "Unlimited browsing"))
# The six original Goodreads VERA runs that were re-executed are kept in results/test_goodreads_d_original_six.
# original_six.py substitutes them for their re-executions and gives the figures quoted in the exceptions paragraph.
EXCEPTIONS = (
    "\\paragraph{Exceptions in the test runs.} The Recommender gpt-oss-120b returned an empty visible answer to four "
    "test requests, three from LibraryThing and one from r/suggestmeabook. The environment recorded this Recommender as "
    "unavailable, and the episodes of these requests contain the candidates of the other two Recommenders. "
    "Appendix~\\ref{sec:reproducibility} describes the six Goodreads sessions of VERA that were re-executed after "
    "the evidence selector failed. In its original version, this component had to return the review order set by "
    "the match counts in addition to one fact per book, and each failed call made VERA fall back to "
    "non-intervention. The planner and all other components were identical across the test runs, and the LibraryThing "
    "and r/suggestmeabook test runs used the corrected evidence selector from the start. With the six original "
    "sessions, VERA reaches 37 robust correct choices on Goodreads instead of 39 (difference with Fixed $+9$, 95\\% \\ac{CI} "
    "$[-1, 19]$, $p=0.138$), and its pooled advantage over Fixed is 26 sessions (95\\% \\ac{CI} $[10, 42]$, Holm-adjusted "
    "$p=0.003$) instead of 28. All four pooled comparisons remain statistically significant after Holm adjustment.")


def table(label, caption, spec, header, rows, size="\\small"):
    return "\n".join(["\\begin{table}[ht]", f"  \\caption{{{caption}}}", f"  \\label{{{label}}}", f"  {size}",
                      f"  \\begin{{tabular}}{{{spec}}}", "    \\toprule", f"    {header} \\\\", "    \\midrule",
                      *[f"    {row} \\\\" if row != "\\midrule" else "    \\midrule" for row in rows],
                      "    \\bottomrule", "  \\end{tabular}", "\\end{table}", ""])


def feasibility(test):
    rows = []
    for advisor in ORDER:
        cells = []
        for key in (*SOURCES, None):
            feasible = [r for r in test if r["advisor"] == advisor and r["feasible"] == "1"
                        and (key is None or r["source"] == key)]
            cells.append(f"{100 * sum(int(r['robust_correct']) for r in feasible) / len(feasible):.0f}\\%")
        total = sum(int(r["correct_total"]) for r in test if r["advisor"] == advisor)
        rows.append(f"{advisor} & {' & '.join(cells)} & {total}")
    counts = [sum(r["feasible"] == "1" for r in test if r["advisor"] == "VERA" and (k is None or r["source"] == k))
              for k in (*SOURCES, None)]
    return table("tab:app-feasibility", "Secondary outcomes on the test split. The first four columns give the share "
                 f"of feasible sessions ({counts[0]} on Goodreads, {counts[1]} on LibraryThing, {counts[2]} on "
                 f"r/suggestmeabook, {counts[3]} in all) that ended with a robust correct choice. The last column "
                 "counts the sessions, out of 270, whose chosen books were all correct, forced choices included.",
                 "lccccc", "Strategy & Goodreads & LibraryThing & r/suggestmeabook & All & Correct total", rows)


def first_steps(test):
    rows = []
    for advisor in ORDER:
        cells = []
        for key in (*SOURCES, None):
            steps = [int(r["first_selection_step"]) for r in test if r["advisor"] == advisor
                     and r["robust_correct"] == "1" and (key is None or r["source"] == key)]
            cells.append(f"{statistics.median(steps):g} ({len(steps)})" if steps else "--- (0)")
        rows.append(f"{advisor} & {' & '.join(cells)}")
    return table("tab:app-steps", "Median Reader step of the first robust correct choice, among test sessions that "
                 "ended with one (number of such sessions in parentheses).",
                 "lcccc", "Strategy & Goodreads & LibraryThing & r/suggestmeabook & All", rows)


def process(numbers):
    labels = {"reader_steps": "Reader steps", "total_attention": "Attention spent",
              "intervention_attention": "Attention on interventions", "questions": "Questions answered",
              "books_read": "Books read"}
    rows = []
    for key, name in SOURCES.items():
        if rows:
            rows.append("\\midrule")
        for measure, label in labels.items():
            data = numbers["sources"][key]["process"][measure]
            rows.append(f"{name if measure == 'reader_steps' else ''} & {label} & {data['mean']['VERA']:.1f} & "
                        f"{data['mean']['Fixed']:.1f} & {signed(data['vera_minus_fixed'], 1)} "
                        f"{interval(*data['ci95'], 1)}")
    return table("tab:app-process", "Interaction and attention per session by community on the test split, averaged "
                 "over the replicas of each request and then over the 30 requests, with the paired difference "
                 "between VERA and Fixed and its 95\\% request-level bootstrap interval.",
                 "llccl", "Community & Measure & VERA & Fixed & VERA $-$ Fixed", rows)


def endings(test):
    for r in test:
        if sum(rule(r) for _, rule in ENDINGS) != 1:
            raise ValueError(f"ending categories do not partition the sessions: {r['source']} {r['request']}")
    rows = [f"{label} & " + " & ".join(str(sum(rule(r) for r in test if r["advisor"] == a)) for a in ORDER)
            for label, rule in ENDINGS]
    rows += ["\\midrule", "Total & " + " & ".join(str(sum(r["advisor"] == a for r in test)) for a in ORDER)]
    return table("tab:app-endings", "How the 270 test sessions of each strategy ended. Categories are mutually "
                 "exclusive; a forced choice after exhausted attention counts as a forced choice.",
                 "lccccc", "Ending & VERA & Fixed & Uniform & Silent & Heuristic", rows)


def ablation(numbers):
    rows = []
    for variant, label in VARIANTS.items():
        cells = [f"{signed(numbers['sources'][k]['ablation'][variant]['difference'])} "
                 f"{interval(*numbers['sources'][k]['ablation'][variant]['ci95'])}" for k in SOURCES]
        pooled = numbers["pooled"]["ablation"][variant]
        rows.append(f"{label} & {' & '.join(cells)} & {signed(pooled['difference'])} {interval(*pooled['ci95'])} "
                    f"& {pvalue(pooled['p_exploratory'])}")
    return table("tab:app-ablation", "Ablation: change in robust correct choices relative to the full VERA, with 95\\% "
                 "request-level bootstrap intervals, per community (90 sessions) and pooled over the three communities "
                 "(270 sessions). The last column gives the pooled exploratory, unadjusted p-values. "
                 "Figure~\\ref{fig:ablation} gives the number of VERA sessions that left the recording.",
                 "llllll", "Variant & Goodreads & LibraryThing & r/suggestmeabook & All & $p$", rows,
                 size="\\footnotesize")


def question_limit_endings():
    counts = Counter()
    for key in SOURCES:
        data = json.loads((ROOT / "results/offline_replay" / f"{key}_test_sensitivity.json").read_text(encoding="utf-8"))
        for job in data["results"]:
            if job["end"] == "USER_QUESTION_FATIGUE":
                counts[(job["label"], ARMS[job["arm"]])] += 1
    return counts


def sensitivity(numbers):
    limit = question_limit_endings()
    rows = []
    for setting_key, label in SETTINGS:
        cells = [f"{numbers['sources'][k]['sensitivity'][setting_key]['robust']['VERA']}/"
                 f"{numbers['sources'][k]['sensitivity'][setting_key]['robust']['Fixed']}" for k in SOURCES]
        pooled = numbers["pooled"]["sensitivity"][setting_key]
        off = sum(numbers["sources"][k]["sensitivity"][setting_key]["off_recording"] for k in SOURCES)
        rows.append(f"{label} & {' & '.join(cells)} & {signed(pooled['difference'])} {interval(*pooled['ci95'])} & "
                    f"{pvalue(pooled['p_exploratory'])} & {off} & "
                    f"{limit[(setting_key, 'VERA')]}/{limit[(setting_key, 'Fixed')]}")
        if setting_key == "None|3":
            rows.append("\\midrule")
    return table("tab:app-sensitivity", "Sensitivity to the question limit $A$ (with $B=3$) and the browsing limit $B$ "
                 "(with $A=6$). The community columns give the robust correct choices of VERA/Fixed. The column All "
                 "gives the pooled difference with its 95\\% request-level bootstrap interval, and $p$ its exploratory, "
                 "unadjusted p-value. Off is the number of VERA sessions, out of 270, that left the recording; QL gives "
                 "the VERA/Fixed sessions that ended at the question limit.",
                 "lccclccc", "Setting & Goodreads & LibraryThing & r/suggestmeabook & All: VERA $-$ Fixed & $p$ & "
                 "Off & QL", rows, size="\\footnotesize")


GROUP_LABELS = {"with history": "History-informed", "without history": "Request-only"}


def decomposition(test):
    robust = {(r["source"], r["request"], r["seed"], r["advisor"]): int(r["robust_correct"]) for r in test}
    classes = session_classes()
    rows = []
    for dimension, groups in (("history", ("with history", "without history")),
                              ("first candidate", ("first correct", "correct later", "infeasible"))):
        if rows:
            rows.append("\\midrule")
        for group in groups:
            cells = []
            for key in SOURCES:
                members = [k for k, v in classes.items() if k[0] == key and v[dimension] == group]
                if not members:
                    cells.append("---")
                    continue
                vera = sum(robust[(*k, "VERA")] for k in members)
                fixed = sum(robust[(*k, "Fixed")] for k in members)
                cells.append(f"{len(members)}: {vera}/{fixed} ({signed(vera - fixed)})")
            rows.append(f"{GROUP_LABELS.get(group, group.capitalize())} & {' & '.join(cells)}")
    return table("tab:app-decomposition", "Exploratory decomposition of test sessions by the availability of a reading "
                 "history and by the first active book of the initial queue (correct, a later book correct, or every "
                 "book incorrect). Cells give the number of sessions, the robust correct choices of VERA/Fixed and "
                 "their difference.",
                 "llll", "Sessions & Goodreads & LibraryThing & r/suggestmeabook", rows)


def agreement(test):
    keep = set()
    for key in SOURCES:
        summary = json.loads((ROOT / EPISODE_CAMPAIGN["test"].format(key) / "summary.json").read_text(encoding="utf-8"))
        keep |= {(key, r) for r in summary["reporting_panels"]["human_agreement"]["record_ids"]}
    panel = [r for r in test if (r["source"], r["request"]) in keep]
    counts = []
    for key, name in SOURCES.items():
        rows = [r for r in panel if r["source"] == key]
        counts.append(f"{name} ({len(rows) // 15}) & " + " & ".join(
            str(sum(int(r["robust_correct"]) for r in rows if r["advisor"] == a)) for a in ORDER))
    diffs = {}
    for other in ORDER[1:]:
        per_request = defaultdict(int)
        for r in panel:
            if r["advisor"] in ("VERA", other):
                per_request[(r["source"], r["request"])] += int(r["robust_correct"]) * (1 if r["advisor"] == "VERA" else -1)
        diffs[other] = list(per_request.values())
    adjusted = holm({o: perm_p(d) for o, d in diffs.items()})
    contrasts = [f"VERA $-$ {o} & {signed(sum(d))} & {interval(*boot_ci(d))} & {pvalue(adjusted[o])}"
                 for o, d in diffs.items()]
    return (table("tab:app-agreement", "Agreement panel on the test split: requests whose request-derived public "
                  f"context was valid and approved by the reviewer. The panel has {len(keep)} requests (number per "
                  "community in parentheses) and is analyzed unweighted. The four pooled contrasts form a "
                  "separate Holm family.",
                  "lccccc", "Community & VERA & Fixed & Uniform & Silent & Heuristic", counts)
            .replace("\\end{tabular}\n\\end{table}", "\\end{tabular}\n\n  \\medskip\n  \\begin{tabular}{lccc}\n"
                     "    \\toprule\n    Comparison & Difference & 95\\% interval & Holm $p$ \\\\\n    \\midrule\n"
                     + "".join(f"    {c} \\\\\n" for c in contrasts) + "    \\bottomrule\n  \\end{tabular}\n"
                     "\\end{table}"))


def development(dev):
    rows = []
    for key, name in [*SOURCES.items(), (None, "All")]:
        subset = [r for r in dev if key is None or r["source"] == key]
        counts = [sum(int(r["robust_correct"]) for r in subset if r["advisor"] == a) for a in ORDER]
        if key is None:
            rows.append("\\midrule")
        rows.append(f"{name} & " + " & ".join(f"\\textbf{{{c}}}" if c == max(counts) else str(c) for c in counts)
                    + f" & {signed(counts[0] - counts[1])}")
    return table("tab:app-development", "Robust correct choices on the development split (30 sessions per strategy and "
                 "community; 90 in total). The highest count of each row is in bold. Development results are "
                 "descriptive.",
                 "lcccccc", "Community & VERA & Fixed & Uniform & Silent & Heuristic & VERA $-$ Fixed", rows)


def effort(parameters, provider):
    return ((parameters.get("provider_extra_body") or {}).get(provider) or {}).get("reasoning", {}).get("effort")


def setting(model, tokens, reasoning):
    return f"{model}, {tokens:,}" + (f", {reasoning} reasoning" if reasoning else "")


def recorded_calls(split):
    """Settings sent with every stored environment call of a split: {(task, model): {(provider, tokens, effort)}}."""
    calls = defaultdict(set)
    for pattern in ENVIRONMENT_RECORDS[split]:
        for key in SOURCES:
            for path in (ROOT / pattern.format(key)).rglob("*.jsonl"):
                for line in path.read_text(encoding="utf-8").splitlines():
                    record = json.loads(line) if line.strip() else None
                    request = record.get("request") if isinstance(record, dict) else None
                    if isinstance(request, dict) and "task" in request:
                        kwargs = request["kwargs"]
                        calls[(request["task"], kwargs["model"])].add(
                            (request["provider"], kwargs.get("max_tokens"),
                             ((kwargs.get("extra_body") or {}).get("reasoning") or {}).get("effort")))
    return calls


def environment_configuration(split):
    """Provider and per-task settings of a split's environment; fails unless every episode and call agree."""
    assignments = set()
    q0_options = set()
    for key in SOURCES:
        for path in (ROOT / EPISODE_CAMPAIGN[split].format(key) / "episodes").glob("*.json"):
            config = json.loads(path.read_text(encoding="utf-8"))["configuration"]
            provider = config["parameters"]["llm_provider"]["name"]
            assignments.add((provider, tuple(config["models"]["ADVISOR_TASK_MODELS"][task] for _, task in ENVIRONMENT_TASKS),
                             tuple(r["models"][provider] for r in config["parameters"]["recommenders"])))
            q0 = config["environment_version"]["components"]["query_context"]
            options = q0["task_options"]
            q0_options.add((options["model"], q0["provider"]["name"], options.get("max_tokens"),
                            ((options.get("extra_body") or {}).get("reasoning") or {}).get("effort")))
    if len(assignments) != 1:
        raise ValueError(f"{split}: the environment models differ across episodes")
    provider, task_models, recommender_models = assignments.pop()
    calls = recorded_calls(split)
    # The frozen request contexts were extracted before the episodes were built. Their settings are recorded in
    # each episode's environment version; stored extraction calls, where present, must agree with them.
    for model, q0_provider, tokens, reasoning in q0_options:
        calls[("query_context", model)].add((q0_provider, tokens, reasoning))

    def recorded(task, model):
        found = calls[(task, model)]
        if len(found) != 1 or next(iter(found))[0] != provider:
            raise ValueError(f"{split}: {task} with {model} was not called with a single setting through {provider}")
        _, tokens, reasoning = next(iter(found))
        return setting(MODEL_NAMES[model], tokens, reasoning)

    return (provider, tuple(recorded(task, model) for (_, task), model in zip(ENVIRONMENT_TASKS, task_models)),
            tuple(recorded("initial_recommendation", model) for model in recommender_models))


def vera_configuration(split):
    """Per VERA task: run counts by (model, tokens, reasoning, source); fails unless every call went through OpenRouter."""
    settings = defaultdict(Counter)
    for (run_split, key), campaign in RUN_CAMPAIGN.items():
        if run_split != split:
            continue
        for path in (ROOT / campaign / "runs" / "LLM_ADVISOR_POLICY").glob("*.json"):
            config = json.loads(path.read_text(encoding="utf-8"))["configuration"]
            parameters = config["parameters"]["advisor"]["task_parameters"]
            for _, task in VERA_TASKS:
                settings[task][(MODEL_NAMES[config["models"]["ADVISOR_TASK_MODELS"][task]],
                                parameters[task]["max_tokens"], effort(parameters[task], "openrouter"), key)] += 1
        providers = {json.loads(line)["request"]["provider"]
                     for response in (ROOT / campaign / "llm_responses").glob("run_*/*.jsonl")
                     for line in response.read_text(encoding="utf-8").splitlines() if line.strip()}
        if providers != {"openrouter"}:
            raise ValueError(f"{campaign}: VERA calls did not all go through OpenRouter")
    return settings


def vera_cell(counts):
    """The setting of most runs, then any other token limit with the runs and source that used it."""
    totals = Counter()
    for (model, tokens, reasoning, _), n in counts.items():
        totals[(model, tokens, reasoning)] += n
    main = totals.most_common(1)[0][0]
    text = setting(*main)
    for (model, tokens, reasoning, key), n in counts.items():
        if (model, tokens, reasoning) == main:
            continue
        if (model, reasoning) != (main[0], main[2]):
            raise ValueError("VERA runs differ in more than the token limit")
        text += f"; {tokens:,} in {n} {SOURCES[key]} sessions"
    return text


def configuration():
    environment = {split: environment_configuration(split) for split in ("development", "test")}
    vera = {split: vera_configuration(split) for split in ("development", "test")}
    rows = [f"{label} & {environment['development'][1][i]} & {environment['test'][1][i]}"
            for i, (label, _) in enumerate(ENVIRONMENT_TASKS)]
    rows += [f"Recommender R{i + 1} & {environment['development'][2][i]} & {environment['test'][2][i]}"
             for i in range(3)]
    rows += [f"{label} & {vera_cell(vera['development'][task])} & {vera_cell(vera['test'][task])}"
             for label, task in VERA_TASKS]
    access = [PROVIDER_NAMES[environment[s][0]] if environment[s][0] == "openrouter"
              else f"environment through {PROVIDER_NAMES[environment[s][0]]}; VERA through OpenRouter"
              for s in ("development", "test")]
    rows.append(f"Access & {access[0]} & {access[1]}")
    return table("tab:app-config", "Model, maximum output tokens and reasoning effort of each recorded \\ac{LLM} task used "
                 "to construct episodes or run VERA, as sent with the stored calls and recorded in the runs. Tasks "
                 "listed with a model and token limit only use the provider's default reasoning effort.",
                 ">{\\raggedright\\arraybackslash}p{0.25\\linewidth} >{\\raggedright\\arraybackslash}p{0.32\\linewidth} "
                 ">{\\raggedright\\arraybackslash}p{0.32\\linewidth}", "Task & Development & Test", rows,
                 size="\\footnotesize")


def resources():
    rows = []
    for split in ("development", "test"):
        for key, name in SOURCES.items():
            prep = json.loads((ROOT / EPISODE_CAMPAIGN[split].format(key) / "summary.json").read_text(encoding="utf-8"))
            run = json.loads((ROOT / RUN_CAMPAIGN[(split, key)] / "summary.json").read_text(encoding="utf-8"))
            usage = prep["preparation_usage"]
            vera = run["cost_accounting"]["marginal_policy_execution"]["LLM_ADVISOR_POLICY"]["llm_by_task"]
            cells = [f"{usage['llm_total_cost_usd']:.2f} & {usage['llm_total_tokens'] / 1e6:.2f}"]
            cells += [f"{vera[task]['total_cost_usd']:.2f} & {vera[task]['total_tokens'] / 1e6:.2f}"
                      for _, task in VERA_TASKS]
            rows.append(f"{split.capitalize() if key == 'goodreads' else ''} & {name} & {' & '.join(cells)}")
        if split == "development":
            rows.append("\\midrule")
    header = ("& & \\multicolumn{2}{c}{Environment} & \\multicolumn{2}{c}{VERA planner} & "
              "\\multicolumn{2}{c}{VERA evidence selector} \\\\ \\cmidrule(lr){3-4} \\cmidrule(lr){5-6} "
              "\\cmidrule(lr){7-8}\n    Split & Community & Cost & Tokens & Cost & Tokens & Cost & Tokens")
    return table("tab:app-resources", "\\ac{LLM} cost (US\\$) and tokens (millions) of environment construction, which all "
                 "strategies share, and of VERA's two \\ac{LLM} components. VERA is the only strategy that calls an \\ac{LLM}.",
                 "llcccccc", header, rows, size="\\footnotesize")


def main():
    sessions = list(csv.DictReader((HERE / "sessions.csv").open(encoding="utf-8")))
    test = [r for r in sessions if r["split"] == "test"]
    dev = [r for r in sessions if r["split"] == "development"]
    numbers = json.loads((HERE / "results_numbers.json").read_text(encoding="utf-8"))
    body = [
        "\\appendix",
        "\\section{Supplementary Results}",
        "\\label{app:results}",
        "",
        "The tables below complete Section~\\ref{sec:results}. All refer to the test split unless stated otherwise.",
        "",
        feasibility(test), first_steps(test), process(numbers), endings(test), ablation(numbers),
        sensitivity(numbers), decomposition(test), agreement(test), development(dev),
        "\\clearpage",
        "\\section{Configuration, Costs and Run Exceptions}",
        "\\label{app:config}",
        "",
        "Table~\\ref{tab:app-config} lists the recorded \\ac{LLM} tasks used to construct episodes or run VERA, and "
        "Table~\\ref{tab:app-resources} the cost of each source and split. The data collection, the identifiers of the "
        "selected requests, the manifests, the code revisions and the commands that reproduce every analysis are "
        "documented in the repository of this article (Appendix~\\ref{sec:reproducibility}).",
        "",
        EXCEPTIONS,
        "",
        configuration(), resources(),
        "",
    ]
    (HERE.parent / "sections" / "9-appendix-supplementary.tex").write_text("\n".join(body), encoding="utf-8")
    print("written docs/paper/sections/9-appendix-supplementary.tex")


if __name__ == "__main__":
    main()
