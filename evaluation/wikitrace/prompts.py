"""
WikiTrace's compiler prompts, insight inlining and memory blocks, adapted to answering questions about a book with the
`search` tool. Ported from github.com/yukyeongleee/wikitrace at dc06570f2fc69e20d36fede62128a806e35edfcd (Apache-2.0);
see NOTICE.md.

All templates are plain `str.format` templates, so literal JSON braces are doubled. Inserted values are never parsed
again, so they may hold braces.
"""
import json

from search_agent import SEARCH_TASK_TEMPLATE

TASK_KIND = "answering questions about a book by searching it"

OUTPUT_HEADING = """## Output Format
Your output must strictly follow the JSON format shown below. English only."""

INSIGHT_FORMAT = """Each candidate insight is a dict following the format shown below.

{{
    "title": <the insight in a few words>,
    "guideline": <what to do in one or two sentences>,
    "applicability": <when this applies, and when it does not>
}}"""

SUCCESS_SYSTEM = """You are an expert in {task_kind}. You will be given a task, the corresponding
trajectory with observations that represents **how an agent successfully
accomplished the task**, and the prompt the agent ran under.

Write every field of your output in English only.

<solver_prompt>
{solver_prompt}
</solver_prompt>

## Guidelines
You need to extract and summarize useful insights in the format of candidate
insights based on the agent's successful trajectory, together with the key
decisions the insights rest on.
The goal of candidate insights is to be helpful and generalizable for future
similar tasks.

## Important notes
  - You must first think why the trajectory is successful, and then summarize
    the insights.
  - A key decision is a choice that was necessary for success. Its support is
    the observation that shows the decision was necessary. Not every action
    was a decision.
  - You can extract *at most 3* candidate insights from the trajectory.
  - You must not repeat similar or overlapping insights.
  - Prefer concrete, actionable procedures over abstract principles.
    Name the kinds of objects, the items, apps or APIs a procedure uses. Do not
    copy character names, passage numbers or values that hold only in this one episode.

""" + OUTPUT_HEADING + """

{{
    "title": <title of the case>,
    "description": <one sentence summary describing the case>,
    "key_decisions": [<key decisions made by the agent>],
    "candidate_insights": [<candidate insights>]
}}

Each key decision is a dict following the format shown below.

{{
    "decision": <what the agent chose to do, at which step>,
    "support": <what happened next in the trajectory that shows this choice was necessary for success>
}}

""" + INSIGHT_FORMAT

FAILURE_SYSTEM = """You are an expert in {task_kind}. You will be given a task, the corresponding
trajectory with observations that represents **how an agent attempted the task
but failed**, and the prompt the agent ran under.

Write every field of your output in English only.

<solver_prompt>
{solver_prompt}
</solver_prompt>

## Guidelines
You need to extract and summarize useful insights in the format of candidate
insights based on the agent's failed trajectory, together with the decisions
that caused the failure.
The goal of candidate insights is to be helpful and generalizable for future
similar tasks.

## Important notes
  - The answer was scored wrong. The outcome does not say what the right
    answer is or whether the passage that holds it was found.
  - The outcome block says how the episode ended. An ending by the harness is
    not a decision the agent made.
  - You must first reflect and think why the trajectory failed, and then
    summarize what lessons you have learned or strategies to prevent the
    failure in the future.
  - A failure cause is a decision the agent made, or did not make. Its support
    is the observation that shows the decision went wrong.
  - You can extract *at most 3* candidate insights from the trajectory.
  - You must not repeat similar or overlapping insights.
  - Prefer concrete, actionable recovery procedures over abstract principles.
    Name the kinds of objects, the items, apps or APIs a procedure uses. Do not
    copy character names, passage numbers or values that hold only in this one episode.

""" + OUTPUT_HEADING + """

{{
    "title": <title of the case>,
    "description": <one sentence summary describing the case>,
    "failure_causes": [<decisions that caused the failure>],
    "candidate_insights": [<candidate insights>]
}}

Each failure cause is a dict following the format shown below.

{{
    "decision": <what the agent chose to do, or not to do, at which step>,
    "support": <what happened next in the trajectory that shows this choice caused the failure>
}}

""" + INSIGHT_FORMAT

USER = """<task>
{task_metadata}
</task>

<trajectory>
{trajectory}
</trajectory>

<execution_outcome>
{execution_outcome}
</execution_outcome>
{closing}
"""
SUCCESS_CLOSING = "Compile this successful trajectory."
FAILURE_CLOSING = "Compile this failed trajectory."

# The pointer to the insights, which the whole fold shares: the insights are inlined below it, and the runs most similar
# to the test come separately, in the task message.
MEMORY_BLOCK = """You also have insights from past train runs, inlined below.
They are not the answer to this task. The task message lists the past train runs most
similar to this task and the insights drawn from each.

{insights}"""

# A first draft, not used yet: replaces the pointer once the model may read the corpus with `read`.
DESCEND_BLOCK = """You also have insights from past train runs, inlined below, and a wiki that holds the runs they
came from. You read it with the `read` tool and a path relative to the wiki's root. The
insights are not the answer to this task. The task message lists the past runs most similar
to this task.

{insights}

The wiki has three layers.
- raw/step-NNNN/ is one past run as it happened.
    metadata.md   its question and outcome
    trace.jsonl   one JSON line per message, numbered from 0
- compilation/step-NNNN.md is a model's account of that run. The model saw only whether
  the run succeeded or failed. For a failed run it had to guess which turn caused the
  failure, and that guess is often wrong.
- The insights above were drawn from the compilations. One from a failed run inherits
  that guess.
Only the raw turns are certain. Each layer has an _index.md, for example insight/_index.md.

Reading the wiki does not use up your searches. Go down to an insight's source run and
compilation when it tells you what to do but not exactly how, when it came from a failed
run, or when two insights disagree. Check this before your first search for the insights
you will rely on, and again whenever a search fails to find what you need. Look for the
one fact that settles it, such as which words the passage that answered used, in the run.
If the same observation comes back twice in a row, read only the turns where a past run
passed that point. Find runs through an insight's source run or the layers' indexes. For
example, read compilation/step-0003.md, then raw/step-0003/trace.jsonl.

Memory rules
- Never replay a past run. It started from a different state than this task, even when
  its task reads the same, and steps that worked there fail here.
- Take from a run only a fact you can check against this task, such as which words the
  passage that answered used. Name what differs before you use it.
- From a failed run, take only the action to avoid, never the plan."""


def outcome_word(outcome: bool) -> str:
    return "success" if outcome else "failure"


def render_trajectory(trace: list[dict]) -> str:
    """The turns of a trace after the system message, each headed by its number in `trace.jsonl`."""
    parts = []
    for turn, message in enumerate(trace):
        role = message["role"]
        if role == "system":
            continue
        if role == "assistant" and message.get("tool_calls"):
            body = "\n".join(_call_line(call) for call in message["tool_calls"])
            heading = "assistant"
        elif role == "assistant":
            heading, body = "assistant, final answer", message["content"]
        elif role == "tool":
            heading, body = "search result", message["content"]
        else:
            heading, body = role, message["content"]
        parts.append(f"[turn {turn}] {heading}\n{body}")
    return "\n\n".join(parts)


def _call_line(call: dict) -> str:
    function = call["function"]
    try:
        query = json.loads(function["arguments"])["query"]
    except (ValueError, KeyError, TypeError):
        return f"{function['name']}({function['arguments']})"
    return f"{function['name']}({json.dumps(query, ensure_ascii=False)})"


def compiler_messages(step, trace: list[dict]) -> tuple[str, str]:
    """The system and user messages that ask the compiler for the insights of one run. It sees the question, the raw
    trace and whether the answer was right, and nothing else."""
    system = SUCCESS_SYSTEM if step.outcome else FAILURE_SYSTEM
    system = system.format(task_kind=TASK_KIND, solver_prompt=SEARCH_TASK_TEMPLATE)
    user = USER.format(
        task_metadata=f"question: {step.question}",
        trajectory=render_trajectory(trace),
        execution_outcome="The answer was correct." if step.outcome else "The answer was wrong.",
        closing=SUCCESS_CLOSING if step.outcome else FAILURE_CLOSING,
    )
    return system, user


def render_inject(insights) -> str:
    """Every insight inlined with its source run, in a fixed order so the text is the same for every prompt of a fold."""
    ordered = sorted(insights, key=lambda i: (i.source_step, i.insight_id))
    return "\n\n".join(
        "\n".join([f'<insight id="{i.insight_id}">', f"- **Title:** {i.title}", f"- **Insight:** {i.guideline.strip()}",
                   f"- **Applicability:** {i.applicability.strip()}", f"- **Source:** {i.source_step} ({i.outcome})",
                   "</insight>"])
        for i in ordered)


def memory_block(insights) -> str:
    """The solver's memory text for a fold: nothing in it belongs to one test, so it can be a cached prefix."""
    return MEMORY_BLOCK.format(insights=render_inject(insights))


def render_recommendation(steps: list[str], insights, episodes: dict) -> str:
    """The task message's block: the recommended past runs, each with the insights drawn from it."""
    parts = ["The past train runs most similar to this task, with the insights drawn from each. The\n"
             "insights themselves are at the start of this message."]
    for step in steps:
        episode = episodes[step]
        lines = [f"### {step} ({outcome_word(episode.outcome)})", f"Task: {episode.question}", "Insights from this run"]
        lines += [f"- {i.insight_id}: {i.title}" for i in insights if i.source_step == step]
        parts.append("\n".join(lines))
    return "<similar_past_runs>\n" + "\n\n".join(parts) + "\n</similar_past_runs>"
