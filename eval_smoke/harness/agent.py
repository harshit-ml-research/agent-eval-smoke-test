import json
import time
from typing import Any, Callable

from eval_smoke.models.backend import ModelBackend

from .tools import TOOLS, execute


def run_agent(
    backend: ModelBackend,
    model: str,
    prompt: str,
    system_prompt: str,
    allow_tools: bool,
    max_turns: int = 5,
    timeout: float = 120,
    max_tokens: int = 256,
    tools: list[dict[str, Any]] | None = None,
    execute_tool: Callable[[str, str], dict[str, Any]] | None = None,
    finalize_on_last_turn: bool = False,
    validate_answer: Callable[[str], Any] | None = None,
    research_controller: bool = False,
) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]
    trajectory: list[dict[str, Any]] = []
    started = time.monotonic()
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    error = None
    status = "max_turns"
    answer = ""
    available_tools = TOOLS if tools is None else tools
    tool_executor = execute if execute_tool is None else execute_tool
    signatures: set[str] = set()
    finalizing = False
    final_attempts = 0
    for turn in range(max_turns):
        finalizing = finalizing or (finalize_on_last_turn and turn >= max_turns - (2 if research_controller else 1))
        final_turn = finalizing
        if final_turn:
            final_attempts += 1
        if final_turn:
            messages.append({"role": "user", "content": "Tool budget is exhausted. Return the required compact JSON diagnosis now using observed evidence. State uncertainty when needed."})
        remaining = timeout - (time.monotonic() - started)
        if remaining <= 0:
            status = "timeout"
            break
        request = {
            "messages": json.loads(json.dumps(messages)),
            "tools": available_tools if allow_tools and not final_turn else [],
            "temperature": 0,
            "max_tokens": max_tokens,
            "model": model,
            "timeout": remaining,
        }
        try:
            result = backend.generate(**request)
        except Exception as exc:
            status = "model_error"
            error = f"{type(exc).__name__}: {exc}"
            trajectory.append({"turn": turn + 1, "request": request, "error": error})
            break
        message = result.message
        trajectory.append({
            "turn": turn + 1,
            "request": request,
            "response": result.raw_response,
            "message": message,
            "latency_seconds": result.latency_seconds,
            "usage": result.usage,
            "observations": [],
        })
        for key in totals:
            totals[key] += result.usage.get(key, 0) or 0
        messages.append(message)
        failure = None
        if result.raw_response.get("finish_reason") == "length":
            failure = ("truncated_output", "Generation reached the output token limit")
        elif result.raw_response.get("parser_error"):
            failure = ("malformed_output", result.raw_response["parser_error"])
        if failure:
            status, error = failure
            trajectory[-1]["controller_events"] = [{"kind": "generation_failure", "status": status, "error": error}]
            if research_controller and turn + 1 < max_turns and final_attempts < 2:
                # Keep the exact failed response in the trace, not in native history.
                messages.pop()
                messages.append({"role": "user", "content": "Previous response failed: " + error + ". Return only the required JSON diagnosis using already observed evidence. Do not call tools or emit thinking tags."})
                finalizing = True
                continue
            break
        calls = message.get("tool_calls") or []
        if calls:
            if not allow_tools or final_turn:
                status = "unexpected_tool_call"
                error = "Investigation tool calls are forbidden during finalization"
                trajectory[-1]["controller_events"] = [{"kind": "blocked_final_call", "calls": calls}]
                if research_controller and final_turn and turn + 1 < max_turns and final_attempts < 2:
                    for call in calls:
                        messages.append({"role": "tool", "tool_call_id": call.get("id", "missing"),
                                         "content": json.dumps({"ok": False, "error": error})})
                    messages.append({"role": "user", "content": error + ". Return only the required JSON diagnosis now."})
                    continue
                break
            for call in calls:
                function = call.get("function") or {}
                arguments = function.get("arguments", "")
                try:
                    normalized = json.loads(arguments) if isinstance(arguments, str) else arguments
                except (ValueError, TypeError):
                    normalized = arguments
                signature = json.dumps([function.get("name", ""), normalized], sort_keys=True)
                if research_controller and signature in signatures:
                    observation = {"ok": False, "error": "Repeated unchanged call rejected. Change the query or diagnose from observed evidence."}
                    trajectory[-1].setdefault("controller_events", []).append({"kind": "blocked_repeat", "signature": signature, "call": call})
                    messages.append({"role": "tool", "tool_call_id": call.get("id", "missing"), "content": json.dumps(observation)})
                    continue
                signatures.add(signature)
                observation = tool_executor(function.get("name", ""), arguments)
                trajectory[-1]["observations"].append({"call": call, "result": observation})
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.get("id", "missing"),
                    "content": json.dumps({key: value for key, value in observation.items()
                                           if key != "raw_result"}),
                })
            continue
        answer = message.get("content") or ""
        status = "completed" if answer.strip() else "malformed_output"
        if status == "completed" and validate_answer is not None:
            try:
                validate_answer(answer)
            except ValueError as exc:
                status = "invalid_answer"
                error = f"{type(exc).__name__}: {exc}"
        if research_controller and status != "completed" and turn + 1 < max_turns and final_attempts < 2:
            messages.append({"role": "user", "content": "Diagnosis rejected: " + (error or "Empty final answer") + ". Correct only the required JSON structure using observed evidence. Do not call tools."})
            trajectory[-1].setdefault("controller_events", []).append({"kind": "diagnosis_repair", "error": error})
            finalizing = True
            continue
        if status == "completed":
            error = None
        break
    return {
        "status": status,
        "answer": answer,
        "messages": messages,
        "trajectory": trajectory,
        "latency_seconds": time.monotonic() - started,
        "usage": totals,
        "error": error,
        "tool_calls": sum(len(item.get("observations", [])) for item in trajectory),
    }
