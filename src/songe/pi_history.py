"""Convert Pi's saved text history into Songe reading evidence, not live traffic."""

import json
import os
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from .steps import PI_OBSERVATION, digest

BINDING_PREFIX = "pi-history:"


class UnsupportedSession(ValueError):
    pass


def files_at(paths):
    paths = paths or [
        Path(os.environ.get("PI_CODING_AGENT_DIR", Path.home() / ".pi/agent"))
        / "sessions"
    ]
    seen = set()
    for path in paths:
        path = path.expanduser()
        if path.is_dir():
            files = sorted(path.rglob("*.jsonl"))
        elif path.is_file() and path.suffix == ".jsonl":
            files = [path]
        else:
            raise ValueError(f"Not a Pi JSONL file or directory: {path}")
        for file in files:
            resolved = file.resolve()
            if not file.is_symlink() and resolved not in seen:
                seen.add(resolved)
                yield file


def load(path):
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows or not isinstance(rows[0], dict) or rows[0].get("type") != "session":
        raise UnsupportedSession("not a Pi session")
    header, entries = rows[0], rows[1:]
    version = header.get("version", 1)
    if version not in (1, 2, 3) or not isinstance(header.get("id"), str):
        raise UnsupportedSession("unsupported Pi session header")
    if any(not isinstance(e, dict) for e in entries):
        raise UnsupportedSession("malformed Pi entry")
    if version == 1 or not entries:
        return header, entries
    by_id = {}
    for entry in entries:
        key = entry.get("id")
        if not isinstance(key, str) or key in by_id or "parentId" not in entry:
            raise UnsupportedSession("invalid Pi entry IDs")
        by_id[key] = entry
    # Pi resumes an on-disk session at its latest persisted entry. Do not
    # splice abandoned siblings into the history (or follow parentSession paths).
    branch, seen = [], set()
    key = entries[-1]["id"]
    while key is not None:
        if not isinstance(key, str) or key in seen or key not in by_id:
            raise UnsupportedSession("broken Pi branch")
        seen.add(key)
        entry = by_id[key]
        branch.append(entry)
        key = entry["parentId"]
    return header, branch[::-1]


def array(value):
    return value if isinstance(value, list) else []


def text(content):
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "\n".join(
        part["text"]
        for part in content
        if isinstance(part, dict)
        and part.get("type") == "text"
        and isinstance(part.get("text"), str)
    )


def tool_call(part):
    if not isinstance(part, dict) or part.get("type") != "toolCall":
        return None
    call, name, arguments = part.get("id"), part.get("name"), part.get("arguments")
    if (
        not isinstance(call, str)
        or not isinstance(name, str)
        or not isinstance(arguments, dict)
    ):
        return None
    return {
        "id": call,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments, sort_keys=True),
        },
    }


def timestamp(value):
    if not isinstance(value, str):
        return None
    try:
        date = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return date.timestamp() if date.tzinfo else None
    except (ValueError, OverflowError, OSError):
        return None


def replay(header, entries, source, counts):
    # Use the final branch's edits even for earlier evidence. Never resurrect
    # a message Pi removed from context, or substitute a compaction summary for
    # an actual user's words. This is an evidence transcript, not prompt replay.
    edits = {
        e["targetId"]: e.get("replacement")
        for e in entries
        if e.get("type") == "context_edit" and isinstance(e.get("targetId"), str)
    }
    counts["edits"] += len(edits)
    counts["compactions"] += sum(e.get("type") == "compaction" for e in entries)
    messages, tools, calls = [], {}, set()
    cwd = header.get("cwd")
    chain = ""
    last_action = None
    heard_user = False
    default_time = timestamp(header.get("timestamp")) or 0.0

    def record(entry, index, action=None, model=None):
        nonlocal chain
        entry_id = entry.get("id") or index
        stamp = entry.get("timestamp")
        metadata = {"source": source, "session": header["id"], "entry": entry_id}
        if model is not None:
            metadata.update(
                {
                    key: model[key]
                    for key in ("provider", "model")
                    if isinstance(model.get(key), str)
                }
            )
        declarations = [tools[name] for name in sorted(tools)]
        key = digest([chain, entry_id, stamp, action, declarations])
        # Branches copied to another machine or forked with new session IDs
        # still have the same authoring entries. Provenance is first-seen.
        if action is None:
            metadata["anchor"] = digest(messages[:last_action])
        return (
            PI_OBSERVATION if action is None else "/v1/chat/completions",
            {
                "model": "pi-history",
                "messages": list(messages),
                "tools": declarations,
                "pi_history": metadata,
            },
            {} if action is None else {"choices": [{"message": action}]},
            BINDING_PREFIX + key,
            timestamp(stamp) or default_time,
        )

    def append(message, entry, index):
        nonlocal chain
        messages.append(message)
        chain = digest(
            [chain, entry.get("id") or index, entry.get("timestamp"), message]
        )

    last_entry = None
    for index, entry in enumerate(entries):
        if entry.get("type") != "message":
            continue
        msg = entry.get("message")
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "system":
            for name in array(msg.get("toolsRemoved")):
                if isinstance(name, str):
                    tools.pop(name, None)
            for tool in array(msg.get("toolsAdded")):
                if (
                    isinstance(tool, dict)
                    and isinstance(tool.get("name"), str)
                    and isinstance(tool.get("parameters"), dict)
                ):
                    description = tool.get("description")
                    tools[tool["name"]] = {
                        "type": "function",
                        "function": {
                            "name": tool["name"],
                            "parameters": tool["parameters"],
                            "description": description
                            if isinstance(description, str)
                            else "",
                        },
                    }
            continue
        content = edits.get(entry.get("id"), msg.get("content"))
        body = text(content)
        if role == "user" and body.strip():
            if not heard_user:
                # Equal opening text is not evidence of the same Pi session.
                # Forks retain the original entry ID and timestamp.
                origin = digest(
                    [entry.get("id") or header["id"], entry.get("timestamp")]
                )
                messages.append(
                    {
                        "role": "system",
                        "content": f"Working directory: {cwd}"
                        if isinstance(cwd, str) and cwd
                        else "",
                        "pi_origin": origin,
                    }
                )
                chain = digest(messages)
            heard_user = True
            append({"role": "user", "content": body}, entry, index)
            last_entry = entry, index
        elif (
            role == "toolResult"
            and isinstance(msg.get("toolCallId"), str)
            and msg["toolCallId"] in calls
        ):
            if msg.get("isError"):
                body = f"Error: {body}"
            if body.strip() and content is not None:
                append(
                    {
                        "role": "tool",
                        "tool_call_id": msg["toolCallId"],
                        "content": body,
                    },
                    entry,
                    index,
                )
                last_entry = entry, index
        elif (
            role == "assistant"
            and heard_user
            and msg.get("stopReason") not in ("error", "aborted")
        ):
            tool_calls = (
                [call for part in content if (call := tool_call(part))]
                if isinstance(content, list)
                else []
            )
            if not body.strip() and not tool_calls:
                continue
            action = {"role": "assistant", "content": body or None}
            if tool_calls:
                action["tool_calls"] = tool_calls
            calls = {call["id"] for call in tool_calls}
            counts["turns"] += 1
            counts["without_tools"] += not tools
            yield record(entry, index, action, msg)
            append(action, entry, index)
            last_action = len(messages)
            last_entry = None
    if last_action is not None and last_entry is not None:
        counts["feedback"] += 1
        yield record(*last_entry)


def scan(paths, source, store=None, *, limit=None):
    """Preview counts only unless given a Store. Never contacts a model."""
    counts, seen = Counter(), set()
    started = time.time()
    for file in list(files_at(paths)):
        counts["files"] += 1
        try:
            header, entries = load(file)
        except (ValueError, OSError):
            counts["skipped"] += 1
            continue
        counts["sessions"] += 1
        for path, request, response, binding, created in replay(
            header, entries, source, counts
        ):
            if binding in seen:
                counts["duplicates"] += 1
                continue
            seen.add(binding)
            if store is not None:
                if (
                    store.record(
                        path,
                        request,
                        response,
                        binding=binding,
                        started=started,
                        historical_at=created,
                    )
                    is None
                ):
                    counts["duplicates"] += 1
                    continue
            counts["recordings"] += 1
        if limit is not None and counts["sessions"] >= limit:
            break
    return counts
