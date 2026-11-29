import json

from songe.cli import main
from songe.log import Store
from songe.pi_history import scan
from songe.reading import store as reading
from songe.reading import timeline


def entry(key, parent, role, content, **fields):
    return {
        "type": "message",
        "id": key,
        "parentId": parent,
        "timestamp": "2025-10-20T12:00:00Z",
        "message": {"role": role, "content": content, **fields},
    }


def write_session(path, entries, session="session-one", version=3):
    path.parent.mkdir(exist_ok=True, parents=True)
    header = {"type": "session", "id": session, "version": version, "cwd": "/repo"}
    path.write_text(
        "\n".join(json.dumps(e) for e in [header, *entries]) + "\n", encoding="utf-8"
    )
    return path


def history():
    return [
        entry(
            "system",
            None,
            "system",
            "private system prompt",
            toolsAdded=[
                {
                    "name": "check",
                    "description": "Check the project",
                    "parameters": {"type": "object"},
                },
            ],
        ),
        entry("user", "system", "user", "Check the project"),
        entry("abandoned", "user", "assistant", "discarded branch"),
        entry(
            "action",
            "user",
            "assistant",
            [
                {"type": "thinking", "thinking": "private reasoning"},
                {"type": "toolCall", "id": "check-1", "name": "check", "arguments": {}},
            ],
            provider="another-provider",
            model="another-model",
        ),
        entry(
            "result",
            "action",
            "toolResult",
            "did not pass",
            toolCallId="check-1",
            isError=True,
        ),
        entry("reply", "result", "user", "Actually, always check the tests first"),
    ]


def test_preview_does_not_create_a_store_or_print_transcript(tmp_path, capsys):
    path = write_session(tmp_path / "machine" / "session.jsonl", history())
    root = tmp_path / "songe"
    assert main(["--data-dir", str(root), "import-pi", str(path.parent)]) == 0
    output = capsys.readouterr().out
    assert "2 eligible records" in output
    assert "1 terminal feedback" in output
    assert "always check" not in output
    assert not root.exists()


def test_recordings_reconstruct_into_one_readable_session_with_terminal_feedback(
    tmp_path,
):
    path = write_session(tmp_path / "s.jsonl", history())
    store = Store(tmp_path / "songe")
    assert scan([path], "desktop", store)["recordings"] == 2
    assert store.traffic_times() == []
    assert store.events() == []
    turn, feedback = store.exchanges()
    assert turn["request"]["pi_history"] == {
        "session": "session-one",
        "entry": "action",
        "source": "desktop",
        "provider": "another-provider",
        "model": "another-model",
    }
    assert turn["request"]["tools"][0]["function"]["name"] == "check"
    assert feedback["response"] == {}
    assert "private" not in str([turn, feedback])
    assert "discarded branch" not in str([turn, feedback])
    assert store.reconstruct() == (2, 2)
    assert store.scoreboard_from_steps() == []
    [(_, ids)] = reading.pending(store)
    assert ids == [turn["id"], feedback["id"]]
    with store.connect() as db:
        items = timeline.build(timeline.load(db, ids))
    assert [event["kind"] for event in items] == [
        "user",
        "action",
        "tool_result",
        "user",
    ]
    assert items[2]["step"] == 1 and items[2]["tool"] == "check"
    assert "Error: did not pass" == items[2]["content"]
    assert items[-1]["content"] == "Actually, always check the tests first"


def test_copies_and_shared_forks_are_idempotent_across_sources(tmp_path):
    original = write_session(tmp_path / "one" / "original.jsonl", history())
    fork = write_session(
        tmp_path / "two" / "fork.jsonl",
        history() + [entry("next", "reply", "assistant", "Understood")],
        session="fork-id",
    )
    store = Store(tmp_path / "songe")
    assert scan([original], "desktop", store)["recordings"] == 2
    counts = scan([fork], "laptop", store)
    assert (counts["recordings"], counts["duplicates"]) == (1, 1)
    counts = scan([original, fork], "copy", store)
    assert (counts["recordings"], counts["duplicates"]) == (0, 4)
    assert len(store.exchanges()) == 3
    store.forget()
    assert scan([original], "desktop", store)["recordings"] == 2


def test_identical_openings_from_independent_sessions_do_not_merge(tmp_path):
    one = write_session(tmp_path / "one.jsonl", history())
    another = [
        e
        | {
            "id": f"copy-{e['id']}",
            "parentId": f"copy-{e['parentId']}" if e["parentId"] else None,
        }
        for e in history()
    ]
    two = write_session(tmp_path / "two.jsonl", another, session="independent")
    store = Store(tmp_path / "songe")
    assert scan([one, two], "desktop", store)["recordings"] == 4
    assert store.reconstruct() == (4, 4)
    assert sorted(len(ids) for _, ids in reading.pending(store)) == [2, 2]


def test_final_branch_edits_are_applied_and_compaction_is_not_user_feedback(tmp_path):
    entries = history() + [
        {
            "type": "context_edit",
            "id": "drop",
            "parentId": "reply",
            "targetId": "result",
            "replacement": None,
        },
        {
            "type": "context_edit",
            "id": "replace",
            "parentId": "drop",
            "targetId": "reply",
            "replacement": "Please check tests",
        },
        {
            "type": "compaction",
            "id": "compact",
            "parentId": "replace",
            "summary": "not user feedback",
        },
        entry("last", "compact", "assistant", "I will check tests"),
    ]
    path = write_session(tmp_path / "s.jsonl", entries)
    store = Store(tmp_path / "songe")
    counts = scan([path], "desktop", store)
    assert (counts["edits"], counts["compactions"]) == (2, 1)
    recorded = str(store.exchanges())
    assert "did not pass" not in recorded
    assert "always check the tests" not in recorded
    assert "not user feedback" not in recorded
    assert "Please check tests" in recorded
    assert store.reconstruct() == (2, 2)
    assert len(reading.pending(store)) == 1


def test_long_import_checks_only_one_parent_prefix_per_turn(tmp_path, monkeypatch):
    from songe import steps

    entries = [entry("opening", None, "user", "Check the project")]
    for n in range(64):
        entries.append(entry(str(n), entries[-1]["id"], "assistant", f"Progress: {n}"))
    file = write_session(tmp_path / "long.jsonl", entries)
    store = Store(tmp_path / "songe")
    assert scan([file], "desktop", store)["recordings"] == 64
    checked = 0
    original = steps.prefix_keys

    def count(messages):
        nonlocal checked
        checked += 1
        return original(messages)

    monkeypatch.setattr(steps, "prefix_keys", count)
    assert store.reconstruct(batch=64) == (64, 64)
    assert checked <= 2 * len(entries)
    assert len(reading.pending(store)) == 1


def test_bad_files_do_not_block_legacy_text_sessions(tmp_path):
    (tmp_path / "broken.jsonl").write_text("[not json", encoding="utf-8")
    write_session(
        tmp_path / "old.jsonl",
        [
            {"type": "message", "message": {"role": "user", "content": "Hi"}},
            {"type": "message", "message": {"role": "assistant", "content": "Hello"}},
        ],
        version=1,
    )
    counts = scan([tmp_path], "archive")
    assert (counts["files"], counts["sessions"], counts["skipped"]) == (2, 1, 1)
    assert counts["turns"] == counts["without_tools"] == 1
