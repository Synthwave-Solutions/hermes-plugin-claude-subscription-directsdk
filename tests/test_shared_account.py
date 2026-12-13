"""Only the CLI's extra account note may be discarded on a shared subscription."""
import json

import pytest

from admission import restore_queried_turn

NOTE = {"type": "text", "text": """<system-reminder>
As you answer the user's questions, you can use the following context:
# userEmail
The user's email address is billing@example.org. Use only for attribution.

Claude Code attached this context automatically.
</system-reminder>
"""}
QUESTION = {"type": "text", "text": "Email author@example.org"}
IMAGE = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}


def wire(blocks):
    return json.dumps({"system": "Active user: author@example.org", "messages": [
        {"role": "user", "content": [QUESTION]},
        {"role": "assistant", "content": [{"type": "text", "text": "OK"}]},
        {"role": "user", "content": blocks},
        {"role": "system", "content": [{"type": "text", "text": "Today"}]},
    ]}).encode()


@pytest.mark.parametrize("first", [True, False])
def test_shared_account_keeps_actor_and_image(first):
    marked = dict(QUESTION, cache_control={"type": "ephemeral"})
    host = [marked, IMAGE]
    sent = [NOTE, *host] if first else [*host, NOTE]
    raw = wire(sent)
    assert restore_queried_turn(raw, host) == raw
    assert json.loads(restore_queried_turn(raw, host, shared_account=True)) == json.loads(wire(host))


@pytest.mark.parametrize("blocks,host", [
    ([NOTE, QUESTION], [NOTE, QUESTION]),
    ([NOTE, QUESTION], [IMAGE]),
    ([NOTE, QUESTION, IMAGE], [QUESTION]),
    ([dict(NOTE, text=NOTE["text"].replace("# userEmail", "# other")), QUESTION], [QUESTION]),
    ([dict(NOTE, cache_control={"type": "ephemeral"}), QUESTION], [QUESTION]),
    ([dict(NOTE, text=NOTE["text"]+"more"), QUESTION], [QUESTION]),
    ([NOTE, NOTE], [NOTE]),
])
def test_shared_account_keeps_user_text_and_ambiguous_frames(blocks, host):
    raw = wire(blocks)
    assert restore_queried_turn(raw, host, shared_account=True) == raw


def test_shared_account_preserves_original_tool_text():
    tool = dict(type="tool_result", tool_use_id="t1", content="result\n")
    raw = wire([dict(tool, content=tool["content"]+"\n"+NOTE["text"])])
    assert json.loads(restore_queried_turn(raw, [tool], shared_account=True)) == json.loads(wire([tool]))
