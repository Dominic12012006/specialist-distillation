from a1.language_core import build_blocklist, filter_conversation, sample_subset


def conv(user="Rewrite this sentence in a friendlier tone: the meeting is cancelled.", assistant="Sorry, the meeting has been cancelled!"):
    return [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]


def test_accepts_and_truncates_to_first_exchange():
    messages = conv() + [{"role": "user", "content": "more"}, {"role": "assistant", "content": "ok"}]
    record, reason = filter_conversation(messages)
    assert reason == "accepted" and len(record["messages"]) == 2


def test_rejections_are_explicit():
    assert filter_conversation([{"role": "assistant", "content": "x"}])[1] == "bad_role_structure"
    assert filter_conversation(conv(user=" "))[1] == "empty_content"
    assert filter_conversation(conv(assistant="x" * 5000))[1] == "too_long"
    assert filter_conversation(conv(user="你好世界" * 20))[1] == "non_english_heuristic"
    assert filter_conversation(conv(assistant="<tool_call> {}"))[1] == "protocol_token_collision"
    assert filter_conversation(conv(user="FINAL ANSWER: 4"))[1] == "protocol_token_collision"


def test_decontamination_and_dedup():
    blocklist = build_blocklist(["write a 300 word essay on the history of the roman empire without commas please"])
    contaminated = conv(user="Please: write a 300 word essay on the history of the roman empire without commas please!")
    assert filter_conversation(contaminated, blocklist)[1] == "decontamination_overlap"
    seen = set()
    assert filter_conversation(conv(), seen_prompts=seen)[1] == "accepted"
    assert filter_conversation(conv(), seen_prompts=seen)[1] == "duplicate_prompt"


def test_sample_subset_counts_every_reason():
    rows = [{"messages": conv()}, {"messages": [{"role": "user", "content": "x"}]}, {"messages": conv(user="Another prompt here")}]
    accepted, counts = sample_subset(rows, 5, seen_prompts=set())
    assert len(accepted) == 2 and counts["bad_role_structure"] == 1
