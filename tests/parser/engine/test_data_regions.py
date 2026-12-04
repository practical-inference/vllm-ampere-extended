# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Data-region tests: quoted delimiters inside declared spans stay inert.

Delimiters are imported from the modules under test, never spelled — the
session discipline: models die on the very patterns they try to write.
"""

from vllm.parser.engine.events import EventType
from vllm.parser.engine.parser_engine_config import (
    ParserEngineConfig,
    ParserState,
    Transition,
)
from vllm.parser.engine.streaming_parser_engine import StreamingParserEngine
from vllm.parser.glm47_moe import THINK_END, THINK_START

BACKTICK = chr(96)

_CHANNEL_TYPES = (
    EventType.REASONING_CHUNK,
    EventType.TEXT_CHUNK,
    EventType.REASONING_START,
    EventType.REASONING_END,
)


def _region_config() -> ParserEngineConfig:
    return ParserEngineConfig(
        name="data-region-test",
        terminals={"THINK_START": THINK_START, "THINK_END": THINK_END},
        transitions={
            (ParserState.REASONING, "THINK_END"): Transition(
                ParserState.CONTENT,
                (EventType.REASONING_END,),
            ),
            (ParserState.CONTENT, "THINK_START"): Transition(
                ParserState.REASONING,
                (EventType.REASONING_START,),
            ),
        },
        initial_state=ParserState.REASONING,
        data_regions={
            state: (BACKTICK, BACKTICK)
            for state in (ParserState.REASONING, ParserState.CONTENT)
        },
    )


def _feed_all(engine, text, size=3, finish=True):
    events = []
    for i in range(0, len(text), size):
        events.extend(engine.feed(text[i : i + size], []))
    if finish:
        events.extend(engine.finish())
    return events


def _channel_text(events, *types):
    return "".join(e.value for e in events if e.type in types)


def test_quoted_opener_in_reasoning_is_inert_text():
    engine = StreamingParserEngine(_region_config(), None)
    text = f"before {BACKTICK}{THINK_START}{BACKTICK} after"
    events = _feed_all(engine, text, finish=False)
    reasoning = _channel_text(events, EventType.REASONING_CHUNK)
    # No silent discard: every input character surfaces in the channel.
    assert reasoning == text
    assert engine.state is ParserState.REASONING
    assert not any(e.type == EventType.REASONING_END for e in events)


def test_quoted_closer_in_reasoning_does_not_end_reasoning():
    engine = StreamingParserEngine(_region_config(), None)
    text = f"plan {BACKTICK}{THINK_END}{BACKTICK} still thinking{THINK_END}answer"
    events = _feed_all(engine, text)
    reasoning = _channel_text(events, EventType.REASONING_CHUNK)
    content = _channel_text(events, EventType.TEXT_CHUNK)
    assert "still thinking" in reasoning
    assert "answer" in content
    # Exactly one reasoning end: the bare delimiter, not the quoted one.
    assert sum(e.type == EventType.REASONING_END for e in events) == 1


def test_bare_closer_still_ends_reasoning():
    engine = StreamingParserEngine(_region_config(), None)
    text = f"think{THINK_END}answer"
    events = _feed_all(engine, text)
    assert any(e.type == EventType.REASONING_END for e in events)
    assert engine.state is ParserState.CONTENT


def test_region_survives_single_char_chunks():
    engine = StreamingParserEngine(_region_config(), None)
    text = f"a {BACKTICK}{THINK_START}{BACKTICK} b"
    events = _feed_all(engine, text, size=1, finish=False)
    reasoning = _channel_text(events, EventType.REASONING_CHUNK)
    assert reasoning == text
    assert engine.state is ParserState.REASONING


def test_quoted_delimiter_inside_fence_in_content():
    engine = StreamingParserEngine(_region_config(), None)
    # Reach CONTENT via the bare closer, then quote the opener in a fence.
    text = f"think{THINK_END}see {BACKTICK * 3}{THINK_START}{BACKTICK * 3} done"
    events = _feed_all(engine, text)
    content = _channel_text(events, EventType.TEXT_CHUNK)
    assert THINK_START in content
    # A fence is three toggles: open, close, open — region ends open, so
    # the trailing prose is still content and the state never re-enters
    # reasoning.
    assert engine.state is ParserState.CONTENT
    assert not any(e.type == EventType.REASONING_START for e in events)


def test_default_config_unchanged_without_regions():
    cfg = _region_config()
    bare = ParserEngineConfig(
        name="no-regions",
        terminals=cfg.terminals,
        transitions=cfg.transitions,
        initial_state=cfg.initial_state,
    )
    engine = StreamingParserEngine(bare, None)
    text = f"plan {BACKTICK}{THINK_END}{BACKTICK} rest"
    events = _feed_all(engine, text)
    # Without regions the quoted closer flips state — the defect data
    # regions exist to fix. Pins the old behavior so the opt-in is
    # provably scoped.
    assert any(e.type == EventType.REASONING_END for e in events)
    assert engine.state is ParserState.CONTENT


def test_unclosed_span_keeps_reasoning_frozen():
    engine = StreamingParserEngine(_region_config(), None)
    # A span opened and never closed: the bare closer inside it is quoted,
    # so reasoning cannot end mid-span — the rest of the block stays in the
    # reasoning channel (degraded routing, never truncation).
    text = f"open {BACKTICK}never closed{THINK_END}answer {BACKTICK}{THINK_START}"
    events = _feed_all(engine, text, finish=False)
    assert not any(e.type == EventType.REASONING_END for e in events)
    reasoning = _channel_text(events, EventType.REASONING_CHUNK)
    assert "answer" in reasoning
    assert engine.state is ParserState.REASONING


def test_no_silent_discard_fuzz():
    import random

    rng = random.Random(1234)
    pieces = ["a", " ", BACKTICK, THINK_START, THINK_END, "b", BACKTICK * 3, "\n"]
    for trial in range(30):
        text = "".join(rng.choice(pieces) for _ in range(rng.randint(5, 40)))
        engine = StreamingParserEngine(_region_config(), None)
        events = _feed_all(engine, text, size=rng.randint(1, 7))
        emitted = _channel_text(events, *_CHANNEL_TYPES)
        assert emitted == text, f"trial {trial}: text discarded"


def test_config_rejects_multi_char_markers():
    try:
        ParserEngineConfig(
            name="bad",
            data_regions={ParserState.REASONING: (BACKTICK, BACKTICK * 2)},
        )
    except ValueError:
        pass
    else:
        raise AssertionError("multi-character marker accepted")


def test_config_rejects_state_without_content_events():
    try:
        ParserEngineConfig(
            name="bad",
            data_regions={ParserState.TOOL_PREAMBLE: (BACKTICK, BACKTICK)},
        )
    except ValueError:
        pass
    else:
        raise AssertionError("state without content_events accepted")


def test_glm47_config_declares_regions():
    from vllm.parser.glm47_moe import glm47_moe_config

    cfg = glm47_moe_config(thinking=True)
    assert cfg.data_regions is not None
    assert ParserState.REASONING in cfg.data_regions
    assert ParserState.CONTENT in cfg.data_regions
    assert cfg.data_regions[ParserState.REASONING] == (BACKTICK, BACKTICK)


def test_qwen3_config_declares_regions():
    from vllm.parser.qwen3 import (
        TOOL_CALL_END,
        TOOL_CALL_START,
        qwen3_config,
    )

    cfg = qwen3_config(
        thinking=True,
        name="qwen3-region-test",
        think_start=THINK_START,
        think_end=THINK_END,
        tool_start=TOOL_CALL_START,
        tool_end=TOOL_CALL_END,
    )
    assert cfg.data_regions is not None
    assert cfg.data_regions[ParserState.REASONING] == (BACKTICK, BACKTICK)
