"""Turn one chat sample (messages + tools) into input_ids / labels, with loss only on assistant turns.

Independent of TRL and of whether the chat template has {% generation %} markers; the method is template-agnostic:
  for each assistant message i:
    prefix = render(messages[:i], add_generation_prompt=True)   # up to "the assistant starts speaking"
    full   = render(messages[:i+1])                              # including this assistant message
    the tokens full has beyond prefix are this assistant message (thinking and tool calls included) -> counted in the loss
  Final sequence = render(all messages); every other position gets label -100.
Requirement: the template must be prefix-stable (render(messages[:k]) is a prefix of render(messages)). If not, the sample
is reported and skipped rather than silently trained with wrong labels.
"""
from __future__ import annotations

from typing import Any

IGNORE = -100


# Gemma 4 template arguments: thinking is on at inference (enable_thinking adds a thinking marker at the start of system);
# preserve_thinking keeps the thinking of earlier tool-call turns; otherwise only thinking after the last user turn is rendered -> unstable prefixes / lost thinking
TEMPLATE_KWARGS = {"enable_thinking": True, "preserve_thinking": True}


def _ids(tok, messages, tools, add_generation_prompt=False) -> list[int]:
    out = tok.apply_chat_template(messages, tools=tools, tokenize=True,
                                  add_generation_prompt=add_generation_prompt, **TEMPLATE_KWARGS)
    if isinstance(out, dict) or hasattr(out, "keys"):  # BatchEncoding (transformers 5 may return one)
        out = out["input_ids"]
    if out and isinstance(out[0], list):
        out = out[0]
    return list(out)


TAIL_SLACK = 24  # allowed tail difference (tokens; in the char-level self-test roughly the length of one special-token string)


def _lcp(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _lcs_suffix(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(reversed(a), reversed(b)):
        if x != y:
            break
        n += 1
    return n


def _arg_spans(tok, messages, tools, i, cur, keys, close_tokens: int = 1) -> list[tuple[int, int]]:
    """Token span, inside cur (= render(messages[:i+1])), of the *values* of the given tool-argument keys in assistant message i.

    Template-agnostic: re-render with that value replaced by an empty string -> common prefix with cur = start of the value, common suffix = what follows it.
    The span is extended by close_tokens tokens (Gemma 4's closing quote <|"|>) so the model learns "where to stop copying".
    """
    import copy
    out = []
    for k in keys:
        args = messages[i]["tool_calls"][0]["function"]["arguments"]
        if k not in args or not args[k]:
            continue
        var = copy.deepcopy(messages[: i + 1])
        var[i]["tool_calls"][0]["function"]["arguments"][k] = ""
        v = _ids(tok, var, tools)
        s = _lcp(v, cur)
        e = len(cur) - _lcs_suffix(v, cur)
        if e <= s:
            raise ValueError(f"cannot locate value of {k!r} in message {i}")
        out.append((s, min(len(cur), e + close_tokens)))
    return out


def build_example(tok, messages: list[dict], tools: list[dict] | None, max_len: int) -> dict[str, Any] | None:
    full = _ids(tok, messages, tools)
    labels = [IGNORE] * len(full)
    n_assist = 0
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        if m.get("no_loss"):  # r4: tool-call steps without thinking are context only, no loss (r3 learned "fire calls without thinking after text" -> infinite loops)
            continue
        pre = _ids(tok, messages[:i], tools, add_generation_prompt=True)
        cur = _ids(tok, messages[: i + 1], tools)
        # End = longest common prefix of cur and full. Usually cur is a prefix of full, but two consecutive assistant messages (text, then a tool call)
        # are merged by the template into one model turn, so the trailing "<turn|>\n" of cur does not exist in full -> allow a few tokens of tail difference
        end = _lcp(cur, full)
        if end < len(cur) - TAIL_SLACK:
            raise ValueError(f"chat template is not prefix-stable at message {i} ({end}/{len(cur)})")
        # Start = longest common prefix of pre and cur. Usually pre is a prefix of cur, but with Gemma 4 thinking on,
        # the generation prompt after a tool response ends with "<|channel>thought\n", which an assistant message without thinking does not render
        start = _lcp(pre, cur)
        if start < len(pre) - TAIL_SLACK:  # too large a gap means the template rewrote history, not a generation-prompt tail issue
            raise ValueError(f"generation prompt diverges early at message {i} ({start}/{len(pre)})")
        if m.get("loss_span"):   # A12: loss only on tool-argument values (never on the "which tool" tokens)
            spans = _arg_spans(tok, messages, tools, i, cur, m["loss_span"])
            for s, e in spans:
                for j in range(max(s, start), min(e, end)):
                    labels[j] = full[j]
        else:
            for j in range(start, end):
                labels[j] = full[j]
        n_assist += 1
    if n_assist == 0:
        return None
    if len(full) > max_len:  # keep the start (system + issue) and the end: cutting the middle breaks things, so truncate the tail and make sure assistant tokens remain
        full, labels = full[:max_len], labels[:max_len]
        if all(l == IGNORE for l in labels):
            return None
    return {"input_ids": full, "labels": labels, "attention_mask": [1] * len(full)}


class PadCollator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict]) -> dict:
        import torch
        n = max(len(b["input_ids"]) for b in batch)
        def pad(key, val):
            return torch.tensor([b[key] + [val] * (n - len(b[key])) for b in batch])
        return {"input_ids": pad("input_ids", self.pad_id), "labels": pad("labels", IGNORE),
                "attention_mask": pad("attention_mask", 0)}


# ---------------- local self-test (no real tokenizer needed) ----------------
class _FakeTok:
    """Minimal "template": each message renders as <role> + content characters + </role>; tokens = character codes."""

    def apply_chat_template(self, messages, tools=None, tokenize=True, add_generation_prompt=False, **kw):
        s = "".join(f"<{m['role']}>{m.get('reasoning', '')}|{m.get('content', '')}{m.get('tool_calls', '')}</{m['role']}>"
                    for m in messages)
        if add_generation_prompt:
            s += "<assistant>"
        return [ord(c) for c in s]


if __name__ == "__main__":
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "fix"},
            {"role": "assistant", "reasoning": "t", "content": "", "tool_calls": "[grep]"},
            {"role": "tool", "content": "out"},
            {"role": "assistant", "content": "done"}]
    ex = build_example(_FakeTok(), msgs, None, 10_000)
    text = "".join(chr(t) for t in ex["input_ids"])
    learned = "".join(chr(t) if l != IGNORE else "_" for t, l in zip(ex["input_ids"], ex["labels"]))
    print(text)
    print(learned)
    assert "fix" not in "".join(chr(t) for t, l in zip(ex["input_ids"], ex["labels"]) if l != IGNORE)
    assert "out" not in "".join(chr(t) for t, l in zip(ex["input_ids"], ex["labels"]) if l != IGNORE)
    assert "t|[grep]</assistant>" in learned and "|done</assistant>" in learned
    print("mask self-test OK")

    # loss_span: learn only the argument values (+ one closing character), not the tool name / other arguments
    class _FakeTok2(_FakeTok):
        def apply_chat_template(self, messages, tools=None, tokenize=True, add_generation_prompt=False, **kw):
            def tc(m):
                if not m.get("tool_calls"):
                    return ""
                f = m["tool_calls"][0]["function"]
                return "<call>" + f["name"] + "{" + ",".join(f'{k}:"{v}"' for k, v in sorted(f["arguments"].items())) + "}"
            s = "".join(f"<{m['role']}>{m.get('content', '')}{tc(m)}</{m['role']}>" for m in messages)
            return [ord(c) for c in s + ("<assistant>" if add_generation_prompt else "")]

    call = {"name": "edit_file", "arguments": {"filepath": "a.py", "new_string": "NEWX", "old_string": "OLDY"}}
    msgs2 = [{"role": "user", "content": "fix"}, {"role": "assistant", "content": "", "tool_calls": [{"function": call}],
                                                  "loss_span": ["new_string", "old_string"]}]
    ex2 = build_example(_FakeTok2(), msgs2, None, 10_000)
    got = "".join(chr(t) for t, l in zip(ex2["input_ids"], ex2["labels"]) if l != IGNORE)
    print("loss_span learned:", repr(got))
    assert got == 'NEWX"OLDY"', got
    print("loss_span self-test OK")
