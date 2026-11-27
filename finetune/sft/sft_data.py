"""把一条 chat 样本（messages + tools）变成 input_ids / labels，只对 assistant 轮算 loss。

不依赖 TRL，也不依赖聊天模板里有没有 {% generation %} 标记，做法与模板无关：
  对每条 assistant 消息 i：
    prefix = render(messages[:i], add_generation_prompt=True)   # 到"该 assistant 开口"为止
    full   = render(messages[:i+1])                              # 包含这条 assistant 消息
    full 比 prefix 多出来的 token 就是这条 assistant 的内容（含 thinking 和 tool call）→ 计入 loss
  最终序列 = render(全部 messages)，其余位置 label = -100。
要求：模板对前缀是"稳定"的（render(messages[:k]) 是 render(messages) 的前缀）。不稳定时会报错并跳过该样本，
而不是悄悄训练错的标签。
"""
from __future__ import annotations

from typing import Any

IGNORE = -100


# Gemma 4 模板参数：推理时开着 thinking（enable_thinking 会在 system 开头加思考标记）；
# preserve_thinking 让带 tool call 的历史轮次保留思考，否则只渲染最后一条 user 之后的思考 → 前缀不稳定 / 丢思考
TEMPLATE_KWARGS = {"enable_thinking": True, "preserve_thinking": True}


def _ids(tok, messages, tools, add_generation_prompt=False) -> list[int]:
    out = tok.apply_chat_template(messages, tools=tools, tokenize=True,
                                  add_generation_prompt=add_generation_prompt, **TEMPLATE_KWARGS)
    if isinstance(out, dict) or hasattr(out, "keys"):  # BatchEncoding（transformers 5 可能返回）
        out = out["input_ids"]
    if out and isinstance(out[0], list):
        out = out[0]
    return list(out)


TAIL_SLACK = 24  # 允许的尾部差异（token；字符级测试时约等于一个特殊标记串的长度）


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
    """第 i 条 assistant 消息里，工具参数 keys 的"值"在 cur（= render(messages[:i+1])）中的 token 区间。

    做法与模板无关：把该参数的值换成空串再渲染一次 → 和 cur 的公共前缀 = 值的起点、公共后缀 = 值之后的部分。
    区间再往后多包 close_tokens 个 token（Gemma 4 的收尾引号 <|"|>），让模型学会"抄到哪里停"。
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
        if m.get("no_loss"):  # r4：无思考就调用工具的步只作上下文、不计 loss（r3 学到"文本后无思考连发调用"→ 死循环）
            continue
        pre = _ids(tok, messages[:i], tools, add_generation_prompt=True)
        cur = _ids(tok, messages[: i + 1], tools)
        # 终点 = cur 与 full 的最长公共前缀。通常 cur 就是 full 的前缀；但连续两条 assistant（先正文、再工具调用）
        # 会被模板并进同一个 model 轮，cur 末尾的 "<turn|>\n" 在 full 里不存在 → 允许尾部差几个 token
        end = _lcp(cur, full)
        if end < len(cur) - TAIL_SLACK:
            raise ValueError(f"chat template is not prefix-stable at message {i} ({end}/{len(cur)})")
        # 起点 = pre 与 cur 的最长公共前缀。通常 pre 就是 cur 的前缀；但 Gemma 4 开 thinking 时，
        # 工具返回后的生成提示以 "<|channel>thought\n" 结尾，而没有思考的 assistant 消息不会渲染它
        start = _lcp(pre, cur)
        if start < len(pre) - TAIL_SLACK:  # 差得太多说明不是"生成提示尾巴"的问题，而是模板改写了历史
            raise ValueError(f"generation prompt diverges early at message {i} ({start}/{len(pre)})")
        if m.get("loss_span"):   # A12：只在工具参数的值上算 loss（不碰"选哪个工具"的 token）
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
    if len(full) > max_len:  # 保留开头（system + issue）和结尾：截掉中间不行，直接截尾并保证仍有 assistant token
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


# ---------------- 本地自测（不需要真实 tokenizer） ----------------
class _FakeTok:
    """极简"模板"：每条消息渲染成 <role> + 内容字符 + </role>，token = 字符码。"""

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

    # loss_span：只学参数值（+ 一个收尾字符），不学工具名 / 其他参数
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
