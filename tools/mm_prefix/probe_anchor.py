"""Local synthetic vision traffic only. Store counts and final-answer pass flags."""

import asyncio, aiohttp, base64, io, secrets, time, sys, os, json, statistics, math, hashlib
from PIL import Image
from pathlib import Path

MODEL = "deepseek-v4.1-flash-1214"
URL = "http://127.0.0.1:%d/v1/chat/completions" % int(os.getenv("PORT", "30000"))


def image(color):
    buf = io.BytesIO()
    with Image.new("RGB", (512, 512), color) as im:
        im.save(buf, format="PNG")
    return dict(
        type="image_url",
        image_url={
            "url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        },
    )


red, green, blue = map(image, ("#ff0000", "#00ff00", "#0000ff"))


def history(first=red, second=green, tail=blue, idx=0):
    text = f"样本编号 {idx}。以下记录为纯文本填充，请忽略内容。\n" + (
        "覆盖测试：天文监测站进行了观测，曝光时间 12 秒。\n" * 190
    )
    msg = [
        dict(
            role="user",
            content=[
                dict(type="text", text=text),
                first,
                dict(type="text", text="记录第一张色卡。"),
            ],
        ),
        dict(role="assistant", content="已记录。"),
    ]
    if second:
        msg += [
            dict(
                role="user",
                content=[
                    dict(type="text", text="记录第二张色卡。" + "观测。" * 256),
                    second,
                ],
            ),
            dict(role="assistant", content="已记录。"),
        ]
    msg += [
        dict(
            role="user",
            content=([tail] if tail else [])
            + [
                dict(
                    type="text",
                    text="从第一轮开始，逐张查看对话中的色卡，颜色可能重复。严格按出现顺序输出每一张的中文单字颜色，不能省略重复色，只输出汉字。",
                )
            ],
        )
    ]
    return msg


async def ask(s, msg, salt, expect, perf=False):
    body = dict(
        model=MODEL,
        messages=msg,
        cache_salt=salt,
        portal_timing=True,
        stream=True,
        stream_options={"include_usage": True},
        temperature=1.0 if perf else 0.0,
        top_p=1.0,
        chat_template_kwargs={"thinking": True},
        reasoning_effort=0.75,
        max_tokens=2048,
    )
    t = time.monotonic()
    answer = ""
    seen = False
    first = None
    finish = None
    u = {}
    async with s.post(URL, json=body) as r:
        if r.status != 200:
            raise ValueError((r.status, (await r.text())[:195]))
        async for line in r.content:
            if not line.startswith(b"data: ") or b"[DONE]" in line:
                continue
            x = json.loads(line[6:])
            if x.get("error"):
                raise ValueError(x["error"].get("code"))
            if x.get("usage"):
                u = x["usage"]
            if not x.get("choices"):
                continue
            c = x["choices"][0]
            delta = c["delta"]
            seen |= bool(delta.get("reasoning_content") or delta.get("reasoning"))
            answer += delta.get("content") or ""
            if first is None and (seen or answer):
                first = time.monotonic() - t
            finish = c.get("finish_reason") or finish
    elapsed = time.monotonic() - t
    got = "".join(
        x
        for x in answer.translate(str.maketrans("红绿蓝", "RGB")).upper()
        if x in "RGB"
    )
    hit = u.get("portal_timing", {}).get(
        "cached_tokens", u.get("prompt_tokens_details", {}).get("cached_tokens")
    )
    assert hit is not None, (list(u), u.get("portal_timing"))
    return dict(
        ok=seen and finish == "stop" and got == expect,
        answer=got[:10],
        expected=expect,
        prompt=u["prompt_tokens"],
        hit=hit,
        new=u["prompt_tokens"] - hit,
        first=round(first or 0, 4),
        wall=round(elapsed, 4),
        out=u["completion_tokens"],
        rate=round(
            (u["completion_tokens"] - 1)
            / max(
                0.001,
                u.get("portal_timing", {}).get("portal_decode_s")
                or elapsed - (first or 0),
            ),
            2,
        ),
    )


async def main():
    mode = sys.argv[1]
    strict = mode != "before"
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180)) as s:
        if mode != "bench":
            a, b = secrets.token_hex(32), secrets.token_hex(32)
            for label, tenant, msg, expected in [
                ("first", a, history(second=None, tail=None), "R"),
                ("append2", a, history(tail=None), "RG"),
                ("append3", a, history(), "RGB"),
                ("same", a, history(), "RGB"),
                ("replace_last", a, history(tail=red), "RGR"),
                ("replace_first", a, history(first=blue), "BGB"),
                ("reorder", a, history(first=green, second=red), "GRB"),
                ("isolate", b, history(), "RGB"),
                ("return", a, history(), "RGB"),
            ]:
                v = await ask(s, msg, tenant, expected)
                print(label, json.dumps(v), flush=True)
                if strict:
                    assert v["ok"], label
                if label in ("first", "isolate", "reorder", "replace_first"):
                    assert v["hit"] == 0
                if strict and label.startswith("append"):
                    assert v["hit"] >= 3072, label
                if strict and label in ("same", "return"):
                    assert v["new"] <= 512
                if strict and label == "replace_last":
                    assert 3072 <= v["hit"] <= v["prompt"] - 180
        else:
            for n in (1, 4, 8):
                salts = [secrets.token_hex(32) for i in range(n)]
                for label, tail, ans in [
                    ("warm", None, "RG"),
                    ("append", blue, "RGB"),
                    ("change", red, "RGR"),
                    ("repeat", blue, "RGB"),
                ]:
                    t = time.monotonic()
                    rows = await asyncio.gather(
                        *(
                            ask(s, history(tail=tail, idx=i), salt, ans, True)
                            for i, salt in enumerate(salts)
                        )
                    )
                    wall = time.monotonic() - t
                    print(
                        json.dumps(
                            dict(
                                n=n,
                                stage=label,
                                wall=round(wall, 3),
                                ok=sum(x["ok"] for x in rows),
                                **{
                                    k: statistics.median(x[k] for x in rows)
                                    for k in (
                                        "hit",
                                        "prompt",
                                        "new",
                                        "first",
                                        "rate",
                                        "out",
                                    )
                                },
                                aggregate=round(sum(x["out"] for x in rows) / wall, 2),
                            )
                        ),
                        flush=True,
                    )
                    assert all(x["ok"] for x in rows)
                    if label != "warm":
                        assert min(x["hit"] for x in rows) >= 3072


if __name__ == "__main__":
    asyncio.run(main())
