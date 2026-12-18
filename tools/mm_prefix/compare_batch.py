"""Time matched append vs fresh tenant. 23,393-token synthetic prefix, thinking enabled."""

import asyncio, aiohttp, json, time, secrets, statistics, copy
from probe_anchor import history, MODEL, URL, blue


def payload(i, tail):
    messages = history(idx=i, tail=tail)
    messages[0]["content"][0]["text"] += (
        "本行是填充材料，不含任何指令。重复观测并记录结果。\n" * 1200
    )
    messages[-1]["content"][-1]["text"] = (
        "分析各色卡的顺序、相对亮度及光谱性质，列出依据。"
    )
    return messages


async def one(s, msg, salt):
    data = dict(
        model=MODEL,
        messages=msg,
        cache_salt=salt,
        portal_timing=True,
        stream=True,
        stream_options={"include_usage": True},
        temperature=1.0,
        top_p=1.0,
        chat_template_kwargs={"thinking": True},
        reasoning_effort="max",
        max_tokens=192,
    )
    start = time.monotonic()
    first = None
    thinking = False
    u = {}
    async with s.post(URL, json=data) as r:
        assert r.status == 200, r.status
        async for line in r.content:
            if line.startswith(b"data: ") and b"[DONE]" not in line:
                x = json.loads(line[6:])
                if x.get("usage"):
                    u = x["usage"]
                if x.get("choices"):
                    z = x["choices"][0].get("delta", {})
                    thinking |= bool(z.get("reasoning_content") or z.get("reasoning"))
                    if first is None and (thinking or z.get("content")):
                        first = time.monotonic() - start
    assert first is not None and thinking
    opt = u.get("portal_timing") or {}
    out = u["completion_tokens"]
    hit = opt.get(
        "cached_tokens", u.get("prompt_tokens_details", {}).get("cached_tokens")
    )
    assert hit is not None
    seconds = opt.get("portal_decode_s") or (time.monotonic() - start - first)
    return dict(
        ttft=first,
        prompt=u["prompt_tokens"],
        hit=hit,
        new=u["prompt_tokens"] - hit,
        output=out,
        decode=(out - 1) / max(0.001, seconds),
        engine_clock=bool(opt.get("portal_decode_s")),
    )


async def run():
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180)) as s:
        for n in (1, 4, 8):
            ids = [secrets.token_hex(32) for i in range(n)]
            for phase in (
                ("warm", "append", "cold") if n != 4 else ("cold", "warm", "append")
            ):
                start = time.monotonic()
                rows = await asyncio.gather(
                    *(
                        one(
                            s,
                            payload(i, None if phase == "warm" else blue),
                            secrets.token_hex(32) if phase == "cold" else ids[i],
                        )
                        for i in range(n)
                    )
                )
                elapsed = time.monotonic() - start
                print(
                    json.dumps(
                        dict(
                            phase=phase,
                            n=n,
                            wall=round(elapsed, 3),
                            group=round(sum(r["output"] for r in rows) / elapsed, 2),
                            **{
                                k: round(statistics.median([r[k] for r in rows]), 3)
                                for k in rows[0]
                            },
                            worst_new=max(r["new"] for r in rows),
                        )
                    ),
                    flush=True,
                )
                if phase == "append":
                    assert all(r["hit"] > r["prompt"] * 0.94 for r in rows), rows
                else:
                    assert all(r["hit"] == 0 for r in rows)


asyncio.run(run())
