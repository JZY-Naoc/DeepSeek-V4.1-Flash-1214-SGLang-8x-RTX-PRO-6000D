"""Opt-in synthetic streaming probe. Stores no prompt text or response text."""
import argparse, asyncio, json, statistics, time
import aiohttp

async def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=30000)
    parser.add_argument('--tokens',type=int,default=512)
    parser.add_argument('--rows',type=int,default=0)
    options=parser.parse_args()
    assert 1<=options.tokens<=8192 and 0<=options.rows<=12000
    url=f'http://127.0.0.1:{options.port}/v1/chat/completions'
    async with aiohttp.ClientSession(trust_env=False,timeout=aiohttp.ClientTimeout(total=1800)) as client:
        async def run(i,limit):
            history=''.join(f'记录 {j}，测量值 {(i+11)*j%997}。\n' for j in range(options.rows))
            req=dict(model='deepseek-v4.1-flash-1214',messages=[{'role':'user','content':f'第{i}组数据。\n'+history+'用中文详细说明如何检查数据缺失及异常值，举例并给出可复现实验。'}],
                     max_tokens=limit,temperature=1.0,top_p=1.0,stream=True,
                     stream_options={'include_usage':True},chat_template_kwargs={'thinking':True})
            start=time.monotonic();first=last=None;usage={};done=False
            async with client.post(url,json=req)as response:
                response.raise_for_status()
                async for line in response.content:
                    if not line.startswith(b'data:'):continue
                    if line[5:].strip()==b'[DONE]':
                        done=True;break
                    chunk=json.loads(line[5:]);usage=chunk.get('usage')or usage
                    if not chunk.get('choices'):continue
                    d=chunk['choices'][0].get('delta')or {}
                    if d.get('reasoning_content')or d.get('reasoning'):first=first or time.monotonic()
                    if d.get('content')or d.get('reasoning_content')or d.get('reasoning'):last=time.monotonic()
            assert done and usage and last and first and last>first
            return (usage['prompt_tokens'],first-start,(usage['completion_tokens']-1)/(last-first))
        for i in range(8):await run(i,64)
        for c in (1,4,8,8,4,1):
            z=await asyncio.gather(*(run(i,options.tokens)for i in range(c)))
            print(json.dumps(dict(users=c,prompt_tokens=statistics.median(x[0]for x in z),
              first_s=round(statistics.median(x[1]for x in z),4),tokens_per_second=round(statistics.median(x[2]for x in z),2))))
if __name__=='__main__':asyncio.run(main())
