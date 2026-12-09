"""
MCP 网关（方案B）
对外：只暴露 config.yaml 里 expose 列出的几个高层工具（delegate）
对内：便宜模型多轮调用下游 MCP，只把精简结果返回给主模型
管理页：/admin（手机可用），可增删换小助手用的模型、增删 MCP、测试、额度用完自动切备用
启动：python gateway.py
"""
import asyncio
import base64
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import time
import uuid
from collections import deque
from contextlib import AsyncExitStack
from urllib.parse import parse_qs

import uvicorn
import yaml
from mcp import ClientSession
from mcp.client.sse import sse_client
from mcp.client.streamable_http import streamablehttp_client
from mcp.server.fastmcp import FastMCP
from openai import APIConnectionError, APIStatusError, AsyncOpenAI
from starlette.responses import HTMLResponse, JSONResponse, Response

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
os.makedirs(DATA, exist_ok=True)
os.makedirs(os.path.join(BASE, "logs"), exist_ok=True)


def load_config():
    with open(os.path.join(BASE, "config.yaml"), encoding="utf-8") as f:
        # ${ENV_NAME} 会被替换成环境变量，密钥不要直接写进文件
        return yaml.safe_load(os.path.expandvars(f.read()))


CFG = load_config()
LIM = CFG.get("limits", {})
MAX_TURNS = LIM.get("max_turns", 8)
TOOL_TIMEOUT = LIM.get("tool_timeout", 60)
MAX_CHARS = LIM.get("max_result_chars", 6000)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(BASE, "logs", "gateway.log"), encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("gateway")

# ───────────── 小助手模型设置（管理页改的就是这里，存在 data/settings.json）─────────────
SET_PATH = os.path.join(DATA, "settings.json")


def save_settings(s):
    tmp = SET_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False, indent=2)
    os.chmod(tmp, 0o600)
    os.replace(tmp, SET_PATH)


def load_settings():
    exists = os.path.exists(SET_PATH)
    if exists:
        with open(SET_PATH, encoding="utf-8") as f:
            s = json.load(f)
    else:
        s = {
            "presets": [],
            "active": "",
            "fallback": True,
        }
    changed = not exists
    if "downstream" not in s:
        s["downstream"] = {n: dict(c) for n, c in CFG["downstream"].items()}
        changed = True
    if "expose" not in s:
        s["expose"] = [{"name": e["name"], "description": e["description"],
                        "servers": e["servers"], "prompt": e["prompt"]} for e in CFG["expose"]]
        changed = True
    if changed:
        save_settings(s)
    return s


SET = load_settings()
RECENT = deque(maxlen=30)
_clients = {}
SWITCH_STATUS = {401, 402, 403, 429}  # 额度用完、key 失效、限流 → 换下一个模型


def get_client(p):
    k = (p["base_url"], p["api_key"])
    if k not in _clients:
        _clients[k] = AsyncOpenAI(base_url=p["base_url"], api_key=p["api_key"], timeout=int(SET.get("model_timeout", 60)))
    return _clients[k]


def candidates():
    ps = SET["presets"]
    act = [p for p in ps if p["id"] == SET["active"]]
    if not SET.get("fallback"):
        return act or ps[:1]
    return act + [p for p in ps if p["id"] != SET["active"]]


async def chat(messages, tools):
    """按顺序尝试：当前模型 → （开启自动切换时）其他备用模型。"""
    last = None
    for p in candidates():
        try:
            kw = dict(model=p["model"], messages=messages, temperature=0.2)
            if tools:
                kw["tools"] = tools
            return await get_client(p).chat.completions.create(**kw), p
        except APIStatusError as e:
            last = e
            log.warning("模型 %s 返回 %s：%s", p["name"], e.status_code, str(e)[:120])
            if e.status_code not in SWITCH_STATUS and e.status_code < 500:
                raise
        except APIConnectionError as e:
            last = e
            log.warning("模型 %s 连接失败：%s", p["name"], e)
    raise last or RuntimeError("还没有配置模型预设，请先到管理页添加一个")


# ───────────── 下游 MCP ─────────────
class Downstream:
    """一个下游 MCP：后台任务保持长连接，出错后自动重连。"""

    def __init__(self, name, conf):
        self.name, self.conf = name, conf
        self.session, self.tools = None, []
        self._task, self._err = None, None
        self._stop, self._ready = asyncio.Event(), asyncio.Event()
        self._lock = asyncio.Lock()

    async def _run(self):
        mode = self.conf.get("transport", "http")
        order = ["http", "sse"] if mode == "auto" else [mode]
        try:
            for i, tp in enumerate(order):
                connected = False
                try:
                    async with AsyncExitStack() as stack:
                        url, headers = self.conf["url"], self.conf.get("headers") or {}
                        if tp == "sse":
                            r, w = await stack.enter_async_context(sse_client(url, headers=headers))
                        else:
                            r, w, _ = await stack.enter_async_context(
                                streamablehttp_client(url, headers=headers))
                        s = await stack.enter_async_context(ClientSession(r, w))
                        await s.initialize()
                        self.tools = (await s.list_tools()).tools
                        self.session = s
                        connected = True
                        log.info("已连接下游 %s（%s），工具数 %d", self.name, tp, len(self.tools))
                        self._ready.set()
                        await self._stop.wait()
                    break
                except Exception as e:  # noqa
                    if not connected and i < len(order) - 1:
                        log.warning("下游 %s 用 %s 连不上，换 %s 再试", self.name, tp, order[i + 1])
                        continue
                    self._err = e
                    log.exception("下游 %s 出错", self.name)
                    break
        finally:
            self.session = None
            self._ready.set()

    async def ensure(self):
        async with self._lock:
            if self.session is not None:
                return
            self._stop, self._ready, self._err = asyncio.Event(), asyncio.Event(), None
            self._task = asyncio.create_task(self._run())
            await asyncio.wait_for(self._ready.wait(), timeout=30)
            if self.session is None:
                raise RuntimeError(f"连接下游 {self.name} 失败：{self._err}")

    async def reset(self):
        self._stop.set()
        if self._task:
            try:
                await asyncio.wait_for(self._task, timeout=5)
            except Exception:  # noqa
                pass
        self.session = None

    async def call(self, tool, args):
        for attempt in (1, 2):  # 会话失效（比如某个下游 MCP被重启过）时，重连后重试一次
            await self.ensure()
            try:
                return await asyncio.wait_for(
                    self.session.call_tool(tool, args), timeout=int(SET.get("tool_timeout", TOOL_TIMEOUT)))
            except Exception:
                await self.reset()
                if attempt == 2:
                    raise


DOWN = {n: Downstream(n, c) for n, c in SET["downstream"].items()}


def server_names(expose):
    s = expose["servers"]
    if s == "*" or "*" in s:
        return list(DOWN)
    return [x for x in s if x in DOWN]


def result_text(res):
    parts = []
    for c in res.content:
        t = getattr(c, "text", None)
        parts.append(t if t is not None else f"[{c.type} 内容已省略]")
    s = "\n".join(parts)
    if getattr(res, "isError", False):
        s = "[工具返回错误] " + s
    if len(s) > MAX_CHARS:
        s = s[:MAX_CHARS] + f"\n…（已截断，原长 {len(s)} 字）"
    return s


# ───────────── 小助手主循环 ─────────────
async def run_agent(expose, task, mode):
    t0 = time.time()
    route, tools, skipped = {}, [], []
    for sname in server_names(expose):
        d = DOWN[sname]
        try:
            await d.ensure()
        except Exception as ex:  # noqa
            log.warning("下游 %s 连不上，已跳过：%s", sname, ex)
            skipped.append(sname)
            continue
        allow, deny = d.conf.get("allow_tools"), d.conf.get("deny_tools") or []
        for t in d.tools:
            if t.name in deny or (allow and t.name not in allow):
                continue
            fname = re.sub(r"[^A-Za-z0-9_-]", "_", f"{d.name}__{t.name}")[:64]
            route[fname] = (d, t.name)
            tools.append({"type": "function", "function": {
                "name": fname, "description": (t.description or "")[:500],
                "parameters": t.inputSchema or {"type": "object", "properties": {}}}})
    if not tools:
        raise RuntimeError("没有可用的工具来源（没勾选 MCP，或都连接失败：" + "、".join(skipped) + "）")

    messages = [{"role": "system", "content": expose["prompt"]},
                {"role": "user", "content": task}]
    used, raws, final, nudged, model_name = [], [], "", False, "-"

    for _ in range(max(1, min(50, int(SET.get("max_turns", MAX_TURNS))))):
        resp, p = await chat(messages, tools)
        model_name = f'{p["name"]}/{p["model"]}'
        msg = resp.choices[0].message
        if not msg.tool_calls:
            if not used and not nudged:  # 防止它不调工具直接编
                nudged = True
                messages.append({"role": "assistant", "content": msg.content or ""})
                messages.append({"role": "user", "content": "你还没有调用任何工具。必须先调用工具再回答，不要编造。"})
                continue
            final = msg.content or ""
            break

        messages.append({"role": "assistant", "content": msg.content, "tool_calls": [
            {"id": tc.id, "type": "function",
             "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
            for tc in msg.tool_calls]})

        async def one(tc):
            if tc.function.name not in route:
                return tc.id, f"[网关] 不存在的工具 {tc.function.name}"
            d, real = route[tc.function.name]
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            try:
                res = await d.call(real, args)
                used.append(f"{d.name}.{real}")
                return tc.id, result_text(res)
            except Exception as e:  # noqa
                log.warning("调用 %s.%s 失败：%s", d.name, real, e)
                return tc.id, f"[网关] 调用失败：{e}"

        for tid, text in await asyncio.gather(*(one(tc) for tc in msg.tool_calls)):
            raws.append(text)
            messages.append({"role": "tool", "tool_call_id": tid, "content": text})
    else:
        final = "（达到最大轮数，以下是最后一次工具返回）\n" + (raws[-1] if raws else "")

    if not used:
        out = "【网关提示：小助手没有调用任何工具，以下内容不可信】\n" + final
    elif mode == "raw":
        out = "\n\n".join(raws[-3:])
    else:
        out = final
    secs = time.time() - t0
    log.info("任务=%r 模式=%s 用到=%s 模型=%s 用时=%.1fs", task[:80], mode, used, model_name, secs)
    RECENT.appendleft({"t": time.strftime("%m-%d %H:%M:%S"), "task": task[:300], "tool": expose["name"],
                       "used": used, "secs": round(secs, 1), "model": model_name, "ok": bool(used),
                       "out": str(out)[:1500] if used else str(out)[:20000]})
    return out


# ───────────── 对外的 MCP ─────────────
try:
    from mcp.server.transport_security import TransportSecuritySettings

    mcp = FastMCP(CFG["server"]["name"], transport_security=TransportSecuritySettings(
        enable_dns_rebinding_protection=False))
except (ImportError, TypeError):
    mcp = FastMCP(CFG["server"]["name"])


def make_tool(name):
    async def _fn(task: str, mode: str = "summary") -> str:
        ex = next((e for e in SET["expose"] if e["name"] == name), None)
        if not ex:
            return "[网关] 这个入口已被移除"
        try:
            return await run_agent(ex, task, mode)
        except Exception as e:  # noqa
            log.exception("网关出错")
            RECENT.appendleft({"t": time.strftime("%m-%d %H:%M:%S"), "task": task[:80],
                               "tool": name, "used": [], "secs": 0, "model": "-",
                               "ok": False, "err": str(e)[:20000]})
            return f"[网关出错] {e}"

    return _fn


for e in SET["expose"]:
    mcp.add_tool(make_tool(e["name"]), name=e["name"], description=e["description"])


# ───────────── 管理页接口 ─────────────
def mask_url(u):
    base, _, q = u.partition("?")
    return base + ("?…" if q else "")


NAME_RE = re.compile(r"^[A-Za-z0-9_]{1,24}$")


def mask(k):
    k = str(k) if k else k
    return "未设置" if not k else (k[:4] + "…" + k[-4:] if len(k) > 12 else "已设置")


async def admin_page(request):
    with open(os.path.join(BASE, "admin.html"), encoding="utf-8") as f:
        return HTMLResponse(f.read())


async def api_state(request):
    return JSONResponse({
        "presets": [{"id": p["id"], "name": p["name"], "base_url": p["base_url"],
                     "model": p["model"], "key": mask(p["api_key"])} for p in SET["presets"]],
        "active": SET["active"], "fallback": SET.get("fallback", True), "recent": list(RECENT),
        "downstream": [{"name": n, "label": d.conf.get("label", ""), "url": mask_url(d.conf["url"]), "full_url": d.conf["url"], "auth_val": (d.conf.get("headers") or {}).get("Authorization", ""),
                        "transport": d.conf.get("transport", "http"),
                        "connected": d.session is not None,
                        "tools": len(d.tools) if d.session is not None else None,
                        "auth": bool((d.conf.get("headers") or {}).get("Authorization"))}
                       for n, d in DOWN.items()],
        "expose": [{"name": e["name"], "description": e["description"], "servers": e["servers"], "prompt": e.get("prompt", "")}
                   for e in SET["expose"]],
        "max_turns": SET.get("max_turns", MAX_TURNS),
        "tool_timeout": SET.get("tool_timeout", TOOL_TIMEOUT),
        "model_timeout": SET.get("model_timeout", 60)})


async def api_preset(request):
    b = await request.json()
    name, url, model = b.get("name", "").strip(), b.get("base_url", "").strip(), b.get("model", "").strip()
    if not (name and model and url.startswith("http")):
        return JSONResponse({"ok": False, "error": "名称、模型、接口地址（http 开头）都要填"})
    key = b.get("api_key", "").strip()
    cur = next((p for p in SET["presets"] if p["id"] == b.get("id")), None)
    if cur:
        cur.update(name=name, base_url=url, model=model)
        if key:
            cur["api_key"] = key
    else:
        if not key:
            same = next((p for p in SET["presets"]
                         if p["base_url"].rstrip("/") == url.rstrip("/")), None)
            key = same["api_key"] if same else ""
        if not key:
            return JSONResponse({"ok": False, "error": "这个地址还没存过 Key，请填 Key"})
        SET["presets"].append({"id": uuid.uuid4().hex[:8], "name": name,
                               "base_url": url, "api_key": key, "model": model})
    save_settings(SET)
    return JSONResponse({"ok": True})


async def api_models(request):
    b = await request.json()
    url = b.get("base_url", "").strip()
    key = b.get("api_key", "").strip()
    if not url.startswith("http"):
        return JSONResponse({"ok": False, "error": "接口地址要以 http 开头"})
    if not key:
        cur = next((p for p in SET["presets"] if p["id"] == b.get("id")), None)
        if cur and cur["base_url"].rstrip("/") == url.rstrip("/"):
            key = cur["api_key"]
        if not key:
            same = next((q for q in SET["presets"]
                         if q["base_url"].rstrip("/") == url.rstrip("/")), None)
            if same:
                key = same["api_key"]
    if not key:
        return JSONResponse({"ok": False, "error": "请填 Key（这个地址还没存过 Key）"})
    client = AsyncOpenAI(base_url=url, api_key=key, timeout=20)
    try:
        r = await client.models.list()
        ids = sorted({m.id for m in r.data})
        return JSONResponse({"ok": True, "models": ids})
    except APIStatusError as e:
        return JSONResponse({"ok": False, "error": "中转站返回 %s" % e.status_code})
    except Exception as e:
        return JSONResponse({"ok": False, "error": "拉取失败：%s" % str(e)[:120]})
    finally:
        await client.close()


async def api_delete(request):
    b = await request.json()
    if len(SET["presets"]) <= 1:
        return JSONResponse({"ok": False, "error": "至少要留一个"})
    SET["presets"] = [p for p in SET["presets"] if p["id"] != b.get("id")]
    if SET["active"] not in [p["id"] for p in SET["presets"]]:
        SET["active"] = SET["presets"][0]["id"]
    save_settings(SET)
    return JSONResponse({"ok": True})


async def api_active(request):
    b = await request.json()
    if b.get("id") in [p["id"] for p in SET["presets"]]:
        SET["active"] = b["id"]
        save_settings(SET)
    return JSONResponse({"ok": True})


async def api_fallback(request):
    SET["fallback"] = bool((await request.json()).get("enabled"))
    save_settings(SET)
    return JSONResponse({"ok": True})


async def api_test(request):
    b = await request.json()
    p = next((x for x in SET["presets"] if x["id"] == b.get("id")), None)
    if not p:
        return JSONResponse({"ok": False, "error": "找不到这个预设"})
    ping = {"type": "function", "function": {
        "name": "ping", "description": "测试用工具，调用它即可",
        "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}}}
    t0 = time.time()
    try:
        r = await get_client(p).chat.completions.create(
            model=p["model"], max_tokens=64, tools=[ping], tool_choice="auto",
            messages=[{"role": "user", "content": "请调用 ping 工具，参数 text 填 hi。"}])
        m = r.choices[0].message
        return JSONResponse({"ok": True, "ms": int((time.time() - t0) * 1000),
                             "tool_ok": bool(m.tool_calls), "reply": (m.content or "")[:80]})
    except Exception as e:  # noqa
        return JSONResponse({"ok": False, "error": str(e)[:300]})


async def api_ds_save(request):
    b = await request.json()
    name, orig = b.get("name", "").strip(), (b.get("orig") or None)
    url, auth = b.get("url", "").strip(), b.get("auth", "").strip()
    transport = b.get("transport") if b.get("transport") in ("sse", "http") else "auto"
    if not NAME_RE.match(name):
        return JSONResponse({"ok": False, "error": "名字只能用英文、数字、下划线（最长24位）"})
    if name in SET["downstream"] and name != orig:
        return JSONResponse({"ok": False, "error": "已经有同名的了"})
    old = SET["downstream"].get(orig) if orig else None
    if not url:
        if not old:
            return JSONResponse({"ok": False, "error": "地址必须填"})
        url = old["url"]
    if not url.startswith("http"):
        return JSONResponse({"ok": False, "error": "地址要以 http 开头"})
    conf = dict(old) if old else {}
    conf.update(url=url, transport=transport)
    conf["label"] = b.get("label", "").strip()[:30]
    if auth:
        conf["headers"] = {"Authorization": auth}
    if orig and orig in DOWN:
        await DOWN[orig].reset()
        DOWN.pop(orig, None)
        SET["downstream"].pop(orig, None)
    SET["downstream"][name] = conf
    DOWN[name] = Downstream(name, conf)
    if orig and orig != name:
        for e in SET["expose"]:
            if isinstance(e["servers"], list):
                e["servers"] = [name if x == orig else x for x in e["servers"]]
    save_settings(SET)
    return JSONResponse({"ok": True})


async def api_ds_delete(request):
    name = (await request.json()).get("name")
    if name in DOWN:
        await DOWN[name].reset()
        DOWN.pop(name, None)
    SET["downstream"].pop(name, None)
    for e in SET["expose"]:
        if isinstance(e["servers"], list):
            e["servers"] = [x for x in e["servers"] if x != name]
    save_settings(SET)
    return JSONResponse({"ok": True})


async def api_ds_test(request):
    d = DOWN.get((await request.json()).get("name"))
    if not d:
        return JSONResponse({"ok": False, "error": "找不到这个 MCP"})
    await d.reset()
    try:
        await d.ensure()
        return JSONResponse({"ok": True, "tools": [t.name for t in d.tools][:60]})
    except Exception as e:  # noqa
        return JSONResponse({"ok": False, "error": str(e)[:300]})


async def api_expose(request):
    b = await request.json()
    ex = next((e for e in SET["expose"] if e["name"] == b.get("name")), None)
    if not ex:
        return JSONResponse({"ok": False, "error": "找不到这个入口"})
    if "servers" in b:
        s = b.get("servers")
        ex["servers"] = "*" if s == "*" else [x for x in (s or []) if x in DOWN]
    if "prompt" in b:
        ex["prompt"] = str(b.get("prompt") or "").strip()
    save_settings(SET)
    return JSONResponse({"ok": True})


async def api_limits(request):
    b = await request.json()
    try:
        n = max(1, min(50, int(b.get("max_turns"))))
    except Exception:
        return JSONResponse({"ok": False, "error": "轮数要填 1-50 的整数"})
    SET["max_turns"] = n
    try:
        SET["tool_timeout"] = max(10, min(900, int(b.get("tool_timeout"))))
        SET["model_timeout"] = max(10, min(900, int(b.get("model_timeout"))))
    except Exception:
        return JSONResponse({"ok": False, "error": "超时秒数要填 10-900 的整数"})
    _clients.clear()
    save_settings(SET)
    return JSONResponse({"ok": True})


# ───────────── 鉴权（纯 ASGI，不会影响 MCP 的流式返回）─────────────
SESSION_COOKIE = "gw_s"
_FAILS = {}


def _session_token():
    return hmac.new(str(CFG["server"]["admin_password"]).encode(),
                    b"gw-admin-session-v1", hashlib.sha256).hexdigest()


LOGIN_HTML = """<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>登录</title>
<style>
:root{--bg:#f5f5f3;--fg:#222;--card:#fff;--bd:#ddd;--ac:#3a7ec4}
@media (prefers-color-scheme:dark){:root{--bg:#161616;--fg:#eee;--card:#202020;--bd:#333}}
body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif}
.box{width:min(86vw,340px);background:var(--card);border:1px solid var(--bd);border-radius:16px;padding:22px}
h2{margin:0 0 14px;font-size:18px}
input{width:100%;box-sizing:border-box;padding:12px;border:1px solid var(--bd);border-radius:10px;background:transparent;color:inherit;font-size:16px}
button{width:100%;margin-top:12px;padding:12px;border:0;border-radius:10px;background:var(--ac);color:#fff;font-size:16px}
#m{margin-top:10px;color:#d33;font-size:14px;min-height:1em}
</style></head><body><div class="box"><h2>小助手管理</h2>
<input id="p" type="password" placeholder="密码" autocomplete="current-password" autofocus>
<button id="b">登录</button><div id="m"></div></div>
<script>
const go=async()=>{const m=document.getElementById('m');m.textContent='';
try{const r=await fetch('/admin/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({password:document.getElementById('p').value})});
const j=await r.json();if(j.ok)location.reload();else m.textContent=j.error||'失败'}catch(e){m.textContent='网络错误'}};
document.getElementById('b').onclick=go;
document.getElementById('p').onkeydown=e=>{if(e.key==='Enter')go()};
</script></body></html>"""


class Auth:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = {k.decode().lower(): v.decode() for k, v in scope["headers"]}
        path = scope["path"]
        if path.startswith("/admin"):
            secure = headers.get("x-forwarded-proto", "") == "https"
            adm = str(CFG["server"]["admin_password"]).encode()

            if path == "/admin/login" and scope["method"] == "POST":
                body = b""
                while True:
                    m = await receive()
                    body += m.get("body", b"")
                    if not m.get("more_body"):
                        break
                ip = (headers.get("cf-connecting-ip")
                      or headers.get("x-forwarded-for", "").split(",")[0].strip() or "-")
                now = time.time()
                recent = [t for t in _FAILS.get(ip, []) if now - t < 600]
                if len(recent) >= 10:
                    resp = JSONResponse({"ok": False, "error": "试错太多次了，过 10 分钟再试"},
                                        status_code=429)
                    return await resp(scope, receive, send)
                try:
                    pw = str(json.loads(body or b"{}").get("password", ""))
                except Exception:  # noqa
                    pw = ""
                if secrets.compare_digest(pw.encode(), adm):
                    _FAILS.pop(ip, None)
                    resp = JSONResponse({"ok": True})
                    resp.set_cookie(SESSION_COOKIE, _session_token(), max_age=31536000,
                                    path="/admin", httponly=True, samesite="lax", secure=secure)
                    return await resp(scope, receive, send)
                recent.append(now)
                _FAILS[ip] = recent
                await asyncio.sleep(1)
                resp = JSONResponse({"ok": False, "error": "密码不对"}, status_code=401)
                return await resp(scope, receive, send)

            if path == "/admin/logout" and scope["method"] == "POST":
                resp = JSONResponse({"ok": True})
                resp.delete_cookie(SESSION_COOKIE, path="/admin")
                return await resp(scope, receive, send)

            cookies = {}
            for part in headers.get("cookie", "").split(";"):
                if "=" in part:
                    k, v = part.strip().split("=", 1)
                    cookies[k] = v
            ok = secrets.compare_digest(cookies.get(SESSION_COOKIE, "").encode(),
                                        _session_token().encode())
            if not ok and headers.get("authorization", "").startswith("Basic "):
                try:
                    pw = base64.b64decode(headers["authorization"][6:]).decode().split(":", 1)[1]
                    ok = secrets.compare_digest(pw.encode(), adm)
                except Exception:  # noqa
                    ok = False
            if not ok:
                if path == "/admin" and scope["method"] == "GET":
                    resp = HTMLResponse(LOGIN_HTML)
                else:
                    resp = JSONResponse({"error": "unauthorized"}, status_code=401)
                return await resp(scope, receive, send)
        else:
            q = parse_qs(scope.get("query_string", b"").decode())
            got = headers.get("authorization", "").removeprefix("Bearer ").strip() or \
                (q.get("key") or [""])[0]
            if not secrets.compare_digest(got, str(CFG["server"]["api_key"])):
                resp = JSONResponse({"error": "unauthorized"}, status_code=401)
                return await resp(scope, receive, send)
        await self.app(scope, receive, send)


app = mcp.streamable_http_app()
app.add_route("/admin", admin_page, methods=["GET"])
app.add_route("/admin/api/state", api_state, methods=["POST"])
app.add_route("/admin/api/preset", api_preset, methods=["POST"])
app.add_route("/admin/api/models", api_models, methods=["POST"])
app.add_route("/admin/api/delete", api_delete, methods=["POST"])
app.add_route("/admin/api/active", api_active, methods=["POST"])
app.add_route("/admin/api/fallback", api_fallback, methods=["POST"])
app.add_route("/admin/api/test", api_test, methods=["POST"])
app.add_route("/admin/api/ds_save", api_ds_save, methods=["POST"])
app.add_route("/admin/api/ds_delete", api_ds_delete, methods=["POST"])
app.add_route("/admin/api/ds_test", api_ds_test, methods=["POST"])
app.add_route("/admin/api/expose", api_expose, methods=["POST"])
app.add_route("/admin/api/limits", api_limits, methods=["POST"])
app.add_middleware(Auth)

if __name__ == "__main__":
    uvicorn.run(app, host=CFG["server"].get("host", "127.0.0.1"), port=CFG["server"].get("port", 8780))
