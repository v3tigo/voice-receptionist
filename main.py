import asyncio
import hashlib
import hmac
import json
import os
from xml.sax.saxutils import escape

import httpx
import websockets
from dotenv import load_dotenv
from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from twilio.request_validator import RequestValidator

load_dotenv()
app = FastAPI(title="AI Voice Receptionist")

# Required settings: fail at startup if missing
OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]
HOST = os.environ["PUBLIC_WS_HOST"]
TWILIO_SID = os.environ["TWILIO_ACCOUNT_SID"]
TWILIO_TOKEN = os.environ["TWILIO_AUTH_TOKEN"]
FRONT_DESK = os.environ["SLACK_WEBHOOK_FRONT_DESK"]
HUMAN_NUMBER = os.environ["HUMAN_TRANSFER_NUMBER"]
MODEL = os.getenv("OPENAI_REALTIME_MODEL", "gpt-realtime")

PROMPT = (
    "You are the after-hours receptionist for Acme. Start every call by greeting the caller and saying you are an AI assistant. "
    "Collect name, company, reason and callback number, then use take_message. You cannot book appointments: "
    "include the preferred time in the message and say the team will confirm. "
    "If there is a risk to life, tell the caller to hang up and call emergency services. "
    "Use transfer_to_human if they ask for a person or say it is urgent. "
    "Only say something was done if the tool returns success. No medical, legal or financial advice."
)


def tool(name, description, fields):
    return {"type": "function", "name": name, "description": description,
            "parameters": {"type": "object", "properties": {f: {"type": "string"} for f in fields}, "required": fields}}


TOOLS = [
    tool("take_message", "Send a message to the team.", ["name", "reason", "callback_number"]),
    tool("transfer_to_human", "Transfer the call to a person.", ["reason"]),
]


def sign(call_sid: str) -> str:
    return hmac.new(TWILIO_TOKEN.encode(), call_sid.encode(), hashlib.sha256).hexdigest()


@app.post("/voice/incoming")
async def incoming(request: Request):
    form = dict(await request.form())
    url = f"https://{HOST}/voice/incoming"
    if not RequestValidator(TWILIO_TOKEN).validate(url, form, request.headers.get("X-Twilio-Signature", "")):
        return Response(status_code=403)
    twiml = (f'<Response><Connect><Stream url="wss://{HOST}/media-stream">'
             f'<Parameter name="token" value="{sign(form["CallSid"])}"/>'
             "</Stream></Connect></Response>")
    return Response(content=twiml, media_type="application/xml")


async def run_tool(name: str, args: dict, call_sid: str) -> dict:
    try:
        async with httpx.AsyncClient(timeout=8) as client:
            if name == "take_message":
                text = "New call message\n" + "\n".join(f"{k}: {v}" for k, v in args.items())
                text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                r = await client.post(FRONT_DESK, json={"text": text})
            elif name == "transfer_to_human":
                twiml = (f"<Response><Say>Connecting you now.</Say><Dial>{escape(HUMAN_NUMBER)}</Dial>"
                         "<Say>Sorry, nobody answered. Please call back.</Say></Response>")
                r = await client.post(
                    f"https://api.twilio.com/2010-04-01/Accounts/{TWILIO_SID}/Calls/{call_sid}.json",
                    auth=(TWILIO_SID, TWILIO_TOKEN), data={"Twiml": twiml})
            else:
                return {"success": False, "error": "Unknown tool"}
            r.raise_for_status()
        return {"success": True}
    except httpx.HTTPError:
        return {"success": False, "error": "The action failed. Tell the caller."}


@app.websocket("/media-stream")
async def media_stream(ws: WebSocket):
    await ws.accept()
    # Authenticate the call before opening a paid OpenAI session
    try:
        async with asyncio.timeout(10):
            while True:
                msg = json.loads(await ws.receive_text())
                if msg.get("event") == "start":
                    break
        start = msg["start"]
        call_sid, stream_sid = start["callSid"], start["streamSid"]
        if not hmac.compare_digest(start.get("customParameters", {}).get("token", ""), sign(call_sid)):
            await ws.close(code=1008)
            return
    except (TimeoutError, KeyError, ValueError, WebSocketDisconnect):
        return

    async with websockets.connect(
        f"wss://api.openai.com/v1/realtime?model={MODEL}",
        additional_headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
    ) as ai:
        async def send(obj):
            await ai.send(json.dumps(obj))

        await send({"type": "session.update", "session": {
            "type": "realtime", "output_modalities": ["audio"], "instructions": PROMPT, "tools": TOOLS,
            "audio": {
                "input": {"format": {"type": "audio/pcmu"}, "turn_detection": {"type": "server_vad"}},
                "output": {"format": {"type": "audio/pcmu"}, "voice": "alloy"},
            }}})
        await send({"type": "response.create"})  # greet first

        async def from_twilio():
            try:
                while True:
                    m = json.loads(await ws.receive_text())
                    if m.get("event") == "media":
                        await send({"type": "input_audio_buffer.append", "audio": m["media"]["payload"]})
                    elif m.get("event") == "stop":
                        break
            except WebSocketDisconnect:
                pass

        async def from_openai():
            async for raw in ai:
                d = json.loads(raw)
                t = d.get("type")
                if t == "response.output_audio.delta":
                    await ws.send_json({"event": "media", "streamSid": stream_sid, "media": {"payload": d["delta"]}})
                elif t == "input_audio_buffer.speech_started":
                    await ws.send_json({"event": "clear", "streamSid": stream_sid})  # caller interrupts
                elif t == "response.done":
                    calls = [i for i in d["response"].get("output", []) if i.get("type") == "function_call"]
                    for c in calls:
                        result = await run_tool(c["name"], json.loads(c["arguments"] or "{}"), call_sid)
                        await send({"type": "conversation.item.create", "item": {
                            "type": "function_call_output", "call_id": c["call_id"], "output": json.dumps(result)}})
                    if calls:
                        await send({"type": "response.create"})
                elif t == "error":
                    print("OpenAI error:", d.get("error"))

        tasks = [asyncio.create_task(from_twilio()), asyncio.create_task(from_openai())]
        _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for p in pending:
            p.cancel()
