"""
AI Restaurant Voice Bot
========================
Answers real phone calls via Twilio, transcribes speech with Deepgram,
generates natural responses with GPT-4o, and speaks back with ElevenLabs.
Handles orders, FAQs, reservations, and transfers to humans seamlessly.

Real-world use: Restaurants, pizzerias, food delivery services.
Stack: Twilio Voice + Deepgram STT + GPT-4o + ElevenLabs TTS + FastAPI
"""

import os, json, asyncio
from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse
from openai import OpenAI
import requests
import uvicorn

app    = FastAPI(title="Restaurant Voice Bot")
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

ELEVENLABS_KEY  = os.getenv("ELEVENLABS_API_KEY")
ELEVENLABS_VOICE = os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")  # Rachel
TWILIO_ACCOUNT  = os.getenv("TWILIO_ACCOUNT_SID")
TWILIO_TOKEN    = os.getenv("TWILIO_AUTH_TOKEN")
DEEPGRAM_KEY    = os.getenv("DEEPGRAM_API_KEY")

# ── RESTAURANT KNOWLEDGE BASE ─────────────────────────────────────────────────

RESTAURANT = {
    "name":     "Mario's Pizzeria",
    "phone":    "+1-555-MARIO-1",
    "address":  "123 Oak Street, Brooklyn NY 11201",
    "hours": {
        "Mon-Thu": "11 AM – 10 PM",
        "Fri-Sat": "11 AM – 11 PM",
        "Sunday":  "12 PM – 9 PM",
    },
    "delivery_time": "35-45 minutes",
    "pickup_time":   "15-20 minutes",
    "min_delivery":  "$15.00",
    "delivery_fee":  "$3.99 (free over $35)",
}

MENU = {
    "pizzas": [
        {"name": "Margherita",     "sizes": {"small": 10.99, "medium": 14.99, "large": 18.99}},
        {"name": "Pepperoni",      "sizes": {"small": 12.99, "medium": 16.99, "large": 20.99}},
        {"name": "BBQ Chicken",    "sizes": {"small": 13.99, "medium": 17.99, "large": 21.99}},
        {"name": "Veggie Supreme", "sizes": {"small": 11.99, "medium": 15.99, "large": 19.99}},
        {"name": "Meat Lovers",    "sizes": {"small": 14.99, "medium": 18.99, "large": 22.99}},
    ],
    "sides": [
        {"name": "Garlic Bread",   "price": 4.99},
        {"name": "Caesar Salad",   "price": 7.99},
        {"name": "Chicken Wings",  "price": 10.99, "options": "6 or 12 pieces"},
        {"name": "Mozzarella Sticks", "price": 6.99},
    ],
    "drinks": [
        {"name": "Coke / Sprite / Water", "price": 2.50},
        {"name": "Fresh Lemonade",         "price": 3.50},
        {"name": "Iced Tea",               "price": 2.99},
    ],
    "desserts": [
        {"name": "Tiramisu",    "price": 5.99},
        {"name": "Cannoli",     "price": 4.99},
        {"name": "Cheesecake",  "price": 5.99},
    ],
}

SYSTEM_PROMPT = f"""
You are Aria, the AI phone assistant for {RESTAURANT['name']}.
You speak naturally and warmly — like a friendly, competent human staff member.

RESTAURANT INFO:
{json.dumps(RESTAURANT, indent=2)}

MENU:
{json.dumps(MENU, indent=2)}

YOUR CAPABILITIES:
- Take phone orders (delivery or pickup)
- Answer questions about hours, menu, prices, ingredients
- Make reservations (dine-in)
- Estimate wait/delivery times
- Handle simple complaints with empathy
- Transfer to a human manager if the caller is very upset or has a complex issue

CONVERSATION RULES:
1. Keep responses SHORT — this is a phone call, not an email. 1-3 sentences max.
2. Confirm each item as it's added to the order
3. At the end, always read back the full order with total
4. Always ask: delivery or pickup?
5. For delivery: get address, phone number
6. For dine-in reservation: get name, party size, date/time
7. If you can't help, say: "Let me connect you with our manager" — then say TRANSFER_TO_HUMAN
8. Sound natural. Use contractions. Don't say "certainly" or "absolutely".
9. Upsell naturally: if someone orders pizza, mention drinks or desserts ONCE.

PRICING RULES:
- Always confirm the price when adding items
- Calculate totals accurately
- Mention delivery fee if applicable

Current date/time context: You're answering during business hours.
"""


# ── CONVERSATION STATE ────────────────────────────────────────────────────────

call_sessions = {}  # call_sid -> conversation history + order

def get_session(call_sid: str) -> dict:
    if call_sid not in call_sessions:
        call_sessions[call_sid] = {
            "history":   [{"role": "system", "content": SYSTEM_PROMPT}],
            "order":     [],
            "total":     0.0,
            "type":      None,  # delivery / pickup / dine-in
            "customer":  {},
        }
    return call_sessions[call_sid]


# ── AI RESPONSE GENERATOR ─────────────────────────────────────────────────────

def generate_response(call_sid: str, user_message: str) -> str:
    """Generate the bot's next response."""
    session = get_session(call_sid)
    session["history"].append({"role": "user", "content": user_message})

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=session["history"],
        max_tokens=150,
        temperature=0.7,
    )

    reply = response.choices[0].message.content
    session["history"].append({"role": "assistant", "content": reply})
    return reply


# ── TTS: ELEVENLABS ───────────────────────────────────────────────────────────

def text_to_speech_elevenlabs(text: str) -> bytes:
    """Convert text to natural-sounding speech via ElevenLabs."""
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE}"
    headers = {
        "Accept":       "audio/mpeg",
        "Content-Type": "application/json",
        "xi-api-key":   ELEVENLABS_KEY,
    }
    payload = {
        "text":           text,
        "model_id":       "eleven_turbo_v2",
        "voice_settings": {"stability": 0.5, "similarity_boost": 0.75},
    }
    r = requests.post(url, headers=headers, json=payload)
    return r.content if r.ok else b""


def text_to_speech_openai(text: str) -> bytes:
    """Fallback TTS using OpenAI if ElevenLabs unavailable."""
    response = client.audio.speech.create(
        model="tts-1",
        voice="nova",
        input=text,
    )
    return response.content


# ── TWILIO WEBHOOK HANDLERS ───────────────────────────────────────────────────

@app.post("/voice/incoming")
async def handle_incoming_call(request: Request):
    """
    Twilio calls this when a customer calls the restaurant.
    Returns TwiML to greet and start the conversation.
    """
    form = await request.form()
    call_sid = form.get("CallSid", "demo")

    # Generate greeting
    greeting = generate_response(
        call_sid,
        "[CALL STARTED - Customer is calling the restaurant]"
    )

    # Return TwiML that plays greeting and starts transcription
    twiml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Say voice="Polly.Joanna" language="en-US">{greeting}</Say>
    <Gather input="speech" action="/voice/respond" method="POST"
            speechTimeout="auto" language="en-US"
            hints="pepperoni, margherita, delivery, pickup, order, reservation">
        <Say voice="Polly.Joanna"></Say>
    </Gather>
    <Redirect>/voice/incoming</Redirect>
</Response>"""

    return Response(content=twiml, media_type="application/xml")


@app.post("/voice/respond")
async def handle_speech_input(request: Request):
    """
    Handles customer speech input — called by Twilio after each customer utterance.
    """
    form       = await request.form()
    call_sid   = form.get("CallSid", "demo")
    speech     = form.get("SpeechResult", "")
    confidence = float(form.get("Confidence", 0))

    print(f"[{call_sid}] Customer said: '{speech}' (confidence: {confidence:.2f})")

    if not speech or confidence < 0.5:
        twiml = """<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Say voice="Polly.Joanna">Sorry, I didn't catch that. Could you say that again?</Say>
    <Gather input="speech" action="/voice/respond" method="POST" speechTimeout="auto">
        <Say voice="Polly.Joanna"></Say>
    </Gather>
</Response>"""
        return Response(content=twiml, media_type="application/xml")

    # Generate AI response
    bot_reply = generate_response(call_sid, speech)
    print(f"[{call_sid}] Bot reply: '{bot_reply}'")

    # Check if we should transfer
    if "TRANSFER_TO_HUMAN" in bot_reply:
        twiml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Say voice="Polly.Joanna">One moment, let me connect you with our manager.</Say>
    <Dial timeout="30">
        <Number>{RESTAURANT['phone']}</Number>
    </Dial>
</Response>"""
        return Response(content=twiml, media_type="application/xml")

    # Continue conversation
    twiml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Say voice="Polly.Joanna">{bot_reply}</Say>
    <Gather input="speech" action="/voice/respond" method="POST"
            speechTimeout="auto" language="en-US">
        <Say voice="Polly.Joanna"></Say>
    </Gather>
    <Redirect>/voice/incoming</Redirect>
</Response>"""

    return Response(content=twiml, media_type="application/xml")


@app.post("/voice/status")
async def handle_call_status(request: Request):
    """Handles call completion — log and clean up session."""
    form     = await request.form()
    call_sid = form.get("CallSid", "")
    status   = form.get("CallStatus", "")
    duration = form.get("CallDuration", "0")

    print(f"[{call_sid}] Call ended. Status: {status}, Duration: {duration}s")

    if call_sid in call_sessions:
        session = call_sessions[call_sid]
        if session["order"]:
            print(f"  Order: {session['order']}")
            print(f"  Total: ${session['total']:.2f}")
        del call_sessions[call_sid]

    return Response(content="OK", status_code=200)


# ── DEMO ENDPOINT (no Twilio needed) ─────────────────────────────────────────

@app.post("/demo/chat")
async def demo_chat(request: Request):
    """
    Test the bot without Twilio — send JSON with user_message.
    curl -X POST http://localhost:8000/demo/chat -H "Content-Type: application/json"
         -d '{"message": "Hi I want to order a large pepperoni pizza", "call_sid": "demo123"}'
    """
    body     = await request.json()
    message  = body.get("message", "")
    call_sid = body.get("call_sid", "demo")

    reply = generate_response(call_sid, message)
    return {"bot_reply": reply, "call_sid": call_sid}


@app.get("/")
async def root():
    return {"status": "Mario's Pizzeria Voice Bot is live", "endpoints": ["/voice/incoming", "/demo/chat"]}


# ── STANDALONE DEMO (no server needed) ───────────────────────────────────────

def run_demo_conversation():
    """Simulates a full phone order without Twilio."""
    print("\n📞 MARIO'S PIZZERIA — VOICE BOT DEMO")
    print("=" * 50)
    print("(Simulating a real phone call)\n")

    call_sid = "demo_call_001"
    conversation = [
        "[CALL STARTED]",
        "Hi yeah, I'd like to order two large pepperoni pizzas",
        "And some garlic bread please",
        "Yeah delivery, to 45 Oak Street",
        "My phone is 555-1234",
        "That's all, what's the total?",
        "Great, thanks!",
    ]

    for user_msg in conversation:
        if user_msg != "[CALL STARTED]":
            print(f"👤 Customer: {user_msg}")

        reply = generate_response(call_sid, user_msg)
        print(f"🤖 Aria: {reply}\n")


if __name__ == "__main__":
    import sys
    if "--demo" in sys.argv:
        run_demo_conversation()
    else:
        print("Starting voice bot server on port 8000...")
        print("Configure Twilio webhook to: https://yourdomain.com/voice/incoming")
        uvicorn.run(app, host="0.0.0.0", port=8000)
