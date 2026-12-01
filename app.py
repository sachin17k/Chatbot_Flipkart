"""Chat interface for the support chatbot (educational prototype).

Uses the saved model (chatbot_model.pkl + vectorizer.pkl): nothing is retrained here.
Run:  streamlit run app.py
"""
import csv
import datetime
import html
import json
import os
import re
from urllib.parse import quote_plus

import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

CONFIDENCE_THRESHOLD = 0.30
FALLBACK_REPLY = "Sorry, I couldn't understand your query. Could you please rephrase it?"
WELCOME_MENU = (
    "Here is how I can help you right away:\n"
    "• 🔍 Find products — type 'search black tshirt' or 'search shoes under 1000'\n"
    "• 📦 Orders & Returns — track, cancel, return, or check refunds\n"
    "• 🛠️ Service & Warranty — repairs, installations, GST invoices\n"
    "• ⚡ Quick jumps — type 'orders', 'cart', 'wishlist', or 'login'\n\n"
    "Tap a quick option below or type your question!"
)
FLIPKART_SEARCH_URL = "https://www.flipkart.com/search?q="
FEEDBACK_LOG = "feedback_log.csv"

PAGE_SHORTCUTS = {
    "orders": ("My Orders", "https://www.flipkart.com/account/orders"),
    "my orders": ("My Orders", "https://www.flipkart.com/account/orders"),
    "cart": ("My Cart", "https://www.flipkart.com/viewcart"),
    "my cart": ("My Cart", "https://www.flipkart.com/viewcart"),
    "wishlist": ("My Wishlist", "https://www.flipkart.com/wishlist"),
    "login": ("Flipkart Login", "https://www.flipkart.com/account/login"),
}

# Quick-reply pills: label -> message that gets sent (None = prefill 'search ')
QUICK_REPLIES = {
    "📦 Track order": "Where is my package?",
    "❌ Cancel order": "Please cancel my order",
    "💰 Refund": "When will I get my money back?",
    "🔐 Login / Sign up": "How do I login or sign up?",
    "⭐ Feedback": "I want to give feedback",
    "🔍 Search": None,
}

# Friendly labels + sample queries for fallback suggestions
SUGGESTION_EXAMPLES = {
    "order_tracking": ("Track order", "Where is my package?"),
    "order_cancellation": ("Cancel order", "Please cancel my order"),
    "product_return": ("Return item", "I want to return a product"),
    "refund_status": ("Refund status", "When will I get my money back?"),
    "payment_failure": ("Payment issue", "My payment failed"),
    "login_signup": ("Login / Sign up", "How do I login or sign up?"),
    "service_and_repair": ("Service & repair", "Book a repair service"),
    "warranty_claim": ("Warranty claim", "How do I claim warranty?"),
    "damaged_product": ("Damaged item", "My package arrived broken"),
    "invoice_and_gst": ("GST / Invoice", "Download GST invoice"),
}

st.set_page_config(page_title="Flipkart Support Bot", page_icon="💬", layout="wide")

st.markdown("""
<style>
/* ---------- page ---------- */
#MainMenu, footer, header, [data-testid="stToolbar"], [data-testid="stSidebar"] {display: none !important;}
.stApp {background: radial-gradient(1200px 600px at 50% -10%, #153548 0%, #0b1620 55%, #060b10 100%);}
.block-container {padding: 0 !important; margin: 0 !important; max-width: 100% !important;}

/* ---------- bottom-left floating widget ---------- */
.st-key-card {
    position: fixed; left: 20px; bottom: 82px; width: 396px; max-width: calc(100vw - 40px); z-index: 999;
    background: #0b141a; border: 1px solid rgba(255,255,255,.10); border-radius: 22px;
    overflow: hidden; box-shadow: 0 24px 64px rgba(0,0,0,.65);
}
.st-key-card [data-testid="stVerticalBlock"] {gap: 0;}

/* ---------- floating launcher when minimized ---------- */
.st-key-launcher {position: fixed; left: 20px; bottom: 20px; z-index: 999;}
.st-key-launcher button {
    background: linear-gradient(135deg, #2874f0, #1652c2) !important; color: #ffffff !important;
    font-weight: 600 !important; border: 1px solid rgba(255,255,255,.15) !important;
    border-radius: 999px !important; padding: 11px 20px !important;
    box-shadow: 0 12px 32px rgba(40,116,240,.4) !important; transition: transform .15s, filter .15s !important;
}
.st-key-launcher button:hover {transform: translateY(-2px); filter: brightness(1.08);}

/* ---------- header ---------- */
.st-key-headerbar {
    background: linear-gradient(135deg, #162b3a, #101e29);
    border-bottom: 1px solid rgba(255,255,255,.07);
    padding: 10px 12px;
}
.st-key-headerbar [data-testid="stHorizontalBlock"] {align-items: center; gap: 6px;}
.wa-header-left {display: flex; align-items: center; gap: 10px;}
.wa-avatar {position: relative; width: 38px; height: 38px; border-radius: 50%; flex: none;
            background: linear-gradient(135deg, #2874f0, #12b886); display: flex; align-items: center;
            justify-content: center; font-size: 18px; box-shadow: 0 2px 8px rgba(0,0,0,.3);}
.wa-avatar::after {content: ""; position: absolute; right: 0; bottom: 0; width: 10px; height: 10px; border-radius: 50%;
                   background: #4ade80; border: 2px solid #132430; animation: pulse 2s infinite;}
.wa-name {color: #f3f6f8; font-size: 14.5px; font-weight: 600; line-height: 1.2;}
.wa-sub {color: #82b8d9; font-size: 11.5px;}
.st-key-headerbar button {
    background: rgba(255,255,255,.07) !important; color: #dbe7ef !important;
    border: 1px solid rgba(255,255,255,.10) !important; border-radius: 10px !important;
    width: 30px !important; height: 30px !important; min-height: 0 !important;
    padding: 0 !important; font-size: 14px !important; transition: background .15s !important;
}
.st-key-headerbar button:hover {background: rgba(255,255,255,.16) !important;}

/* ---------- chat area (newest message sits at the bottom) ---------- */
.wa-chat {display: flex; flex-direction: column-reverse; overflow-y: auto; padding: 12px 12px 6px 12px;
          height: 350px; min-height: 220px;
          background-color: #0b141a; background-image: radial-gradient(rgba(255,255,255,.035) 1px, transparent 1px);
          background-size: 18px 18px; scrollbar-width: thin; scrollbar-color: #273844 transparent;}
.wa-note {align-self: center; flex-shrink: 0; margin: 2px 0 10px 0; padding: 4px 11px; border-radius: 10px;
          background: rgba(26,39,49,.85); color: #879ca8; font-size: 11px; text-align: center;}
.wa-row {display: flex; align-items: flex-end; gap: 7px; margin: 4px 0; flex-shrink: 0;}
.wa-row.user {justify-content: flex-end;}
.wa-mini {width: 24px; height: 24px; border-radius: 50%; flex: none; font-size: 12px; display: flex;
          align-items: center; justify-content: center; background: linear-gradient(135deg, #2874f0, #12b886);}
.wa-slot {display: grid; max-width: 82%;}
.wa-slot > * {grid-area: 1 / 1;}
.wa-bubble {padding: 9px 12px 6px 12px; font-size: 13.8px; line-height: 1.42; color: #edf1f4; word-wrap: break-word;
            box-shadow: 0 2px 6px rgba(0,0,0,.28);}
.wa-bubble.bot {background: #1b2832; border: 1px solid rgba(255,255,255,.04); border-radius: 4px 16px 16px 16px;}
.wa-bubble.user {background: linear-gradient(135deg, #1d5fd6, #1449ad); border-radius: 16px 4px 16px 16px; max-width: 82%;}
.wa-search-btn {display: inline-block; margin-top: 7px; padding: 5px 11px; border-radius: 10px;
                background: #2874f0; color: #fff !important; text-decoration: none !important;
                font-size: 12px; font-weight: 600; transition: background .15s;}
.wa-search-btn:hover {background: #3b82f6;}
.wa-meta {display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-top: 4px;
          font-size: 10px; color: rgba(233,237,239,.5);}
.wa-tag {background: rgba(255,255,255,.06); padding: 1px 6px; border-radius: 6px; color: #82b8d9;}
.wa-tick {color: #7dd3fc; margin-left: 3px; letter-spacing: -2px;}

/* newest turn animates: your bubble pops in, the bot "types" for a moment and then replies */
.wa-row.fresh .wa-bubble.user {animation: pop .24s ease-out both;}
.wa-row.fresh .wa-bubble.bot {animation: pop .26s ease-out .5s both;}
.wa-typing {align-self: start; justify-self: start; display: flex; gap: 4px; padding: 11px 13px; border-radius: 4px 16px 16px 16px;
            background: #1b2832; animation: gone .01s linear .5s forwards;}
.wa-typing i {width: 6px; height: 6px; border-radius: 50%; background: #8696a0; animation: bounce 1s infinite;}
.wa-typing i:nth-child(2) {animation-delay: .15s;} .wa-typing i:nth-child(3) {animation-delay: .3s;}
.wa-row:not(.fresh) .wa-typing {display: none;}
@keyframes pop {from {opacity: 0; transform: translateY(6px) scale(.98);} to {opacity: 1; transform: none;}}
@keyframes gone {to {opacity: 0; visibility: hidden;}}
@keyframes bounce {0%, 60%, 100% {transform: none;} 30% {transform: translateY(-4px);}}
@keyframes pulse {0%, 100% {box-shadow: 0 0 0 0 rgba(74,222,128,.55);} 50% {box-shadow: 0 0 0 5px rgba(74,222,128,0);}}

/* ---------- feedback & suggestion strip ---------- */
.st-key-ratebar {padding: 4px 12px 2px 12px; background: #0b141a; border-top: 1px solid rgba(255,255,255,.04);}
.st-key-ratebar [data-testid="stHorizontalBlock"] {align-items: center; gap: 6px;}
.st-key-ratebar p {margin: 0; font-size: 11.5px; color: #879ca8;}
.st-key-ratebar button {
    background: #142029 !important; color: #dbe7ef !important; border: 1px solid #243744 !important;
    border-radius: 10px !important; font-size: 12px !important; padding: 2px 8px !important; min-height: 0 !important;
}
.st-key-ratebar button:hover {border-color: #2874f0 !important; background: #1a2c3a !important;}

/* ---------- quick-reply pills ---------- */
.st-key-quickbar {padding: 7px 10px 10px 10px; background: #0b141a; border-top: 1px solid rgba(255,255,255,.04);}
.st-key-quickbar [data-testid="stButtonGroup"] {gap: 5px; flex-wrap: wrap;}
.st-key-quickbar button {background: #132029 !important; color: #c7d9e5 !important; border: 1px solid #243846 !important;
                      border-radius: 14px !important; font-size: 11.5px !important; padding: 4px 9px !important;
                      min-height: 0 !important; transition: all .15s;}
.st-key-quickbar button:hover {background: #1a2e3d !important; border-color: #2874f0 !important; transform: translateY(-1px);}
.st-key-quickbar button p {color: #c7d9e5 !important; font-size: 11.5px !important;}

/* ---------- message box (pinned at the bottom-left) ---------- */
[data-testid="stBottom"], [data-testid="stBottom"] > div {background: transparent !important; pointer-events: none;}
[data-testid="stBottomBlockContainer"] {
    position: fixed !important; left: 20px !important; bottom: 16px !important;
    width: 396px !important; max-width: calc(100vw - 40px) !important;
    padding: 0 !important; margin: 0 !important; pointer-events: auto;
}
[data-testid="stChatInput"] {background: #132029 !important; border: 1px solid #243846 !important; border-radius: 26px !important;
                             box-shadow: 0 8px 24px rgba(0,0,0,.4);}
[data-testid="stChatInput"]:focus-within {border-color: #2874f0 !important; box-shadow: 0 0 0 3px rgba(40,116,240,.22);}
[data-testid="stChatInput"] > div, [data-testid="stChatInput"] div {background-color: transparent !important;}
[data-testid="stChatInput"] > div {border: none !important; box-shadow: none !important; border-radius: 26px !important;}
[data-testid="stChatInput"] textarea {color: #edf1f4 !important; background: transparent !important; font-size: 13.8px !important;}
[data-testid="stChatInput"] textarea::placeholder {color: #798f9c !important;}
[data-testid="stChatInputSubmitButton"] {background: #2874f0 !important; color: #fff !important; border-radius: 50% !important;}
[data-testid="stChatInputSubmitButton"]:hover {background: #3b82f6 !important;}

@media (max-width: 480px) {
    .st-key-card, [data-testid="stBottomBlockContainer"] {left: 10px !important; width: calc(100vw - 20px) !important;}
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_assets():
    model = joblib.load("chatbot_model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    df = pd.read_csv("flipkart_chatbot.csv")
    responses = df.drop_duplicates("intent").set_index("intent")["response"].to_dict()
    return model, vectorizer, responses


def build_search_url(raw_query):
    """Parse optional 'under/below <price>' filter and return (display_label, url)."""
    match = re.match(r"^(.*?)\s+(?:under|below)\s+(?:rs\.?|₹)?\s*(\d+)\s*$", raw_query, re.IGNORECASE)
    if match and match.group(1).strip():
        item, max_price = match.group(1).strip(), match.group(2)
        url = (
            f"{FLIPKART_SEARCH_URL}{quote_plus(item)}"
            f"&p%5B%5D=facets.price_range.from%3DMin&p%5B%5D=facets.price_range.to%3D{max_price}"
        )
        return f"{item} (under ₹{max_price})", url
    return raw_query, f"{FLIPKART_SEARCH_URL}{quote_plus(raw_query)}"


def parse_search_command(message):
    """Return (label, flipkart_url) if message starts with 'search', else (None, None)."""
    stripped = message.strip()
    lower = stripped.lower()
    if lower == "search":
        return "", None
    if lower.startswith("search "):
        query = stripped[7:].strip()
        if not query:
            return "", None
        return build_search_url(query)
    return None, None


def get_bot_reply(message):
    """Return (reply_text, target_url, meta_tag, suggestions)."""
    lower = message.strip().lower()
    if lower in PAGE_SHORTCUTS:
        label, url = PAGE_SHORTCUTS[lower]
        return f"Opening {label} on Flipkart...", url, "shortcut", []

    label, search_url = parse_search_command(message)
    if label is not None:
        if not search_url:
            return "Please type what you want to search, e.g. 'search black tshirt' or 'search shoes under 1000'.", None, "search", []
        return f"Redirecting to Flipkart search for '{label}'...", search_url, "search", []

    model, vectorizer, responses = load_assets()
    features = vectorizer.transform([message])
    probabilities = model.predict_proba(features)[0]
    best = probabilities.argmax()
    conf = float(probabilities[best])

    # Fallback handling only; the intent itself always comes from the ML model
    if features.nnz == 0 or conf < CONFIDENCE_THRESHOLD:
        top_indices = probabilities.argsort()[-3:][::-1]
        suggestions = [
            SUGGESTION_EXAMPLES[model.classes_[idx]]
            for idx in top_indices
            if model.classes_[idx] in SUGGESTION_EXAMPLES
        ][:2]
        return FALLBACK_REPLY, None, None, suggestions

    intent = str(model.classes_[best])
    return responses[intent], None, f"{intent} · {conf:.0%}", []


def log_feedback(user_msg, bot_reply, rating):
    """Append thumbs-up/down feedback to feedback_log.csv."""
    exists = os.path.exists(FEEDBACK_LOG)
    with open(FEEDBACK_LOG, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(["timestamp", "user_message", "bot_reply", "rating"])
        writer.writerow([datetime.datetime.now().isoformat(timespec="seconds"), user_msg, bot_reply, rating])


def now():
    return datetime.datetime.now().strftime("%H:%M")


def send(message):
    st.session_state.messages.append(("user", message, now(), None, None))
    reply, target_url, meta, suggestions = get_bot_reply(message)
    st.session_state.messages.append(("bot", reply, now(), target_url, meta))
    st.session_state.suggestions = suggestions
    st.session_state.rated_turn = False
    if target_url:
        st.session_state.pending_redirect = target_url


def on_pick():
    """A quick-reply pill was tapped: send it (or prefill 'search '), then clear selection."""
    label = st.session_state.get("quick")
    if label:
        msg = QUICK_REPLIES[label]
        if msg is None:
            st.session_state.prefill_search = True
        else:
            send(msg)
        st.session_state.quick = None


def bubble_html(role, text, time, fresh, search_url=None, meta=None):
    safe_text = html.escape(text).replace("\n", "<br>")
    link_html = ""
    if search_url:
        safe_url = html.escape(search_url, quote=True)
        link_html = f'<br><a class="wa-search-btn" href="{safe_url}" target="_blank" rel="noopener noreferrer">↗ Open on Flipkart</a>'
    tag_html = "<span></span>"
    tick = '<span class="wa-tick">✓✓</span>' if role == "user" else ""
    inner = (
        f'<div class="wa-bubble {role}">{safe_text}{link_html}'
        f'<div class="wa-meta">{tag_html}<span>{time}{tick}</span></div></div>'
    )
    if role == "bot":
        inner = f'<div class="wa-mini">🛍️</div><div class="wa-slot"><div class="wa-typing"><i></i><i></i><i></i></div>{inner}</div>'
    return f'<div class="wa-row {role}{" fresh" if fresh else ""}">{inner}</div>'


def time_greeting():
    """Return a time-of-day greeting based on the current local hour."""
    hour = datetime.datetime.now().hour
    if hour < 12:
        return "Good morning! ☀️"
    if hour < 17:
        return "Good afternoon! 👋"
    return "Good evening! 🌙"


def initial_messages():
    """Return the two-bubble proactive welcome sequence."""
    ts = now()
    return [
        ("bot", f"{time_greeting()} Welcome to Flipkart Support.", ts, None, None),
        ("bot", WELCOME_MENU, ts, None, None),
    ]


if "messages" not in st.session_state:
    st.session_state.messages = initial_messages()
if "chat_open" not in st.session_state:
    st.session_state.chat_open = True
if "pending_redirect" not in st.session_state:
    st.session_state.pending_redirect = None
if "prefill_search" not in st.session_state:
    st.session_state.prefill_search = False
if "suggestions" not in st.session_state:
    st.session_state.suggestions = []
if "rated_turn" not in st.session_state:
    st.session_state.rated_turn = False

if st.session_state.chat_open:
    typed = st.chat_input("Type a message, 'search ...' or 'orders'")
    if typed and typed.strip():
        send(typed.strip())

    if st.session_state.pending_redirect:
        redirect_url = st.session_state.pending_redirect
        st.session_state.pending_redirect = None
        components.html(f"<script>window.open({json.dumps(redirect_url)}, '_blank');</script>", height=0)

    if st.session_state.prefill_search:
        st.session_state.prefill_search = False
        components.html(
            """<script>
            setTimeout(() => {
                const ta = window.parent.document.querySelector('[data-testid="stChatInput"] textarea');
                if (ta) {
                    const setter = Object.getOwnPropertyDescriptor(
                        window.parent.HTMLTextAreaElement.prototype, 'value'
                    ).set;
                    setter.call(ta, 'search ');
                    ta.dispatchEvent(new Event('input', { bubbles: true }));
                    ta.focus();
                    ta.setSelectionRange(7, 7);
                }
            }, 50);
            </script>""",
            height=0,
        )

    with st.container(key="card"):
        with st.container(key="headerbar"):
            col_info, col_clear, col_min = st.columns([7, 1.2, 1.2])
            with col_info:
                st.markdown(
                    '<div class="wa-header-left"><div class="wa-avatar">🛍️</div>'
                    '<div><div class="wa-name">Flipkart Support Bot</div>'
                    '<div class="wa-sub">online · replies instantly</div></div></div>',
                    unsafe_allow_html=True,
                )
            with col_clear:
                if st.button("↺", key="clear_chat", help="Clear chat"):
                    st.session_state.messages = initial_messages()
                    st.session_state.suggestions = []
                    st.session_state.rated_turn = False
                    st.rerun()
            with col_min:
                if st.button("—", key="minimize_chat", help="Minimize chat"):
                    st.session_state.chat_open = False
                    st.rerun()

        msgs = list(reversed(st.session_state.messages))
        rows = "".join(
            bubble_html(r, t, tm, fresh=(i < 2), search_url=u, meta=m)
            for i, (r, t, tm, u, m) in enumerate(msgs)
        )
        note = '<div class="wa-note">Ask about orders, returns, or search products</div>'
        st.markdown(f'<div class="wa-chat">{rows}{note}</div>', unsafe_allow_html=True)

        if len(st.session_state.messages) >= 4 and st.session_state.messages[-2][0] == "user":
            with st.container(key="ratebar"):
                last_user = st.session_state.messages[-2][1]
                last_bot = st.session_state.messages[-1][1]
                if st.session_state.suggestions:
                    s_cols = st.columns([1.6] + [1.2] * len(st.session_state.suggestions))
                    s_cols[0].markdown("<p>Did you mean:</p>", unsafe_allow_html=True)
                    for idx, (s_label, s_query) in enumerate(st.session_state.suggestions):
                        if s_cols[idx + 1].button(s_label, key=f"sug_{idx}"):
                            send(s_query)
                            st.rerun()
                elif not st.session_state.rated_turn:
                    r_label, r_up, r_down = st.columns([6, 1.2, 1.2])
                    r_label.markdown("<p>Was this helpful?</p>", unsafe_allow_html=True)
                    if r_up.button("👍", key="rate_up"):
                        log_feedback(last_user, last_bot, "helpful")
                        st.session_state.rated_turn = True
                        st.rerun()
                    if r_down.button("👎", key="rate_down"):
                        log_feedback(last_user, last_bot, "not_helpful")
                        st.session_state.rated_turn = True
                        st.rerun()
                else:
                    st.markdown("<p>Thanks for your feedback!</p>", unsafe_allow_html=True)

        with st.container(key="quickbar"):
            st.pills("Quick replies", list(QUICK_REPLIES), key="quick", selection_mode="single",
                     label_visibility="collapsed", on_change=on_pick)
else:
    with st.container(key="launcher"):
        if st.button("💬 Flipkart Support", key="open_chat"):
            st.session_state.chat_open = True
            st.rerun()
