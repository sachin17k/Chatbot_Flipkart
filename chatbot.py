"""Interactive Flipkart-style support chatbot (educational prototype).

Loads the model saved by flipkart_chatbot.ipynb, so NO retraining happens here.
Run:  python chatbot.py      (type 'exit' to quit)
"""
import re
from urllib.parse import quote_plus

import joblib
import pandas as pd

CONFIDENCE_THRESHOLD = 0.30
FALLBACK_REPLY = "Sorry, I couldn't understand your query. Could you please rephrase it?"
FLIPKART_SEARCH_URL = "https://www.flipkart.com/search?q="
PAGE_SHORTCUTS = {
    "orders": ("My Orders", "https://www.flipkart.com/account/orders"),
    "my orders": ("My Orders", "https://www.flipkart.com/account/orders"),
    "cart": ("My Cart", "https://www.flipkart.com/viewcart"),
    "my cart": ("My Cart", "https://www.flipkart.com/viewcart"),
    "wishlist": ("My Wishlist", "https://www.flipkart.com/wishlist"),
    "login": ("Flipkart Login", "https://www.flipkart.com/account/login"),
}

model = joblib.load("chatbot_model.pkl")          # trained ML model
vectorizer = joblib.load("vectorizer.pkl")        # fitted TF-IDF vectorizer (same vocabulary as training)
df = pd.read_csv("flipkart_chatbot.csv")
responses = df.drop_duplicates("intent").set_index("intent")["response"].to_dict()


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


def get_bot_reply(message):
    """Return (reply, intent, confidence). Intent is 'search'/'shortcut' or ML intent."""
    stripped = message.strip()
    lower = stripped.lower()
    if lower in PAGE_SHORTCUTS:
        label, url = PAGE_SHORTCUTS[lower]
        return f"Opening {label}: {url}", "shortcut", 1.0
    if lower == "search":
        return "Please type what you want to search, e.g. 'search black tshirt' or 'search shoes under 1000'.", "search", 1.0
    if lower.startswith("search "):
        query = stripped[7:].strip()
        if not query:
            return "Please type what you want to search, e.g. 'search black tshirt' or 'search shoes under 1000'.", "search", 1.0
        label, url = build_search_url(query)
        return f"Searching Flipkart for '{label}': {url}", "search", 1.0

    features = vectorizer.transform([message])            # text -> numbers
    probabilities = model.predict_proba(features)[0]      # probability for every intent
    best = probabilities.argmax()
    intent, confidence = model.classes_[best], float(probabilities[best])
    # Conditions below are fallback handling only; the intent comes from the ML model
    if features.nnz == 0 or confidence < CONFIDENCE_THRESHOLD:
        return FALLBACK_REPLY, None, confidence
    return responses[intent], intent, confidence


def main():
    print("Bot: Welcome to Flipkart Customer Support! How can I help you?")
    while True:
        try:
            message = input("Customer: ").strip()
        except EOFError:
            break
        if message.lower() == "exit":
            break
        if not message:
            print("Bot: Please type your question.")
            continue
        reply, intent, confidence = get_bot_reply(message)
        print(f"Predicted intent: {intent} (confidence: {confidence:.2f})")
        print(f"Bot: {reply}")
    print("Bot: Thank you for visiting. Have a great day!")


if __name__ == "__main__":
    main()
