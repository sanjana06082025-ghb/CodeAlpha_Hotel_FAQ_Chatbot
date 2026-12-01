
import streamlit as st
import nltk
import string
import re

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Hotel FAQ Chatbot",
    page_icon="🏨",
    layout="centered"
)


# ==========================================
# 2. DOWNLOAD NLTK RESOURCES
# ==========================================

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)


# ==========================================
# 3. HOTEL FAQ DATABASE
# ==========================================

faqs = [

    {
        "question": "What time is check-in?",
        "patterns": [
            "What time is check-in?",
            "What is the hotel check-in time?",
            "What is check in time?",
            "When can I check in?",
            "Can I check in anytime?",
            "Is check-in flexible?",
            "Can I check in at midnight?",
            "Can I arrive early?",
            "When can I enter my room?",
            "Tell me about check-in time",
            "What time can I get my room?",
            "When can I enter the hotel room?"
        ],
        "answer": "Our hotel offers flexible check-in, subject to room availability. Please contact reception to confirm your arrival time."
    },

    {
        "question": "What time is check-out?",
        "patterns": [
            "What time is check-out?",
            "What is the hotel check-out time?",
            "What is check out time?",
            "When can I check out?",
            "Can I check out anytime?",
            "Is check-out flexible?",
            "Can I leave early?",
            "Can I check out late?",
            "When should I leave my room?",
            "Tell me about check-out time",
            "What time should I leave?",
            "Can I leave the room later?"
        ],
        "answer": "We offer flexible check-out arrangements. Please contact reception to confirm your preferred departure time."
    },

    {
        "question": "Can I extend my room booking?",
        "patterns": [
            "Can I extend my booking?",
            "Can I extend my stay?",
            "I want to stay longer",
            "Can I stay a little longer?",
            "Can I stay one more day?",
            "I need one extra night",
            "Can I book one more night?",
            "I want to extend my room",
            "Can I add another day?",
            "I need additional nights",
            "Can I continue my stay?",
            "Is it possible to extend my reservation?",
            "I want to stay for more days",
            "Can I get an extension?",
            "Can I keep my room for another night?",
            "I need more time in my room",
            "Can you extend my hotel booking?",
            "One more night possible?",
            "I want extra time at the hotel"
        ],
        "answer": "Yes, you can request an extension of your stay. It depends on room availability and additional charges. Please contact our reception to confirm your extended booking."
    },

    {
        "question": "Can I modify my booking?",
        "patterns": [
            "Can I change my booking?",
            "I want to modify my reservation",
            "Can I change my booking dates?",
            "I need to change my reservation",
            "Can I reschedule my stay?",
            "Can I change my room booking?",
            "I entered the wrong dates",
            "Can I update my reservation?"
        ],
        "answer": "You can request changes to your reservation by contacting our reception. Changes are subject to availability and hotel policy."
    },

    {
        "question": "Is reception available 24/7?",
        "patterns": [
            "Is reception open 24 hours?",
            "Can I contact reception at night?",
            "Is the hotel open all day?",
            "Are you available 24/7?",
            "Can I get assistance anytime?",
            "Is someone available at reception?",
            "Is reception available at night?"
        ],
        "answer": "Yes! Our reception is available 24 hours a day, 7 days a week."
    },

    {
        "question": "Do you provide free Wi-Fi?",
        "patterns": [
            "Do you provide free Wi-Fi?",
            "Is internet available?",
            "Is Wi-Fi free?",
            "Can I access the internet?",
            "Do you have wireless internet?",
            "Can I use Wi-Fi?",
            "Is there internet in the room?"
        ],
        "answer": "Yes, free Wi-Fi is available for all guests."
    },

    {
        "question": "Is breakfast available?",
        "patterns": [
            "Is breakfast available?",
            "What time is breakfast?",
            "When do you serve breakfast?",
            "Do you provide morning food?",
            "What are the breakfast timings?",
            "Can I get breakfast?"
        ],
        "answer": "Yes, breakfast is available from 7:00 AM to 10:00 AM."
    },

    {
        "question": "What is the lunch timing?",
        "patterns": [
            "What is the lunch timing?",
            "When is lunch served?",
            "What time do you serve lunch?",
            "Is lunch available?",
            "What are the lunch timings?",
            "When can I have lunch?"
        ],
        "answer": "Lunch is available from 12:00 PM to 3:00 PM."
    },

    {
        "question": "What is the dinner timing?",
        "patterns": [
            "What is the dinner timing?",
            "When is dinner served?",
            "What time do you serve dinner?",
            "Is dinner available?",
            "What are the dinner timings?",
            "When can I have dinner?"
        ],
        "answer": "Dinner is available from 7:00 PM to 10:00 PM."
    },

    {
        "question": "Do you have parking facilities?",
        "patterns": [
            "Do you have parking facilities?",
            "Is parking available?",
            "Is parking free?",
            "Can I park my car?",
            "Do you provide vehicle parking?",
            "Where can I park?"
        ],
        "answer": "Yes, free parking is available for our guests."
    },

    {
        "question": "How can I book a room?",
        "patterns": [
            "How can I book a room?",
            "How do I make a reservation?",
            "Can I reserve a room?",
            "How can I book a hotel room?",
            "Where can I make a booking?",
            "I want to reserve a room"
        ],
        "answer": "You can book a room through our hotel website or by contacting our reception."
    },

    {
        "question": "Can I cancel my reservation?",
        "patterns": [
            "Can I cancel my reservation?",
            "How can I cancel my booking?",
            "Is cancellation allowed?",
            "Can I cancel my room booking?",
            "What is your cancellation policy?",
            "I don't want my booking anymore"
        ],
        "answer": "Yes, cancellations are allowed according to the hotel's cancellation policy. Please contact reception for details."
    },

    {
        "question": "Can I get a refund?",
        "patterns": [
            "Can I get a refund?",
            "Will I get my money back?",
            "Is my booking refundable?",
            "Do you provide refunds?",
            "What is your refund policy?"
        ],
        "answer": "Refunds are provided according to the hotel's cancellation and refund policy. Please contact reception for confirmation."
    },

    {
        "question": "Are pets allowed in the hotel?",
        "patterns": [
            "Are pets allowed?",
            "Can I bring my pet?",
            "Is the hotel pet friendly?",
            "Can I stay with my dog?",
            "Do you allow animals?"
        ],
        "answer": "Please contact our reception to check the hotel's pet policy."
    },

    {
        "question": "Do you have room service?",
        "patterns": [
            "Do you have room service?",
            "Can I order food to my room?",
            "Is room service available?",
            "Can I get food delivered to my room?"
        ],
        "answer": "Yes, room service is available for our guests."
    },

    {
        "question": "Where is the hotel located?",
        "patterns": [
            "Where is the hotel located?",
            "What is your hotel address?",
            "Where is your hotel?",
            "Are you located in Chennai?",
            "Which city is the hotel in?",
            "Tell me the hotel location"
        ],
        "answer": "Our hotel is located in Chennai, Tamil Nadu."
    },

    {
        "question": "Do you have air-conditioned rooms?",
        "patterns": [
            "Do you have air-conditioned rooms?",
            "Are AC rooms available?",
            "Do you provide AC rooms?",
            "Can I book an air-conditioned room?"
        ],
        "answer": "Yes, air-conditioned rooms are available."
    },

    {
        "question": "What is the price of a non-AC room?",
        "patterns": [
            "What is the price of a non-AC room?",
            "How much does a non-AC room cost?",
            "What is the non-AC room rate?",
            "How much for a normal room?",
            "Tell me the price of a non-AC room."
        ],
        "answer": "The price of a non-AC room is ₹1,000 per night."
    },

    {
        "question": "What is the price of an AC room?",
        "patterns": [
            "What is the price of an AC room?",
            "How much does an AC room cost?",
            "What is the AC room rate?",
            "How much for an air-conditioned room?",
            "Tell me the price of an AC room."
        ],
        "answer": "The price of an AC room is ₹1,800 per night."
    },

    {
        "question": "How can I contact the hotel?",
        "patterns": [
            "How can I contact the hotel?",
            "How do I contact reception?",
            "Can I speak to someone?",
            "How can I get assistance?",
            "Where can I ask for help?"
        ],
        "answer": "You can contact our reception for assistance. Our reception is available 24 hours a day."
    }

]


# ==========================================
# 4. DIRECT INTENT RECOGNITION
# ==========================================

# Recognize common ways customers express an intent.
# This helps prevent unrelated FAQ answers.

intent_rules = [

    {
        "name": "extension",
        "phrases": [
            "stay longer",
            "little longer",
            "one more day",
            "one more night",
            "extra night",
            "additional night",
            "additional nights",
            "extend my booking",
            "extend my stay",
            "extend my room",
            "extend the booking",
            "extend the reservation",
            "booking extension",
            "room extension",
            "another day",
            "another night",
            "more days",
            "more nights",
            "continue my stay",
            "prolong my stay",
            "keep my room longer"
        ]
    },

    {
        "name": "checkin",
        "phrases": [
            "check in",
            "checkin",
            "arrival time",
            "enter my room",
            "get my room"
        ]
    },

    {
        "name": "checkout",
        "phrases": [
            "check out",
            "checkout",
            "departure time",
            "leave my room",
            "leave the hotel"
        ]
    },

    {
        "name": "breakfast",
        "phrases": [
            "breakfast",
            "morning meal"
        ]
    },

    {
        "name": "lunch",
        "phrases": [
            "lunch",
            "afternoon meal"
        ]
    },

    {
        "name": "dinner",
        "phrases": [
            "dinner",
            "evening meal"
        ]
    },

    {
        "name": "wifi",
        "phrases": [
            "wifi",
            "wi fi",
            "internet",
            "wireless internet"
        ]
    },

    {
        "name": "parking",
        "phrases": [
            "parking",
            "park my car",
            "park my vehicle"
        ]
    },

    {
        "name": "location",
        "phrases": [
            "hotel location",
            "hotel address",
            "where is the hotel",
            "where is your hotel"
        ]
    },

    {
        "name": "refund",
        "phrases": [
            "refund",
            "money back",
            "get my money"
        ]
    },

    {
        "name": "cancellation",
        "phrases": [
            "cancel my booking",
            "cancel my reservation",
            "cancellation policy"
        ]
    },

    {
        "name": "reception",
        "phrases": [
            "reception",
            "front desk",
            "contact the hotel"
        ]
    },

    {
        "name": "roomservice",
        "phrases": [
            "room service",
            "food to my room",
            "food delivered to my room"
        ]
    },

    {
        "name": "pets",
        "phrases": [
            "pet",
            "pets",
            "dog",
            "cat"
        ]
    }

]


# ==========================================
# 5. INTENT ANSWERS
# ==========================================

intent_answers = {

    "extension": faqs[2]["answer"],
    "checkin": faqs[0]["answer"],
    "checkout": faqs[1]["answer"],
    "breakfast": faqs[6]["answer"],
    "lunch": faqs[7]["answer"],
    "dinner": faqs[8]["answer"],
    "wifi": faqs[5]["answer"],
    "parking": faqs[9]["answer"],
    "location": faqs[16]["answer"],
    "refund": faqs[13]["answer"],
    "cancellation": faqs[12]["answer"],
    "reception": faqs[4]["answer"],
    "roomservice": faqs[15]["answer"],
    "pets": faqs[14]["answer"]

}


# ==========================================
# 6. TEXT PREPROCESSING
# ==========================================

stop_words = set(stopwords.words("english"))

# Preserve important words
stop_words.discard("not")
stop_words.discard("no")
stop_words.discard("never")


def normalize_text(text):

    text = text.lower().strip()

    # Expand common informal English
    text = re.sub(r"\bwhats\b", "what is", text)
    text = re.sub(r"\bwheres\b", "where is", text)
    text = re.sub(r"\bim\b", "i am", text)
    text = re.sub(r"\bdont\b", "do not", text)
    text = re.sub(r"\bcant\b", "cannot", text)
    text = re.sub(r"\bwanna\b", "want to", text)
    text = re.sub(r"\bgonna\b", "going to", text)

    # Standardize hyphenated words
    text = text.replace("-", " ")

    # Remove punctuation
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    return text


def preprocess_text(text):

    text = normalize_text(text)

    words = word_tokenize(text)

    words = [
        word for word in words
        if word not in stop_words
    ]

    return " ".join(words)


# ==========================================
# 7. PREPARE FAQ MATCHING SYSTEM
# ==========================================

all_patterns = []
pattern_faq_indices = []

for index, faq in enumerate(faqs):

    for pattern in faq["patterns"]:

        all_patterns.append(
            preprocess_text(pattern)
        )

        pattern_faq_indices.append(index)


# Word-based matching
word_vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    sublinear_tf=True
)

word_vectors = word_vectorizer.fit_transform(
    all_patterns
)


# Character-based matching helps with
# small spelling differences and informal typing
char_vectorizer = TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(3, 5),
    sublinear_tf=True
)

char_vectors = char_vectorizer.fit_transform(
    [normalize_text(pattern) for pattern in all_patterns]
)


# ==========================================
# 8. DIRECT INTENT DETECTION
# ==========================================

def detect_intent(question):

    text = normalize_text(question)

    matched_intents = []

    for rule in intent_rules:

        for phrase in rule["phrases"]:

            # Match whole phrases rather than
            # accidentally matching inside other words
            pattern = r"\b" + re.escape(phrase) + r"\b"

            if re.search(pattern, text):

                matched_intents.append(rule["name"])
                break

    # If two or more unrelated intents are found,
    # avoid guessing
    if len(matched_intents) == 1:
        return matched_intents[0]

    return None


# ==========================================
# 9. CHATBOT RESPONSE SYSTEM
# ==========================================

def get_response(user_question):

    cleaned_question = preprocess_text(user_question)

    if not cleaned_question:
        return "Please enter a valid question."

    # First try direct intent recognition
    detected_intent = detect_intent(user_question)

    if detected_intent:

        return intent_answers[detected_intent]

    # Otherwise use TF-IDF matching
    user_word_vector = word_vectorizer.transform(
        [cleaned_question]
    )

    user_char_vector = char_vectorizer.transform(
        [normalize_text(user_question)]
    )

    word_scores = cosine_similarity(
        user_word_vector,
        word_vectors
    )[0]

    char_scores = cosine_similarity(
        user_char_vector,
        char_vectors
    )[0]

    # Combine word and character similarity
    combined_scores = (
        0.65 * word_scores +
        0.35 * char_scores
    )

    # Find the best score for each FAQ
    faq_scores = {}

    for pattern_index, score in enumerate(combined_scores):

        faq_index = pattern_faq_indices[pattern_index]

        if faq_index not in faq_scores:
            faq_scores[faq_index] = score

        else:
            faq_scores[faq_index] = max(
                faq_scores[faq_index],
                score
            )

    ranked_faqs = sorted(
        faq_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    best_faq_index, best_score = ranked_faqs[0]

    second_score = (
        ranked_faqs[1][1]
        if len(ranked_faqs) > 1
        else 0
    )

    # Reject weak or ambiguous matches
    if best_score < 0.40:

        return (
            "Sorry, I couldn't confidently understand your question. "
            "Please try rephrasing it or contact our reception "
            "for assistance."
        )

    if best_score - second_score < 0.06:

        return (
            "I'm not completely sure what you mean. "
            "Could you please rephrase your question or "
            "contact our reception for assistance?"
        )

    return faqs[best_faq_index]["answer"]


# ==========================================
# 10. STREAMLIT CHAT INTERFACE
# ==========================================

st.title("🏨 Hotel Management FAQ Chatbot")

st.write(
    "Welcome to our hotel! "
    "I'm your virtual assistant. "
    "Ask me anything about our hotel services."
)

st.divider()


# Sample questions
with st.expander("View Sample Questions"):

    for faq in faqs:
        st.write("• " + faq["question"])


# Initialize chat history
if "messages" not in st.session_state:

    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! Welcome to our hotel. "
                "How can I help you today?"
            )
        }
    ]


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Customer input
user_question = st.chat_input(
    "Ask your hotel-related question..."
)


if user_question:

    # Display customer message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_question
        }
    )

    with st.chat_message("user"):
        st.markdown(user_question)

    # Generate response
    response = get_response(user_question)

    # Save chatbot response
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response
        }
    )

    with st.chat_message("assistant"):
        st.markdown(response)


# Clear chat button
if st.button("🗑️ Clear Chat"):

    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! Welcome to our hotel. "
                "How can I help you today?"
            )
        }
    ]

    st.rerun()


st.divider()

st.caption(
    "Hotel Management FAQ Chatbot | "
    "Developed using Python, NLTK, Scikit-learn and Streamlit"
)
