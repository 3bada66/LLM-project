import streamlit as st
from src.models.classic import IntentClassifier
from src.models.bert import IntentClassifierBert


@st.cache_resource
def load_classic_model():
    clf = IntentClassifier()
    clf.load_model()
    return clf


@st.cache_resource
def load_bert_model():
    clf = IntentClassifierBert()
    clf.load_model()
    return clf

st.set_page_config(page_title="University Intent Detection", page_icon="🎓")

st.markdown(
    """
    <style>
    #MainMenu {display: none;}
    [data-testid="stToolbar"] {display: none;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("University Student Support — Intent Detection")

st.markdown("""
This application classifies student questions into predefined intent categories
using a machine learning model trained on university support queries.

### Supported intents
| Intent | Description |
|---|---|
| `ask_schedule` | Questions about class times and timetables |
| `ask_registration` | Questions about enrolling in courses |
| `ask_tuition` | Questions about fees and payment |
| `ask_deadline` | Questions about due dates and important dates |
| `ask_location` | Questions about campus locations |
| `ask_contact` | Questions about who to contact |
| `ask_gpa` | Questions about grades and GPA |
| `ask_courses` | Questions about available courses |
| `ask_accommodation` | Questions about student housing and dormitories |
| `greeting` | General greetings |
| `goodbye` | Farewells and closing messages |

### How to use
1. Type a student-style question in the input box below.
2. Click **Classify Intent** to see the predicted intent.
""")

EXAMPLES = [
    "What time does my calculus class start on Monday?",
    "How do I register for courses next semester?",
    "When is the tuition payment deadline?",
    "What is the last day to withdraw from a course?",
    "Where is the registrar's office located?",
    "How can I contact my academic advisor?",
    "What GPA do I need to maintain my scholarship?",
    "What courses are required for a computer science degree?",
    "How do I apply for on-campus housing?",
    "Hi, I need some help.",
    "Thanks for your help. Goodbye.",
]

st.markdown("#### Try an example")
selected_example = st.selectbox("Select an example question:", ["— choose one —"] + EXAMPLES)

user_input = st.text_input(
    "Or type your own question:",
    value=selected_example if selected_example != "— choose one —" else "",
    placeholder="e.g. How do I register for classes next semester?",
)

def confidence_label(score: float) -> str:
    if score >= 0.90:
        return "High"
    if score >= 0.70:
        return "Medium"
    return "Low"


if st.button("Classify Intent"):
    if not user_input.strip():
        st.warning("Please enter a question first.")
    else:
        with st.spinner("Classifying..."):
            classifier = load_classic_model()
            predicted_intent, classic_conf = classifier.predict_intent_with_confidence(user_input)

            bert_classifier = load_bert_model()
            bert_intent, bert_conf = bert_classifier.predict_intent_with_confidence(user_input)

        classic_conf_pct = f"{classic_conf * 100:.1f}%"
        bert_conf_pct = f"{bert_conf * 100:.1f}%"
        classic_conf_tag = confidence_label(classic_conf)
        bert_conf_tag = confidence_label(bert_conf)

        st.success(f"**Predicted Intent (Classic ML):** `{predicted_intent}` — confidence: {classic_conf_pct} ({classic_conf_tag})")
        st.info(f"**Predicted Intent (BERT):** `{bert_intent}` — confidence: {bert_conf_pct} ({bert_conf_tag})")

        if predicted_intent == bert_intent:
            st.markdown("✅ **Both models agree** on the predicted intent.")
        else:
            st.warning(f"⚠️ **Models disagree** — Classic: `{predicted_intent}` vs BERT: `{bert_intent}`. BERT is generally more reliable.")

        st.caption(
            "ℹ️ Confidence scores are **not directly comparable** across models. "
            "Classic ML uses Platt-scaled SVM posteriors (tends to be over-confident on seen phrases). "
            "BERT uses raw softmax over fine-tuned logits (tends to be more conservative on minority classes). "
            "Neither score is ECE-calibrated."
        )

        st.markdown("---")
        st.markdown("**Intent descriptions:**")
        descriptions = {
            "ask_schedule": "The student is asking about class times, timetables, or the academic calendar.",
            "ask_registration": "The student is asking about enrolling in or dropping courses.",
            "ask_tuition": "The student is asking about tuition fees, payment, or billing.",
            "ask_deadline": "The student is asking about an important date or submission deadline.",
            "ask_location": "The student is asking where something is on campus.",
            "ask_contact": "The student is asking for contact information or who to reach out to.",
            "ask_gpa": "The student is asking about grades, GPA calculation, or academic standing.",
            "ask_courses": "The student is asking about available courses, prerequisites, or requirements.",
            "ask_accommodation": "The student is asking about on-campus housing, dormitories, or residential life.",
            "greeting": "The student is starting a conversation.",
            "goodbye": "The student is ending the conversation.",
        }
        if predicted_intent in descriptions:
            st.write(descriptions[predicted_intent])
