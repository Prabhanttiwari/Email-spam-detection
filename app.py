import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="AI Spam Detector", layout="centered")

# --------------------------
# PROFESSIONAL DARK UI CSS
# --------------------------
st.markdown("""
<style>
/* Main background */
.stApp {
    background: linear-gradient(135deg, #0f172a, #020617);
    color: white;
    font-family: 'Segoe UI', sans-serif;
}

/* Glass card */
.glass-card {
    background: rgba(20, 20, 30, 0.6);
    backdrop-filter: blur(14px);
    padding: 30px;
    border-radius: 18px;
    border: 1px solid rgba(255,255,255,0.08);
    box-shadow: 0 0 25px rgba(0,255,255,0.08);
    text-align: center;
}

/* Headings */
h1, h2, h3, h4, label, p {
    color: white !important;
    text-align: center;
}

/* Text area */
textarea {
    background-color: #0f172a !important;
    color: white !important;
    border-radius: 12px !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
}

/* Button */
.stButton>button {
    background: linear-gradient(90deg, #00f5ff, #7a00ff);
    color: white;
    border-radius: 12px;
    padding: 0.7rem 2rem;
    border: none;
    font-weight: 600;
    font-size: 16px;
    transition: 0.3s;
}
.stButton>button:hover {
    transform: scale(1.05);
    box-shadow: 0 0 15px #00f5ff;
}

/* Accuracy badge */
.accuracy-box {
    background: rgba(0, 255, 255, 0.08);
    padding: 12px;
    border-radius: 12px;
    margin-top: 15px;
    border: 1px solid rgba(0,255,255,0.2);
}
</style>
""", unsafe_allow_html=True)

# --------------------------
# LOAD DATA
# --------------------------
df = pd.read_csv("spam.csv", sep='\t', names=["label", "message"])
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

X_train, X_test, y_train, y_test = train_test_split(
    df['message'], df['label'], test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = MultinomialNB()
model.fit(X_train_vec, y_train)

y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)


st.markdown("<div class='glass-card'>", unsafe_allow_html=True)

st.markdown("<h1>⚡ AI Spam Detector</h1>", unsafe_allow_html=True)
st.markdown("<h4>Naive Bayes Powered Smart Message Filter</h4>", unsafe_allow_html=True)


st.markdown(f"""
<div class="accuracy-box">
    <h3>Model Accuracy</h3>
    <h2>{accuracy*100:.2f}%</h2>
</div>
""", unsafe_allow_html=True)

st.write("")

user_input = st.text_area("Enter your message:")

if st.button("Analyze Message"):
    if user_input.strip() != "":
        msg_vec = vectorizer.transform([user_input])
        prediction = model.predict(msg_vec)[0]

        if prediction == 1:
            st.error("🚨 This is a SPAM message")
        else:
            st.success("✅ This is a NORMAL message")
    else:
        st.warning("Please enter a message.")

st.markdown("</div>", unsafe_allow_html=True)
