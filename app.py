import os
import joblib
import streamlit as st

# ۱. تنظیمات صفحه
st.set_page_config(
    page_title="تشخیص هوشمند اسپم پیامک",
    page_icon="🛡️",
    layout="centered",
)

# ۲. استایل اختصاصی (RTL + فونت وزیرمتن + طراحی کارتی)
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Vazirmatn', sans-serif;
            direction: rtl;
            text-align: right;
        }
        .block-container {
            direction: rtl;
            text-align: right;
            padding-top: 2rem;
        }
        textarea {
            direction: ltr !important;
            text-align: left !important;
            font-family: monospace, sans-serif !important;
            border-radius: 12px !important;
            border: 1.5px solid #cbd5e1 !important;
            padding: 12px !important;
        }
        /* هدر گرادیانت */
        .hero-box {
            background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
            padding: 2rem;
            border-radius: 18px;
            color: white;
            text-align: center;
            margin-bottom: 1.5rem;
            box-shadow: 0 10px 25px rgba(79, 70, 229, 0.25);
        }
        .hero-box h1 {
            margin: 0;
            font-size: 1.9rem;
            font-weight: 700;
            color: white;
        }
        .hero-box p {
            margin: 0.5rem 0 0 0;
            font-size: 0.98rem;
            opacity: 0.92;
        }
        /* کارت نتیجه */
        .result-card {
            padding: 1.4rem;
            border-radius: 14px;
            margin-top: 1rem;
            border: 1px solid transparent;
            box-shadow: 0 4px 14px rgba(0,0,0,0.06);
        }
        .spam-card {
            background-color: #fef2f2;
            border-color: #fca5a5;
            color: #991b1b;
        }
        .ham-card {
            background-color: #f0fdf4;
            border-color: #86efac;
            color: #166534;
        }
        .result-title {
            font-size: 1.25rem;
            font-weight: 700;
            margin-bottom: 0.4rem;
        }
        /* دکمه‌ها */
        .stButton > button {
            border-radius: 10px;
            font-weight: 600;
            transition: all 0.2s ease;
        }
        section[data-testid="stSidebar"] {
            direction: rtl;
            text-align: right;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ۳. بارگذاری مدل و وکتورایزر
@st.cache_resource
def load_artifacts():
    model_path = os.path.join("models", "mlp_spam_model.pkl")
    vectorizer_path = os.path.join("models", "tfidf_vectorizer.pkl")
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer

try:
    model, vectorizer = load_artifacts()
except Exception as e:
    st.error(f"خطا در بارگذاری مدل از پوشه models/: {e}")
    st.stop()

# ۴. مقداردهی حافظه موقت
if "sms_text" not in st.session_state:
    st.session_state.sms_text = ""
if "history" not in st.session_state:
    st.session_state.history = []

# ۵. سایدبار (اطلاعات پروژه و نمونه‌های سریع)
with st.sidebar:
    st.markdown("### ℹ️ درباره پروژه")
    st.write(
        "این سامانه با استفاده از **پردازش زبان طبیعی (NLP)**، "
        "تبدیل متن به بردار با **TF-IDF** و شبکه عصبی **MLP** "
        "پیامک‌های هرزنامه را از پیام‌های عادی تفکیک می‌کند."
    )
    st.divider()
    st.markdown("### 🧪 نمونه‌های آماده")
    if st.button("🚨 نمونه SPAM ۱ (جایزه)", use_container_width=True):
        st.session_state.sms_text = "URGENT! You have won a $1000 Walmart gift card. Call 0900123456 now to claim!"
    if st.button("🚨 نمونه SPAM ۲ (لینک مشکوک)", use_container_width=True):
        st.session_state.sms_text = "FREE entry into our weekly cash draw! Click http://win-cash.xyz now. Reply STOP to opt out."
    if st.button("✅ نمونه HAM ۱ (درسی)", use_container_width=True):
        st.session_state.sms_text = "Hey, can you send me the notes from today's lecture? Thanks!"
    if st.button("✅ نمونه HAM ۲ (روزمره)", use_container_width=True):
        st.session_state.sms_text = "Are we still meeting for coffee at 5 pm near the library?"
    st.divider()
    if st.button("🗑️ پاک کردن تاریخچه", use_container_width=True):
        st.session_state.history = []
        st.rerun()

# ۶. هدر اصلی
st.markdown(
    """
    <div class="hero-box">
        <h1>🛡️ سیستم تشخیص هوشمند اسپم پیامک</h1>
        <p>مبتنی بر الگوریتم شبکه عصبی چندلایه (MLP) و بردارسازی TF-IDF</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ۷. کادر ورودی پیامک
sms_text = st.text_area(
    "متن پیامک انگلیسی را وارد کنید یا از منوی کناری یک نمونه انتخاب نمایید:",
    key="sms_text",
    height=135,
    placeholder="Example: Congratulations! You won a free ticket. Call now...",
)

col_btn1, col_btn2 = st.columns([3, 1])
with col_btn1:
    predict_clicked = st.button("🔍 بررسی و تشخیص پیامک", type="primary", use_container_width=True)
with col_btn2:
    clear_clicked = st.button("پاک کردن متن", use_container_width=True)

if clear_clicked:
    st.session_state.sms_text = ""
    st.rerun()

# ۸. پردازش و نمایش نتیجه
if predict_clicked:
    if not sms_text.strip():
        st.warning("لطفاً ابتدا یک متن پیامک وارد کنید.")
    else:
        features = vectorizer.transform([sms_text])
        pred = model.predict(features)[0]
        is_spam = (pred == 1) or (str(pred).lower() == "spam")

        spam_prob, ham_prob = None, None
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(features)[0]
            classes = [str(c).lower() for c in model.classes_]
            if "1" in classes or "spam" in classes:
                spam_idx = classes.index("1") if "1" in classes else classes.index("spam")
                ham_idx = 1 - spam_idx
                spam_prob = float(probs[spam_idx])
                ham_prob = float(probs[ham_idx])
            else:
                spam_prob = float(probs[1])
                ham_prob = float(probs[0])

        confidence = (spam_prob if is_spam else ham_prob) * 100 if spam_prob is not None else None

        # نمایش کارت نتیجه
        if is_spam:
            st.markdown(
                f"""
                <div class="result-card spam-card">
                    <div class="result-title">🚨 نتیجه: SPAM (پیامک هرزنامه / تبلیغاتی)</div>
                    <div>این پیامک ویژگی‌های هرزنامه را دارد.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="result-card ham-card">
                    <div class="result-title">✅ نتیجه: HAM (پیامک عادی)</div>
                    <div>این پیامک سالم و عادی تشخیص داده شد.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # نمایش جزئیات احتمالات با نوار پیشرفت
        if spam_prob is not None:
            st.markdown("#### 📊 میزان اطمینان مدل:")
            c1, c2 = st.columns(2)
            with c1:
                st.metric("احتمال SPAM (هرزنامه)", f"{spam_prob * 100:.2f}%")
                st.progress(spam_prob)
            with c2:
                st.metric("احتمال HAM (عادی)", f"{ham_prob * 100:.2f}%")
                st.progress(ham_prob)

        # افزودن به تاریخچه
        st.session_state.history.insert(0, {
            "text": sms_text[:65] + ("..." if len(sms_text) > 65 else ""),
            "label": "🚨 SPAM" if is_spam else "✅ HAM",
            "conf": f"{confidence:.1f}%" if confidence is not None else "-",
        })

# ۹. نمایش تاریخچه بررسی‌ها
if st.session_state.history:
    st.divider()
    st.markdown("### 🕒 تاریخچه بررسی‌های اخیر")
    st.table(st.session_state.history[:5])