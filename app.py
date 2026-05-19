import os
import time
import cv2
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from utils.emotion_detector import EmotionDetector
from utils.logger import EmotionLogger

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Emotion Recognition AI",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM CSS — modern UI
# ============================================================
st.markdown("""
<style>
    /* Hide Streamlit defaults */
    #MainMenu, footer, header {visibility: hidden;}
    .block-container {padding-top: 1.5rem; padding-bottom: 1rem; max-width: 1400px;}

    /* App background */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    }

    /* Main hero header */
    .hero {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.8rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    .hero h1 {
        color: white !important;
        margin: 0 !important;
        font-size: 2.2rem !important;
        font-weight: 700 !important;
    }
    .hero p {
        color: rgba(255,255,255,0.85) !important;
        margin: 0.4rem 0 0 0 !important;
        font-size: 1rem !important;
    }

    /* Metric cards */
    .metric-card {
        background: rgba(255,255,255,0.08);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255,255,255,0.15);
        border-radius: 14px;
        padding: 1.2rem;
        text-align: center;
        transition: all 0.3s ease;
    }
    .metric-card:hover {
        transform: translateY(-4px);
        background: rgba(255,255,255,0.12);
        border-color: rgba(255,255,255,0.3);
    }
    .metric-card .label {
        color: rgba(255,255,255,0.6);
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin: 0;
    }
    .metric-card .value {
        color: white;
        font-size: 1.9rem;
        font-weight: 700;
        margin: 0.4rem 0 0 0;
    }
    .metric-card .emoji {
        font-size: 2.5rem;
        margin-bottom: 0.3rem;
    }

    /* Emotion chip */
    .emotion-chip {
        display: inline-block;
        padding: 0.4rem 1rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.9rem;
        margin: 0.2rem;
    }

    /* Section headers */
    .section-title {
        color: white;
        font-size: 1.3rem;
        font-weight: 600;
        margin: 1.5rem 0 1rem 0;
        padding-left: 0.8rem;
        border-left: 4px solid #667eea;
    }

    /* Streamlit widgets dark-mode polish */
    .stRadio > label, .stCheckbox > label {color: white !important;}
    .stMarkdown, p, label {color: rgba(255,255,255,0.9);}
    h1, h2, h3, h4 {color: white !important;}

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: rgba(15,12,41,0.95) !important;
        backdrop-filter: blur(10px);
    }
    [data-testid="stSidebar"] * {color: white !important;}

    /* Buttons */
    .stButton button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 1.5rem;
        font-weight: 600;
        transition: all 0.3s;
    }
    .stButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102,126,234,0.4);
    }

    /* Status pill */
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 5px 14px;
        background: rgba(0,255,136,0.15);
        border: 1px solid rgba(0,255,136,0.4);
        border-radius: 20px;
        color: #00ff88;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .status-pill .dot {
        width: 8px; height: 8px; border-radius: 50%;
        background: #00ff88;
        animation: pulse 1.5s infinite;
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.5; transform: scale(1.2); }
    }

    /* Dataframe */
    .stDataFrame {
        background: rgba(255,255,255,0.05);
        border-radius: 10px;
    }

    /* Info / warning boxes */
    .stAlert {
        background: rgba(255,255,255,0.08) !important;
        border-radius: 10px !important;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# CONSTANTS — emotion → emoji + color
# ============================================================
EMOTION_EMOJI = {
    'happy': '😀', 'sad': '😢', 'angry': '😠', 'surprise': '😮',
    'fear': '😨', 'disgust': '🤢', 'neutral': '😐'
}
EMOTION_BG = {
    'happy': '#22c55e', 'sad': '#3b82f6', 'angry': '#ef4444',
    'surprise': '#f59e0b', 'fear': '#a855f7', 'disgust': '#14b8a6',
    'neutral': '#6b7280'
}

# ============================================================
# SESSION STATE
# ============================================================
if 'detector' not in st.session_state:
    st.session_state.detector = EmotionDetector()
    st.session_state.logger = EmotionLogger()
    st.session_state.session_logs = []

# ============================================================
# HERO HEADER
# ============================================================
st.markdown("""
<div class="hero">
  <div style="display: flex; justify-content: space-between; align-items: center;">
    <div>
      <h1>🎭 Facial Emotion Recognition AI</h1>
      <p>Real-time deep learning · 7 emotion classes · Powered by DeepFace + OpenCV</p>
    </div>
    <div class="status-pill"><div class="dot"></div>SYSTEM ONLINE</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("### ⚙️ Control Panel")
    st.markdown("---")
    mode = st.radio("**Navigation**",
                    ["🎥 Live Detection", "📊 Analytics", "🖼️ Gallery", "ℹ️ About"],
                    label_visibility="collapsed")
    st.markdown("---")
    st.markdown("### 🔧 Settings")
    log_live = st.checkbox("📝 Auto-log detections", value=True)
    show_fps = st.checkbox("⚡ Show FPS overlay", value=True)
    process_every = st.slider("Processing speed", 1, 6, 3,
                              help="Lower = more responsive, Higher = less CPU")
    st.markdown("---")
    st.markdown("### 🎯 Detected Emotions")
    for em, em_color in EMOTION_BG.items():
        st.markdown(f"""
        <div class="emotion-chip" style="background: {em_color}30; color: {em_color}; border: 1px solid {em_color};">
        {EMOTION_EMOJI[em]} {em.title()}
        </div>
        """, unsafe_allow_html=True)

# ============================================================
# MODE 1 — LIVE DETECTION
# ============================================================
if mode == "🎥 Live Detection":
    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown('<div class="section-title">📹 Live Camera Feed</div>',
                    unsafe_allow_html=True)
        run = st.checkbox("▶️ **Start Webcam**", value=False)
        FRAME_WINDOW = st.image([], use_container_width=True)

    with col2:
        st.markdown('<div class="section-title">📊 Real-Time Stats</div>',
                    unsafe_allow_html=True)
        stat_emotion = st.empty()
        stat_conf = st.empty()
        stat_faces = st.empty()
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("📸 Capture Screenshot", use_container_width=True):
            st.session_state.take_shot = True

    # Distribution row
    st.markdown('<div class="section-title">🎯 Live Emotion Distribution</div>',
                unsafe_allow_html=True)
    dist_placeholder = st.empty()

    if run:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        frame_count = 0
        last_results = []

        while run:
            ret, frame = cap.read()
            if not ret:
                st.error("⚠️ Cannot access webcam")
                break
            frame = cv2.flip(frame, 1)

            if frame_count % 5 == 0:
                frame, last_results = st.session_state.detector.process_frame(frame)
                if log_live:
                    for r in last_results:
                        st.session_state.logger.log(r['emotion'], r['confidence'])
                        st.session_state.session_logs.append(r['emotion'])

            # Stats panel
            if last_results:
                top = last_results[0]
                em = top['emotion']
                emoji = EMOTION_EMOJI.get(em, '🎭')
                color = EMOTION_BG.get(em, '#667eea')
                stat_emotion.markdown(f"""
                <div class="metric-card" style="border-color:{color}80;">
                    <div class="emoji">{emoji}</div>
                    <p class="label">Top Emotion</p>
                    <p class="value" style="color:{color};">{em.upper()}</p>
                </div>
                """, unsafe_allow_html=True)
                stat_conf.markdown(f"""
                <div class="metric-card">
                    <p class="label">Confidence</p>
                    <p class="value">{top['confidence']:.1f}%</p>
                </div>
                """, unsafe_allow_html=True)
                stat_faces.markdown(f"""
                <div class="metric-card">
                    <p class="label">Faces Detected</p>
                    <p class="value">{len(last_results)}</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                stat_emotion.markdown("""
                <div class="metric-card">
                    <div class="emoji">👤</div>
                    <p class="label">Top Emotion</p>
                    <p class="value" style="color:#888;">—</p>
                </div>
                """, unsafe_allow_html=True)
                stat_conf.markdown("""
                <div class="metric-card">
                    <p class="label">Confidence</p><p class="value">—</p>
                </div>
                """, unsafe_allow_html=True)
                stat_faces.markdown("""
                <div class="metric-card">
                    <p class="label">Faces Detected</p><p class="value">0</p>
                </div>
                """, unsafe_allow_html=True)

            # Live distribution chips
            if st.session_state.session_logs:
                counts = pd.Series(st.session_state.session_logs).value_counts()
                total = int(counts.sum())
                chips_html = '<div style="display:flex;gap:8px;flex-wrap:wrap;">'
                for em in EMOTION_EMOJI:
                    n = int(counts.get(em, 0))
                    pct = (n / total * 100) if total else 0
                    color = EMOTION_BG[em]
                    emoji = EMOTION_EMOJI[em]
                    chips_html += (
                        f'<div style="flex:1;min-width:100px;background:{color}25;'
                        f'border:1px solid {color};border-radius:12px;padding:10px;text-align:center;">'
                        f'<div style="font-size:1.5rem;">{emoji}</div>'
                        f'<div style="color:{color};font-weight:700;font-size:1.1rem;">{n}</div>'
                        f'<div style="color:rgba(255,255,255,0.6);font-size:0.75rem;">{pct:.0f}%</div>'
                        f'</div>'
                    )
                chips_html += '</div>'
                dist_placeholder.markdown(chips_html, unsafe_allow_html=True)

            # FPS overlay
            if show_fps:
                cv2.putText(frame, f"LIVE | {len(last_results)} face(s)",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 136), 2)

            # Screenshot
            if st.session_state.get('take_shot') and last_results:
                path = st.session_state.logger.save_screenshot(
                    frame, last_results[0]['emotion'])
                st.toast(f"✅ Saved: {path}", icon="📸")
                st.session_state.take_shot = False

            FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frame_count += 1
            time.sleep(0.01)

        cap.release()
    else:
        st.info("👆 Toggle **Start Webcam** above to begin emotion detection")

# ============================================================
# MODE 2 — ANALYTICS
# ============================================================
elif mode == "📊 Analytics":
    st.markdown('<div class="section-title">📈 Emotion Analytics Dashboard</div>',
                unsafe_allow_html=True)

    log_path = 'logs/emotions.csv'
    if not os.path.exists(log_path):
        st.info("📭 No logs available yet. Start the live webcam with auto-log enabled.")
    else:
        df = pd.read_csv(log_path)
        if df.empty:
            st.info("📭 Log file is empty.")
        else:
            # Top metrics row
            cols = st.columns(4)
            metrics = [
                ("Total Records", f"{len(df):,}", "📊"),
                ("Most Common", f"{EMOTION_EMOJI.get(df['emotion'].mode()[0],'')} {df['emotion'].mode()[0].title()}", "🎯"),
                ("Avg Confidence", f"{df['confidence'].mean():.1f}%", "💯"),
                ("Unique Emotions", f"{df['emotion'].nunique()}/7", "🎭"),
            ]
            for c, (label, value, emoji) in zip(cols, metrics):
                c.markdown(f"""
                <div class="metric-card">
                    <div class="emoji">{emoji}</div>
                    <p class="label">{label}</p>
                    <p class="value" style="font-size:1.4rem;">{value}</p>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            c1, c2 = st.columns(2)

            # Bar chart
            with c1:
                st.markdown('<div class="section-title">📊 Frequency Distribution</div>',
                            unsafe_allow_html=True)
                counts = df['emotion'].value_counts()
                colors_bar = [EMOTION_BG.get(e, '#667eea') for e in counts.index]
                fig, ax = plt.subplots(figsize=(8, 5), facecolor='#1e1e2e')
                ax.set_facecolor('#1e1e2e')
                bars = ax.bar(counts.index, counts.values, color=colors_bar,
                              edgecolor='white', linewidth=1.5)
                for bar in bars:
                    h = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width() / 2., h + 0.5,
                            f'{int(h)}', ha='center', color='white',
                            fontweight='bold', fontsize=11)
                ax.set_xlabel('Emotion', color='white', fontsize=11)
                ax.set_ylabel('Count', color='white', fontsize=11)
                ax.tick_params(colors='white')
                for spine in ax.spines.values():
                    spine.set_color('#444')
                plt.xticks(rotation=0)
                st.pyplot(fig)

            # Pie chart
            with c2:
                st.markdown('<div class="section-title">🥧 Emotion Share</div>',
                            unsafe_allow_html=True)
                fig2, ax2 = plt.subplots(figsize=(6, 5), facecolor='#1e1e2e')
                colors_pie = [EMOTION_BG.get(e, '#667eea') for e in counts.index]
                wedges, texts, autotexts = ax2.pie(
                    counts.values, labels=counts.index, autopct='%1.1f%%',
                    colors=colors_pie, startangle=90,
                    textprops={'color': 'white', 'fontsize': 10},
                    wedgeprops={'edgecolor': '#1e1e2e', 'linewidth': 2})
                for autotext in autotexts:
                    autotext.set_color('white')
                    autotext.set_fontweight('bold')
                st.pyplot(fig2)

            # Timeline (if we have timestamps)
            st.markdown('<div class="section-title">⏱️ Emotion Timeline</div>',
                        unsafe_allow_html=True)
            try:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                df['minute'] = df['timestamp'].dt.floor('min')
                tl = df.groupby(['minute', 'emotion']).size().unstack(fill_value=0)
                fig3, ax3 = plt.subplots(figsize=(12, 4), facecolor='#1e1e2e')
                ax3.set_facecolor('#1e1e2e')
                for em in tl.columns:
                    ax3.plot(tl.index, tl[em], marker='o',
                             label=f"{EMOTION_EMOJI.get(em,'')} {em}",
                             color=EMOTION_BG.get(em, '#667eea'), linewidth=2)
                ax3.set_xlabel('Time', color='white')
                ax3.set_ylabel('Detections / minute', color='white')
                ax3.tick_params(colors='white')
                ax3.legend(facecolor='#1e1e2e', edgecolor='#444', labelcolor='white')
                for spine in ax3.spines.values():
                    spine.set_color('#444')
                plt.xticks(rotation=30)
                st.pyplot(fig3)
            except Exception as e:
                st.warning(f"Timeline unavailable: {e}")

            # Recent logs + actions
            st.markdown('<div class="section-title">📋 Recent Detections</div>',
                        unsafe_allow_html=True)
            st.dataframe(df.tail(20).iloc[::-1], use_container_width=True, height=400)

            colA, colB = st.columns(2)
            with colA:
                st.download_button(
                    "⬇️ Download Full CSV",
                    df.to_csv(index=False),
                    file_name="emotions_log.csv",
                    use_container_width=True)
            with colB:
                if st.button("🗑️ Clear All Logs", use_container_width=True):
                    os.remove(log_path)
                    st.session_state.session_logs = []
                    st.success("✅ Logs cleared")
                    st.rerun()

# ============================================================
# MODE 3 — GALLERY
# ============================================================
elif mode == "🖼️ Gallery":
    st.markdown('<div class="section-title">🖼️ Screenshot Gallery</div>',
                unsafe_allow_html=True)
    folder = 'static/screenshots'
    if not os.path.isdir(folder) or not os.listdir(folder):
        st.info("📭 No screenshots saved yet. Capture some during live detection!")
    else:
        files = sorted(os.listdir(folder), reverse=True)
        st.caption(f"📁 {len(files)} screenshot(s) saved")
        cols = st.columns(3)
        for i, f in enumerate(files):
            with cols[i % 3]:
                emotion = f.split('_')[0]
                emoji = EMOTION_EMOJI.get(emotion, '🎭')
                color = EMOTION_BG.get(emotion, '#667eea')
                st.markdown(f"""
                <div style="background: {color}25; border: 1px solid {color};
                     border-radius: 10px; padding: 8px; margin-bottom: 8px; text-align: center;">
                  <span style="color:{color}; font-weight:600;">{emoji} {emotion.upper()}</span>
                </div>
                """, unsafe_allow_html=True)
                st.image(os.path.join(folder, f), use_container_width=True)

# ============================================================
# MODE 4 — ABOUT
# ============================================================
else:
    st.markdown('<div class="section-title">ℹ️ About This Project</div>',
                unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        <div class="metric-card" style="text-align: left;">
        <h3>🎯 Project Overview</h3>
        <p>Real-time facial emotion recognition powered by deep learning and computer vision.
        Detects 7 distinct human emotions with high accuracy using a pretrained CNN model.</p>
        <h4>🛠️ Tech Stack</h4>
        <ul>
            <li>🐍 Python 3.11</li>
            <li>👁️ OpenCV — Face detection</li>
            <li>🧠 DeepFace — Emotion classification</li>
            <li>🔥 TensorFlow / Keras — DL backend</li>
            <li>🎨 Streamlit — Web dashboard</li>
            <li>📊 Pandas + Matplotlib — Analytics</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="metric-card" style="text-align: left;">
        <h3>✨ Features</h3>
        <ul>
            <li>🎥 Real-time webcam detection</li>
            <li>🔲 Color-coded bounding boxes</li>
            <li>📊 Live emotion distribution</li>
            <li>📈 Analytics with charts + timeline</li>
            <li>📸 Screenshot capture</li>
            <li>📝 CSV logging</li>
            <li>🖼️ Gallery view</li>
            <li>👥 Multi-face support</li>
        </ul>
        <h4>🎭 Detected Emotions</h4>
        <p>Happy · Sad · Angry · Surprise · Fear · Disgust · Neutral</p>
        </div>
        """, unsafe_allow_html=True)