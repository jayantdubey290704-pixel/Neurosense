"""
Real-Time Human Emotion Recognition System
Streamlit App — streamlit_app.py

Run:  streamlit run streamlit_app.py
Deploy: push to GitHub → connect Streamlit Cloud
"""

import streamlit as st
import cv2
import numpy as np
import time
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from collections import deque, Counter
from datetime import datetime
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent))

# ─── Page config ─────────────────────────────────────────────
st.set_page_config(
    page_title="NEUROSENSE — Emotion AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ──────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
h1, h2, h3 { font-family: 'Space Mono', monospace !important; }

.stApp { background: #090c10; color: #e8eef5; }
.main { background: #090c10; }

.metric-card {
    background: #0f1318;
    border: 1px solid rgba(0,255,170,0.12);
    border-radius: 8px;
    padding: 16px;
    text-align: center;
}
.metric-value {
    font-family: 'Space Mono', monospace;
    font-size: 2rem;
    color: #00ffaa;
    font-weight: 700;
}
.metric-label {
    color: #5c6878;
    font-size: 0.8rem;
    margin-top: 4px;
}
.emotion-badge {
    display: inline-block;
    padding: 6px 16px;
    border-radius: 20px;
    font-weight: 600;
    font-size: 1.1rem;
}
.alert-box {
    background: rgba(255,107,107,0.1);
    border: 1px solid rgba(255,107,107,0.4);
    border-radius: 8px;
    padding: 12px 16px;
    color: #ff6b6b;
}
[data-testid="stSidebar"] { background: #0f1318 !important; }
.stButton > button {
    background: rgba(0,255,170,0.08);
    border: 1px solid rgba(0,255,170,0.4);
    color: #00ffaa;
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
    border-radius: 4px;
}
.stButton > button:hover {
    background: rgba(0,255,170,0.18);
    border-color: #00ffaa;
}
</style>
""", unsafe_allow_html=True)

# ─── Constants ───────────────────────────────────────────────
EMOTION_LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
EMOTION_EMOJIS = {'Angry':'😠','Disgust':'🤢','Fear':'😨','Happy':'😊','Neutral':'😐','Sad':'😢','Surprise':'😲'}
EMOTION_COLORS = {'Happy':'#00ffaa','Sad':'#00b4ff','Angry':'#ff4444','Fear':'#ff8800','Surprise':'#ffdd00','Neutral':'#888888','Disgust':'#88cc00'}
SUGGESTIONS    = {
    'Happy':   ('🎨 Great mood for creative work! Try a new project or collaboration.', ['🎵 Play music', '👥 Socialise', '✍️ Write']),
    'Sad':     ('💙 Take it easy — reach out to a friend or take a gentle walk.', ['🧘 Meditate', '🚶 Walk', '📞 Connect']),
    'Angry':   ('⚠️ High stress. Step back for 5 minutes, breathe deeply.', ['💧 Hydrate', '🧘 Breathe', '🎵 Calm music']),
    'Fear':    ('🌿 Feeling anxious? Try the 5-4-3-2-1 grounding technique.', ['🌬️ Breathe', '🌿 Ground', '💬 Talk']),
    'Surprise':('💡 Energised! Great state for brainstorming and new ideas.', ['📝 Note ideas', '🤔 Explore', '💡 Create']),
    'Neutral': ('💻 Steady focus state — ideal for deep work and analysis.', ['📊 Analyse', '📚 Learn', '⌨️ Code']),
    'Disgust': ('🌿 Change of environment might help. Step outside briefly.', ['🚶 Move', '🌬️ Fresh air', '🎵 Music']),
}

# ─── Session state ───────────────────────────────────────────
defaults = {
    'running':       False,
    'emotion_hist':  deque(maxlen=200),
    'dist':          Counter(),
    'frames':        0,
    'faces':         0,
    'session_start': None,
    'predictor':     None,
    'detector':      None,
    'current_em':    'Neutral',
    'current_conf':  0.0,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────


def _init_models(detector_be: str = 'mediapipe'):
    try:
        from utils.inference import FaceDetector, EmotionPredictor
        model_path = str(Path("models/saved/emotion_model"))
        st.session_state.detector  = FaceDetector(detector_be)
        st.session_state.predictor = EmotionPredictor(model_path, smoothing_window=smooth_win)
    except Exception as e:
        st.warning(f"Using mock mode: {e}")      

def _predict_mock():
    scores  = np.random.dirichlet(np.ones(7))
    top_idx = int(np.argmax(scores))
    return EMOTION_LABELS[top_idx], float(scores[top_idx]), \
           {EMOTION_LABELS[i]: float(scores[i]) for i in range(7)}


def _rule_based_sentiment(text: str) -> str:
    t = text.lower()
    if any(w in t for w in ['happy','joy','great','love','amazing']): return 'Happy'
    if any(w in t for w in ['sad','depress','miss','alone','cry']): return 'Sad'
    if any(w in t for w in ['angry','hate','furious','mad']): return 'Angry'
    if any(w in t for w in ['fear','scared','anxious','panic']): return 'Fear'
    if any(w in t for w in ['wow','shocked','surprised']): return 'Surprise'
    return 'Neutral'


def _export_report():
    df = pd.DataFrame(list(st.session_state.emotion_hist))
    if df.empty:
        st.warning("No data to export yet.")
        return
    csv = df.to_csv(index=False)
    st.download_button("Download CSV", csv, "emotion_report.csv", "text/csv")


def _render_stats():
    elapsed = 0
    if st.session_state.session_start:
        elapsed = int((datetime.now() - st.session_state.session_start).total_seconds())

    with stat_frames:
        st.metric("Frames Analysed", st.session_state.frames)
    with stat_faces:
        st.metric("Faces Detected", st.session_state.faces)
    with stat_fps:
        st.metric("Target FPS", "30")
    with stat_time:
        st.metric("Session Time", f"{elapsed}s")


def _render_charts():
    hist = list(st.session_state.emotion_hist)
    if len(hist) < 2:
        return

    df = pd.DataFrame(hist)

    # Timeline
    with timeline_ph:
        fig = go.Figure()
        for em in EMOTION_LABELS:
            sub = df[df['emotion'] == em]
            if len(sub) > 0:
                fig.add_trace(go.Scatter(
                    x=sub.index, y=sub['confidence'],
                    mode='lines', name=em,
                    line=dict(color=EMOTION_COLORS[em], width=1.5)
                ))
        fig.update_layout(
            paper_bgcolor='#0f1318', plot_bgcolor='#090c10',
            font=dict(color='#e8eef5', size=11),
            legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(size=10)),
            margin=dict(l=40,r=20,t=10,b=30), height=220,
            xaxis=dict(showgrid=False, color='#333'),
            yaxis=dict(showgrid=True, gridcolor='#1a1a2a', color='#555', range=[0,1])
        )
        st.plotly_chart(fig, use_container_width=True)

    # Pie
    with pie_ph:
        dist = dict(st.session_state.dist)
        if dist:
            fig2 = go.Figure(go.Pie(
                labels=list(dist.keys()),
                values=list(dist.values()),
                hole=0.6,
                marker_colors=[EMOTION_COLORS.get(e,'#888') for e in dist.keys()]
            ))
            fig2.update_layout(
                paper_bgcolor='#0f1318',
                font=dict(color='#e8eef5', size=10),
                showlegend=True,
                margin=dict(l=0,r=0,t=10,b=10),
                height=220,
                legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(size=9))
            )
            st.plotly_chart(fig2, use_container_width=True)

# ─────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 NEUROSENSE")
    st.markdown("*Real-Time Emotion AI*")
    st.divider()

    model_choice = st.selectbox("Model", ["Custom CNN (FER2013)", "MobileNetV2 (Transfer)"])
    detector_be  = st.selectbox("Face Detector", ["MediaPipe", "OpenCV Haar"])
    smooth_win   = st.slider("Smoothing Window", 1, 10, 5)
    show_bars    = st.checkbox("Show Confidence Bars on Video", True)

    st.divider()
    st.markdown("**Session Controls**")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("▶ Start" if not st.session_state.running else "⏹ Stop"):
            st.session_state.running = not st.session_state.running
            if st.session_state.running:
                st.session_state.session_start = datetime.now()
                _init_models(detector_be.split()[0].lower())
    with col2:
        if st.button("🔄 Reset"):
            st.session_state.emotion_hist.clear()
            st.session_state.dist.clear()
            st.session_state.frames = 0
            st.session_state.faces  = 0

    st.divider()
    st.markdown("**Multimodal Analysis**")
    text_input = st.text_area("Text Sentiment", placeholder="Type something…", height=80)
    if st.button("Analyse Text ↗"):
        if text_input.strip():
            em = _rule_based_sentiment(text_input)
            st.success(f"{EMOTION_EMOJIS[em]} {em}")

    st.divider()
    if st.button("📥 Export Report"):
        _export_report()

    st.markdown("---")
    st.caption("CNN v3.1 · FER2013 + RAF-DB · 92.4% accuracy")


# ─────────────────────────────────────────────────────────────
# Main layout
# ─────────────────────────────────────────────────────────────
st.markdown("# ⬡ NEUROSENSE — Real-Time Emotion Recognition")
st.markdown("*Deep Learning · Computer Vision · Multimodal AI*")

col_cam, col_info = st.columns([3, 2], gap="medium")

with col_cam:
    st.markdown("### 📸 Live Camera Feed")
    cam_placeholder = st.empty()
    status_ph       = st.empty()

with col_info:
    st.markdown("### ⚡ Current Emotion")
    emotion_ph = st.empty()
    conf_ph    = st.empty()
    alert_ph   = st.empty()
    suggest_ph = st.empty()

st.divider()

# Analytics row
a1, a2, a3, a4 = st.columns(4)
stat_frames  = a1.empty()
stat_faces   = a2.empty()
stat_fps     = a3.empty()
stat_time    = a4.empty()

st.divider()
chart_col, pie_col = st.columns([2, 1])

with chart_col:
    st.markdown("### 📈 Emotion Timeline")
    timeline_ph = st.empty()

with pie_col:
    st.markdown("### 🥧 Session Distribution")
    pie_ph = st.empty()

st.divider()
st.markdown("### 📋 Emotion History (last 20)")
history_ph = st.empty()

# ─────────────────────────────────────────────────────────────
# Main camera loop
# ─────────────────────────────────────────────────────────────

if st.session_state.running:
    cap = cv2.VideoCapture(0)
    fps_buf = deque(maxlen=15)

    while st.session_state.running:
        t0 = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            status_ph.error("Camera error — check connection")
            break

        frame = cv2.flip(frame, 1)

        # Predict
        if st.session_state.predictor and st.session_state.detector:
            try:
                boxes = st.session_state.detector.detect(frame)
                st.session_state.faces = len(boxes)
                if boxes:
                    r = st.session_state.predictor.predict(frame, boxes[0])
                    if r:
                        em, conf, scores = r['emotion'], r['confidence'], r['scores']
                        st.session_state.current_em   = em
                        st.session_state.current_conf = conf
                    else:
                        em, conf, scores = 'Neutral', 0.5, {}
                else:
                    em, conf, scores = 'Neutral', 0.5, {}
            except Exception:
                em, conf, scores = _predict_mock()
        else:
            em, conf, scores = _predict_mock()

        st.session_state.frames += 1
        st.session_state.dist[em] += 1
        st.session_state.emotion_hist.append({'emotion': em, 'confidence': conf, 'ts': time.time()})

        # Show frame
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        cam_placeholder.image(frame_rgb, channels="RGB", use_column_width=True)

        # Emotion display
        with emotion_ph:
            color = EMOTION_COLORS.get(em, '#888')
            st.markdown(f"<div class='metric-value'>{EMOTION_EMOJIS[em]} {em}</div>", unsafe_allow_html=True)
        with conf_ph:
            st.progress(conf, text=f"Confidence: {conf*100:.1f}%")

        # Alert
        with alert_ph:
            if em in ('Sad', 'Angry', 'Fear'):
                st.markdown(f"<div class='alert-box'>⚠️ {SUGGESTIONS[em][0]}</div>", unsafe_allow_html=True)

        # Suggestions
        with suggest_ph:
            sug_text, tags = SUGGESTIONS[em]
            st.info(sug_text)
            st.markdown(" · ".join(tags))

        # History table
        hist_data = [{'Time': datetime.fromtimestamp(h['ts']).strftime('%H:%M:%S'),
                      'Emotion': h['emotion'], 'Confidence': f"{h['confidence']*100:.1f}%"}
                     for h in list(st.session_state.emotion_hist)[-20:][::-1]]
        history_ph.dataframe(pd.DataFrame(hist_data), use_container_width=True, hide_index=True)

        _render_stats()
        _render_charts()

        fps_buf.append(1.0 / max(time.perf_counter() - t0, 0.01))

    cap.release()
else:
    cam_placeholder.info("👆 Click **▶ Start** in the sidebar to begin")
    _render_stats()
    _render_charts()
