
import io
import os
import json
import sqlite3
import tempfile
import warnings
from datetime import datetime
import time

import librosa
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import soundfile as sf
import streamlit as st

from scipy.signal import butter, sosfiltfilt

from audio_engine.neural_enhancement import enhance_audio
from audio_engine.evaluation import evaluate_audio
from audio_engine.instrument_denoising import reduce_instrument_noise
from audio_engine.ai_insights import generate_insights
from processing_controller import run_processing

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="SonicAI | Audio Intelligence",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ============================================================
# DESIGN SYSTEM
# ============================================================

BG = "#101B2D"
CARD = "#1C3048"
ACCENT = "#38D9C5"
TEXT = "#F1F5F9"
MUTED = "#A9BACD"
BORDER = "#344A63"

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {{
        --background: {BG};
        --card: {CARD};
        --accent: {ACCENT};
        --text: {TEXT};
        --muted: {MUTED};
        --border: {BORDER};
    }}

    html, body, [class*="css"] {{
        font-family: 'Inter', sans-serif;
        font-size: 16px;
    }}

    .stApp {{
        background: var(--background);
        color: var(--text);
        font-size: 16px;
    }}

    [data-testid="stHeader"] {{
        background: transparent;
    }}

    [data-testid="stSidebar"] {{
        display: none;
    }}

    .block-container {{
        max-width: 1500px;
        padding: 2rem 3rem 3rem 3rem;
    }}

    h1, h2, h3, p, label {{
        color: var(--text);
    }}

    .brand {{
        font-size: 29px;
        font-weight: 800;
        letter-spacing: 2px;
        color: var(--text);
    }}

    .brand span {{
        color: var(--accent);
    }}

    .top-label {{
        color: var(--muted);
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 2px;
        text-transform: uppercase;
    }}

    .page-heading {{
        font-size: 36px;
        font-weight: 700;
        letter-spacing: -0.8px;
        color: var(--text);
        margin-bottom: 5px;
    }}

    .page-description {{
        color: var(--muted);
        font-size: 16px;
        line-height: 1.6;
        margin-bottom: 25px;
    }}

    .section-heading {{
        color: var(--text);
        font-size: 21px;
        font-weight: 650;
        margin-bottom: 7px;
    }}

    .section-description {{
        color: var(--muted);
        font-size: 15px;
        line-height: 1.6;
        margin-bottom: 17px;
    }}

    .panel {{
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 23px;
        margin-bottom: 18px;
    }}

    .metric-panel {{
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 9px;
        padding: 19px;
        min-height: 112px;
    }}

    .metric-label {{
        color: var(--muted);
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 1px;
        text-transform: uppercase;
    }}

    .metric-value {{
        color: var(--text);
        font-size: 29px;
        font-weight: 700;
        margin-top: 11px;
    }}

    .metric-note {{
        color: var(--muted);
        font-size: 13px;
        margin-top: 5px;
    }}

    .status-line {{
        display: flex;
        align-items: center;
        gap: 9px;
        color: var(--muted);
        font-size: 14px;
    }}

    .status-dot {{
        height: 8px;
        width: 8px;
        background: var(--accent);
        border-radius: 50%;
        display: inline-block;
    }}

    /* Navigation */

    .stRadio > label {{
        display: none;
    }}

    div[role="radiogroup"] {{
        gap: 9px;
        border-bottom: 1px solid var(--border);
        padding-bottom: 15px;
        margin-bottom: 30px;
    }}

    div[role="radiogroup"] label {{
        background: transparent;
        border: 1px solid transparent;
        border-radius: 6px;
        padding: 11px 20px;
        color: var(--muted) !important;
        font-size: 15px;
        font-weight: 600;
    }}

    div[role="radiogroup"] label:has(input:checked) {{
        background: #234052;
        border: 1px solid #356477;
        color: var(--accent) !important;
    }}

    div[role="radiogroup"] label p {{
        color: inherit !important;
        font-size: 15px !important;
    }}

    /* Buttons */

    .stButton > button {{
        background: var(--accent);
        color: #101B2D;
        border: 1px solid var(--accent);
        border-radius: 6px;
        font-weight: 700;
        font-size: 15px;
        min-height: 46px;
        padding: 0 20px;
    }}

    .stButton > button:hover {{
        background: #63E5D4;
        border-color: #63E5D4;
        color: #101B2D;
    }}

    .stDownloadButton > button {{
        background: #263C53;
        border: 1px solid #486078;
        color: var(--text);
        border-radius: 6px;
        font-size: 14px;
        min-height: 46px;
    }}

    .stDownloadButton > button:hover {{
        border-color: var(--accent);
        color: var(--accent);
    }}

    /* Upload area */

    [data-testid="stFileUploader"] {{
        background: #172940;
        border: 1px dashed #50677F;
        border-radius: 8px;
        padding: 15px;
    }}

    [data-testid="stFileUploader"] section {{
        background: transparent;
    }}

    [data-testid="stFileUploader"] button {{
        color: var(--accent);
        border-color: var(--accent);
        font-size: 14px;
    }}

    /* Inputs */

    .stSelectbox div[data-baseweb="select"] > div,
    .stTextInput input,
    .stNumberInput input {{
        background: #172940;
        color: var(--text);
        border-color: var(--border);
        font-size: 15px;
    }}

    .stSlider {{
        font-size: 15px;
    }}

    /* Tabs */

    .stTabs [data-baseweb="tab-list"] {{
        gap: 18px;
    }}

    .stTabs [data-baseweb="tab"] {{
        color: var(--muted);
        font-size: 15px;
        padding: 12px 15px;
    }}

    .stTabs [aria-selected="true"] {{
        color: var(--accent) !important;
    }}

    /* General text */

    [data-testid="stMarkdownContainer"] p {{
        font-size: 15px;
        line-height: 1.7;
    }}

    [data-testid="stCaptionContainer"] {{
        font-size: 13px;
        color: var(--muted);
    }}

    [data-testid="stMetricValue"] {{
        color: var(--text);
        font-size: 27px;
    }}

    [data-testid="stMetricLabel"] {{
        color: var(--muted);
        font-size: 13px;
    }}

    label {{
        font-size: 15px !important;
    }}

    hr {{
        border-color: var(--border);
    }}

    footer {{
        visibility: hidden;
    }}

    /* Mobile */

    @media (max-width: 768px) {{
        .block-container {{
            padding: 1.2rem 1rem 2rem 1rem;
        }}

        .page-heading {{
            font-size: 29px;
        }}

        .page-description {{
            font-size: 15px;
        }}

        .brand {{
            font-size: 24px;
        }}

        div[role="radiogroup"] {{
            flex-wrap: wrap;
        }}

        div[role="radiogroup"] label {{
            padding: 9px 12px;
            font-size: 13px;
        }}

        .metric-value {{
            font-size: 24px;
        }}
    }}
    </style>
    """,
    unsafe_allow_html=True
)

# ============================================================
# AUDIO ANALYSIS
# ============================================================

MAX_ANALYSIS_SECONDS = 120


@st.cache_data(show_spinner=False)
def analyze_audio(audio_bytes, filename="audio.wav"):

    # Decode from a temporary file so librosa/audioread can identify the
    # real container and codec (including WhatsApp OPUS and video containers).
    suffix = os.path.splitext(filename)[1].lower() or ".audio"
    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
            temp_file.write(audio_bytes)
            temp_path = temp_file.name

        y, sr = librosa.load(
            temp_path,
            sr=None,
            mono=False,
            duration=MAX_ANALYSIS_SECONDS
        )
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

    if y.ndim == 1:
        channels = 1
        mono = y
    else:
        channels = y.shape[0]
        mono = np.mean(y, axis=0)

    duration = len(mono) / sr

    rms = float(np.sqrt(np.mean(mono ** 2)))
    peak = float(np.max(np.abs(mono)))

    centroid = float(
        np.mean(
            librosa.feature.spectral_centroid(
                y=mono,
                sr=sr
            )
        )
    )

    zcr = float(
        np.mean(
            librosa.feature.zero_crossing_rate(mono)
        )
    )

    return {
        "audio": y,
        "mono": mono,
        "sample_rate": sr,
        "channels": channels,
        "duration": duration,
        "rms": rms,
        "peak": peak,
        "centroid": centroid,
        "zcr": zcr
    }


def format_duration(seconds):

    minutes = int(seconds // 60)
    remaining = int(seconds % 60)

    return f"{minutes:02d}:{remaining:02d}"


# ============================================================
# VISUALIZATION
# ============================================================

def create_waveform(audio, sr):

    if audio.ndim > 1:
        audio = np.mean(audio, axis=0)

    step = max(1, len(audio) // 5000)

    audio = audio[::step]
    time_axis = np.arange(len(audio)) * step / sr

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=time_axis,
            y=audio,
            mode="lines",
            line=dict(color=ACCENT, width=1),
            hovertemplate="Time: %{x:.2f}s<br>Amplitude: %{y:.3f}<extra></extra>"
        )
    )

    fig.update_layout(
        height=260,
        margin=dict(l=10, r=10, t=15, b=15),
        paper_bgcolor=CARD,
        plot_bgcolor=CARD,
        font=dict(color=MUTED, size=13),
        xaxis_title="Time (seconds)",
        yaxis_title="Amplitude",
        showlegend=False,
        xaxis=dict(gridcolor=BORDER),
        yaxis=dict(gridcolor=BORDER)
    )

    return fig


def create_spectrogram(audio, sr):

    if audio.ndim > 1:
        audio = np.mean(audio, axis=0)

    audio = audio[:sr * 30]

    if len(audio) < 512:
        return None

    stft = librosa.stft(
        audio,
        n_fft=1024,
        hop_length=256
    )

    db = librosa.amplitude_to_db(
        np.abs(stft),
        ref=np.max
    )

    fig = go.Figure(
        data=go.Heatmap(
            z=db,
            colorscale=[
                [0, "#172940"],
                [0.45, "#24566B"],
                [0.75, "#269C9A"],
                [1, "#38D9C5"]
            ],
            colorbar=dict(
                title="dB",
                tickfont=dict(color=MUTED)
            )
        )
    )

    fig.update_layout(
        height=350,
        margin=dict(l=10, r=10, t=15, b=15),
        paper_bgcolor=CARD,
        plot_bgcolor=CARD,
        font=dict(color=MUTED, size=13),
        xaxis_title="Time frames",
        yaxis_title="Frequency bins"
    )

    return fig


# ============================================================
# SIGNAL PROCESSING
# ============================================================

def process_signal(audio, sr, operation, cutoff, strength):

    channels = (
        [audio]
        if audio.ndim == 1
        else [audio[i] for i in range(audio.shape[0])]
    )

    processed = []

    for channel in channels:

        if operation == "Normalize amplitude":

            peak = np.max(np.abs(channel))

            result = (
                channel * (0.95 / peak)
                if peak > 0
                else channel.copy()
            )

        elif operation in ["High-pass filter", "Low-pass filter"]:

            nyquist = sr / 2
            frequency = min(max(cutoff, 20), nyquist * 0.95)

            filter_type = (
                "highpass"
                if operation == "High-pass filter"
                else "lowpass"
            )

            sos = butter(
                4,
                frequency,
                btype=filter_type,
                fs=sr,
                output="sos"
            )

            result = sosfiltfilt(sos, channel)

        else:
            result = channel.copy()

        result = np.clip(result * strength, -1, 1)
        processed.append(result)

    if len(processed) == 1:
        return processed[0]

    return np.vstack(processed)


def audio_to_wav(audio, sr):

    buffer = io.BytesIO()

    output = audio.T if audio.ndim == 2 else audio

    sf.write(
        buffer,
        output,
        sr,
        format="WAV"
    )

    return buffer.getvalue()


def get_research_db_connection():
    """Open the local SQLite database used for reproducible experiment logs."""
    return sqlite3.connect("sonicai_research.db")


def initialize_research_db():
    with get_research_db_connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                experiment_name TEXT NOT NULL,
                method TEXT NOT NULL,
                source_file TEXT,
                sample_rate INTEGER,
                duration_seconds REAL,
                processing_time_seconds REAL,
                metrics_json TEXT NOT NULL,
                notes TEXT
            )
            """
        )


def save_research_experiment(record):
    with get_research_db_connection() as connection:
        connection.execute(
            """
            INSERT INTO experiments (
                created_at, experiment_name, method, source_file,
                sample_rate, duration_seconds, processing_time_seconds,
                metrics_json, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["created_at"], record["experiment_name"],
                record["method"], record["source_file"],
                record["sample_rate"], record["duration_seconds"],
                record["processing_time_seconds"],
                json.dumps(record["metrics"], ensure_ascii=False),
                record["notes"]
            )
        )


def load_research_experiments():
    initialize_research_db()
    with get_research_db_connection() as connection:
        return pd.read_sql_query(
            "SELECT * FROM experiments ORDER BY id DESC",
            connection
        )


# ============================================================
# SESSION STATE
# ============================================================

DEFAULTS = {
    "audio_bytes": None,
    "audio_name": None,
    "audio_info": None,
    "processed_audio": None,
    "processed_name": None,
    "neural_enhanced_audio": None,
    "neural_enhanced_name": None,
    "neural_processing_time": None,
    "instrument_enhanced_audio": None,
    "instrument_processing_time": None,
    "navigation": "Studio"
}

for key, value in DEFAULTS.items():

    if key not in st.session_state:
        st.session_state[key] = value


def load_audio_into_session(audio_bytes, filename):

    st.session_state.audio_bytes = audio_bytes
    st.session_state.audio_name = filename
    st.session_state.audio_info = None
    st.session_state.processed_audio = None
    st.session_state.processed_name = None
    st.session_state.neural_enhanced_audio = None
    st.session_state.neural_enhanced_name = None
    st.session_state.instrument_enhanced_audio = None
    st.session_state.instrument_processing_time = None
    st.session_state.neural_processing_time = None
    st.session_state.pop("sonicai_benchmark_rows", None)
    st.session_state.pop("sonicai_benchmark_source", None)


# ============================================================
# HEADER
# ============================================================

header_left, header_right = st.columns([1.5, 1])

with header_left:

    st.markdown(
        '<div class="brand">SONIC<span>AI</span></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="top-label">AUDIO INTELLIGENCE PLATFORM</div>',
        unsafe_allow_html=True
    )

with header_right:

    st.markdown(
        f"""
        <div style="text-align:right;padding-top:12px;">
            <span class="status-dot"></span>
            <span style="color:{MUTED};font-size:13px;">
                LOCAL PROCESSING WORKSPACE
            </span>
        </div>
        """,
        unsafe_allow_html=True
    )

st.markdown("<br>", unsafe_allow_html=True)


# ============================================================
# NAVIGATION
# ============================================================

PAGES = [
    "Studio",
    "Enhancement",
    "Separation",
    "Batch Analysis",
    "Generation",
    "Research"
]

selected_page = st.radio(
    "Workspace",
    PAGES,
    horizontal=True,
    label_visibility="collapsed",
    key="navigation"
)


# ============================================================
# STUDIO
# ============================================================

if selected_page == "Studio":

    st.markdown(
        '<div class="page-heading">Audio Studio</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="page-description">Import, inspect and analyze audio signals in your workspace.</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns([1.65, 0.85], gap="large")

    with left:

        st.markdown(
            '<div class="section-heading">Source audio</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-description">Upload an existing audio file or record a new sample.</div>',
            unsafe_allow_html=True
        )

        supported_extensions = [
            "wav", "mp3", "flac", "ogg", "opus", "oga", "m4a", "aac",
            "wma", "aiff", "aif", "au", "mp4", "m4v", "mov", "3gp",
            "3g2", "mpeg", "mpg", "mkv", "webm"
        ]
        video_extensions = {
            "mp4", "m4v", "mov", "3gp", "3g2", "mpeg", "mpg", "mkv", "webm"
        }

        uploaded_file = st.file_uploader(
            "Choose an audio or video file",
            type=supported_extensions,
            help="Audio: WAV, MP3, FLAC, OGG, OPUS, M4A, AAC, WMA, AIFF. Video with audio: MP4, MOV, 3GP, MPEG, MKV, WEBM. Maximum 50 MB."
        )

        if uploaded_file is not None:

            if uploaded_file.size > 50 * 1024 * 1024:

                st.error("File exceeds the 50 MB upload limit.")

            else:

                new_bytes = uploaded_file.getvalue()

                if (
                    st.session_state.audio_name != uploaded_file.name
                    or st.session_state.audio_bytes != new_bytes
                ):

                    load_audio_into_session(
                        new_bytes,
                        uploaded_file.name
                    )

        if hasattr(st, "audio_input"):

            st.markdown("**Or record audio**")

            recorded_audio = st.audio_input(
                "Record a sample",
                label_visibility="collapsed"
            )

            if recorded_audio is not None:

                if st.session_state.audio_name != "recorded_audio.wav":

                    load_audio_into_session(
                        recorded_audio.getvalue(),
                        "recorded_audio.wav"
                    )

        st.markdown("---")

        if st.session_state.audio_bytes:

            source_extension = os.path.splitext(st.session_state.audio_name or "")[1].lower().lstrip(".")
            if source_extension in video_extensions:
                st.markdown("**Video preview**")
                st.video(st.session_state.audio_bytes)
            else:
                st.markdown("**Audio preview**")
                st.audio(st.session_state.audio_bytes)

            st.caption(
                f"Loaded file: {st.session_state.audio_name}"
            )

            if st.button("Analyze audio", key="analyze_audio"):

                try:

                    with st.spinner("Analyzing audio signal..."):

                        st.session_state.audio_info = analyze_audio(
                            st.session_state.audio_bytes,
                            st.session_state.audio_name or "audio.wav"
                        )

                    st.success("Audio analysis completed.")

                except Exception as error:

                    st.error(
                        "SonicAI accepted the file, but could not decode its audio. "
                        "For OPUS, MP4, 3GP, MOV, MKV, WEBM and some AAC/WMA files, "
                        "a working FFmpeg decoder may be required. "
                        f"Details: {error}"
                    )

        else:

            st.markdown(
                """
                <div class="panel">
                    <div class="section-heading">No audio loaded</div>
                    <div class="section-description">
                        Upload an audio file to begin signal analysis.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

    with right:

        st.markdown(
            '<div class="section-heading">Session information</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-description">Current workspace status.</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div class="panel">
                <div class="metric-label">WORKSPACE</div>
                <div style="font-size:18px;font-weight:650;margin-top:9px;">
                    Audio Studio
                </div>
                <hr style="border-color:{BORDER};">
                <div class="metric-label">SOURCE FILE</div>
                <div style="font-size:15px;margin-top:9px;word-break:break-word;">
                    {st.session_state.audio_name or "No file selected"}
                </div>
                <hr style="border-color:{BORDER};">
                <div class="metric-label">ANALYSIS STATUS</div>
                <div style="font-size:15px;margin-top:9px;color:{ACCENT};">
                    {"Analysis available" if st.session_state.audio_info else "Awaiting analysis"}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        if st.session_state.audio_bytes:

            if st.button("Remove current audio", use_container_width=True):

                st.session_state.audio_bytes = None
                st.session_state.audio_name = None
                st.session_state.audio_info = None
                st.session_state.processed_audio = None
                st.session_state.processed_name = None
                st.session_state.neural_enhanced_audio = None
                st.session_state.neural_enhanced_name = None
                st.session_state.instrument_enhanced_audio = None
                st.session_state.instrument_processing_time = None
                st.session_state.neural_processing_time = None

                st.rerun()

    # --------------------------------------------------------
    # ANALYSIS RESULTS
    # --------------------------------------------------------

    info = st.session_state.audio_info

    if info:

        # ----------------------------------------------------
        # SONICAI INTELLIGENCE REPORT
        # ----------------------------------------------------
        st.markdown("---")
        st.markdown(
            '<div class="section-heading">SonicAI Intelligence Report</div>',
            unsafe_allow_html=True
        )
        st.markdown(
            '<div class="section-description">Transparent, rule-based observations '
            'from measured audio characteristics.</div>',
            unsafe_allow_html=True
        )

        try:
            intelligence_report = generate_insights(
                info["audio"],
                info["sample_rate"]
            )

            insight_metrics = intelligence_report.get("metrics", {})
            metric_columns = st.columns(max(1, min(4, len(insight_metrics))))
            for column, (metric_name, metric_value) in zip(
                metric_columns, insight_metrics.items()
            ):
                with column:
                    st.metric(metric_name, f"{float(metric_value):,.3f}")

            for insight in intelligence_report.get("insights", []):
                level = insight.get("level", "Info")
                message = f"**{insight.get('title', 'Audio observation')}** — " \
                          f"{insight.get('detail', '')}"
                if level == "Warning":
                    st.warning(message)
                elif level == "Notice":
                    st.info(message)
                elif level == "Good":
                    st.success(message)
                else:
                    st.caption(message)

        except Exception as intelligence_error:
            st.warning(f"Intelligence report unavailable: {intelligence_error}")

        st.markdown("---")

        st.markdown(
            '<div class="section-heading">Signal overview</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-description">Measured characteristics of the loaded audio segment.</div>',
            unsafe_allow_html=True
        )

        metric_columns = st.columns(4)

        metrics = [
            ("DURATION", format_duration(info["duration"]), "Analyzed segment"),
            ("SAMPLE RATE", f'{info["sample_rate"] / 1000:.1f} kHz', "Samples per second"),
            ("CHANNELS", str(info["channels"]), "Audio channels"),
            ("PEAK AMPLITUDE", f'{info["peak"]:.3f}', "Maximum absolute amplitude")
        ]

        for col, metric in zip(metric_columns, metrics):

            with col:

                st.markdown(
                    f"""
                    <div class="metric-panel">
                        <div class="metric-label">{metric[0]}</div>
                        <div class="metric-value">{metric[1]}</div>
                        <div class="metric-note">{metric[2]}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        st.markdown("<br>", unsafe_allow_html=True)

        tab_waveform, tab_spectrum, tab_features = st.tabs(
            ["Waveform", "Spectrogram", "Signal features"]
        )

        with tab_waveform:

            st.markdown("**Amplitude over time**")

            st.plotly_chart(
                create_waveform(info["audio"], info["sample_rate"]),
                use_container_width=True,
                config={"displayModeBar": False}
            )

        with tab_spectrum:

            st.markdown("**Frequency distribution over time**")

            spectrum = create_spectrogram(
                info["audio"],
                info["sample_rate"]
            )

            if spectrum is not None:

                st.plotly_chart(
                    spectrum,
                    use_container_width=True,
                    config={"displayModeBar": False}
                )

                st.caption("Displays the first 30 seconds of the analyzed segment.")

            else:

                st.info("Audio is too short to display a spectrogram.")

        with tab_features:

            feature_data = pd.DataFrame(
                {
                    "Feature": [
                        "Root mean square amplitude",
                        "Peak amplitude",
                        "Spectral centroid",
                        "Zero crossing rate",
                        "Sample rate",
                        "Channels",
                        "Analyzed duration"
                    ],
                    "Value": [
                        info["rms"],
                        info["peak"],
                        info["centroid"],
                        info["zcr"],
                        info["sample_rate"],
                        info["channels"],
                        info["duration"]
                    ]
                }
            )

            st.dataframe(
                feature_data,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download signal features",
                data=feature_data.to_csv(index=False).encode("utf-8"),
                file_name="sonicai_signal_features.csv",
                mime="text/csv"
            )

        st.caption(
            "Analysis is limited to the first 120 seconds. "
            "These measurements describe signal characteristics, "
            "not independently verified perceived audio quality."
        )


# ============================================================
# ENHANCEMENT
# ============================================================

elif selected_page == "Enhancement":

    st.markdown(
        '<div class="page-heading">Audio Enhancement</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="page-description">Apply signal-processing operations and compare the output with your original audio.</div>',
        unsafe_allow_html=True
    )

    if not st.session_state.audio_info:

        st.info("Load and analyze audio in Studio before opening the enhancement workspace.")

    else:

        info = st.session_state.audio_info

        st.markdown(
            '<div class="section-heading">Neural speech denoising</div>',
            unsafe_allow_html=True
        )
        st.markdown(
            '<div class="section-description">Use the bundled DeepFilterNet model to reduce background noise in speech. Processing runs locally on your CPU.</div>',
            unsafe_allow_html=True
        )
        st.caption(
            "Best suited to speech recordings. The model processes audio internally "
            "at 48 kHz; the downloaded result keeps the source sample rate and duration."
        )

        if st.button(
            "Run AI noise reduction",
            key="run_neural_enhancement",
            use_container_width=True
        ):
            try:
                with st.spinner("Loading DeepFilterNet and enhancing audio..."):
                    started_at = time.perf_counter()
                    processing_result = run_processing(
                        info["audio"], info["sample_rate"], "speech"
                    )
                    st.session_state.neural_enhanced_audio = processing_result["audio"]
                    st.session_state.neural_enhanced_name = processing_result["label"]
                    st.session_state.neural_processing_time = processing_result["processing_time"]
                st.success("Neural enhancement completed.")
            except Exception as error:
                st.error(f"Neural enhancement failed: {error}")

        if st.session_state.neural_enhanced_audio is not None:
            st.markdown("#### Neural enhancement comparison")
            neural_wav = audio_to_wav(
                st.session_state.neural_enhanced_audio,
                info["sample_rate"]
            )
            original_wav_for_neural = audio_to_wav(
                info["audio"],
                info["sample_rate"]
            )
            original_neural_col, enhanced_neural_col = st.columns(2)
            with original_neural_col:
                st.markdown("**Original audio**")
                st.audio(original_wav_for_neural, format="audio/wav")
            with enhanced_neural_col:
                st.markdown("**AI-enhanced audio**")
                st.audio(neural_wav, format="audio/wav")
            st.download_button(
                "Download AI-enhanced WAV",
                data=neural_wav,
                file_name="sonicai_deepfilternet_enhanced.wav",
                mime="audio/wav",
                use_container_width=True,
                key="download_neural_enhanced"
            )
            st.markdown("#### Reference-free evaluation")
            try:
                evaluation = evaluate_audio(
                    info["audio"],
                    st.session_state.neural_enhanced_audio,
                    info["sample_rate"],
                    processing_time=st.session_state.neural_processing_time
                )

                evaluation_rows = []
                for metric_name, values in evaluation["Comparison"].items():
                    evaluation_rows.append({
                        "Metric": metric_name,
                        "Original": values["Original"],
                        "Enhanced": values["Enhanced"],
                        "Change": values["Change"]
                    })

                evaluation_df = pd.DataFrame(evaluation_rows)
                st.dataframe(
                    evaluation_df.style.format({
                        "Original": "{:.6f}",
                        "Enhanced": "{:.6f}",
                        "Change": "{:+.6f}"
                    }),
                    use_container_width=True,
                    hide_index=True
                )

                st.metric(
                    "AI processing time",
                    f"{evaluation['Processing Time (seconds)']:.2f} s"
                )

                st.download_button(
                    "Download evaluation report",
                    data=evaluation_df.to_csv(index=False).encode("utf-8"),
                    file_name="sonicai_audio_evaluation.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key="download_neural_evaluation"
                )

                st.caption(
                    "These are reference-free signal measurements. Changes in RMS, peak, "
                    "clipping and spectral centroid do not by themselves prove improved "
                    "speech intelligibility or perceptual quality. Listen to both versions."
                )
            except Exception as error:
                st.error(f"Audio evaluation could not be generated: {error}")

            st.caption(
                "This is neural speech denoising, not a guarantee of perfect speech quality. "
                "Listen to the result and compare it with the original recording."
            )

        st.markdown("---")
        st.markdown(
            '<div class="section-heading">Instrument-preserving environmental noise reduction</div>',
            unsafe_allow_html=True
        )
        st.markdown(
            '<div class="section-description">A conservative spectral method for steady fan, AC, and room noise. It is designed to retain instrument harmonics more gently than the speech model.</div>',
            unsafe_allow_html=True
        )
        st.warning(
            "For this mode, record 1–3 seconds of the same room noise before playing guitar. "
            "Keep the instrument silent during that opening section. SonicAI uses it as the noise reference."
        )

        instrument_presets = {
            "Balanced Instrument": {"strength": 0.35, "noise_seconds": 1.0},
            "Guitar Preservation": {"strength": 0.20, "noise_seconds": 1.0},
            "Instrument Clarity": {"strength": 0.45, "noise_seconds": 1.0},
            "Environmental Noise": {"strength": 0.60, "noise_seconds": 1.5},
        }
        selected_instrument_preset = st.selectbox(
            "Instrument preset",
            list(instrument_presets.keys()),
            help="Presets set starting values only. You can adjust both controls below."
        )
        selected_instrument_settings = instrument_presets[selected_instrument_preset]

        noise_seconds = st.slider(
            "Noise-only opening duration (seconds)",
            min_value=0.5,
            max_value=3.0,
            value=float(selected_instrument_settings["noise_seconds"]),
            step=0.5,
            key="instrument_noise_seconds"
        )
        instrument_strength = st.slider(
            "Noise reduction strength",
            min_value=0.1,
            max_value=0.8,
            value=float(selected_instrument_settings["strength"]),
            step=0.05,
            key="instrument_noise_strength",
            help="Start low. Higher values can affect quiet guitar notes and natural sustain."
        )

        if st.button(
            "Reduce environmental noise",
            key="run_instrument_denoising",
            use_container_width=True
        ):
            try:
                with st.spinner("Estimating room noise and processing the instrument..."):
                    started_at = time.perf_counter()
                    processing_result = run_processing(
                        info["audio"], info["sample_rate"], "instrument",
                        noise_seconds=noise_seconds, strength=instrument_strength
                    )
                    st.session_state.instrument_enhanced_audio = processing_result["audio"]
                    st.session_state.instrument_processing_time = processing_result["processing_time"]
                st.success("Instrument noise reduction completed.")
            except Exception as error:
                st.error(f"Instrument noise reduction failed: {error}")

        if st.session_state.instrument_enhanced_audio is not None:
            instrument_wav = audio_to_wav(
                st.session_state.instrument_enhanced_audio,
                info["sample_rate"]
            )
            original_instrument_wav = audio_to_wav(
                info["audio"],
                info["sample_rate"]
            )
            st.markdown("#### Instrument comparison")
            original_instrument_col, cleaned_instrument_col = st.columns(2)
            with original_instrument_col:
                st.markdown("**Original recording**")
                st.audio(original_instrument_wav, format="audio/wav")
            with cleaned_instrument_col:
                st.markdown("**Noise-reduced recording**")
                st.audio(instrument_wav, format="audio/wav")
            st.download_button(
                "Download instrument-cleaned WAV",
                data=instrument_wav,
                file_name="sonicai_instrument_noise_reduced.wav",
                mime="audio/wav",
                use_container_width=True,
                key="download_instrument_cleaned"
            )
            st.metric(
                "Processing time",
                f"{st.session_state.instrument_processing_time:.2f} s"
            )
            st.caption(
                "This method is best for relatively steady environmental noise. "
                "It cannot reliably remove changing sounds or overlapping conversation without affecting the instrument."
            )

        st.markdown("---")
        st.markdown(
            '<div class="section-heading">Conventional signal processing</div>',
            unsafe_allow_html=True
        )
        st.markdown(
            '<div class="section-description">Amplitude normalization and frequency filters remain available as separate DSP tools.</div>',
            unsafe_allow_html=True
        )

        left, right = st.columns([1.2, 0.8], gap="large")

        with left:

            st.markdown(
                '<div class="section-heading">Processing controls</div>',
                unsafe_allow_html=True
            )

            dsp_presets = {
                "Balanced Cleanup": ("Normalize amplitude", 100, 1.0),
                "Voice Low-Rumble Cut": ("High-pass filter", 90, 1.0),
                "Guitar Low-Rumble Cut": ("High-pass filter", 65, 1.0),
                "Reduce High-Frequency Hiss": ("Low-pass filter", 12000, 1.0),
            }
            selected_dsp_preset = st.selectbox(
                "Quick DSP preset",
                list(dsp_presets.keys()),
                help="These are starting points, not automatic noise-removal models. Adjust the controls for your recording."
            )
            recommended_operation, recommended_cutoff, recommended_level = dsp_presets[selected_dsp_preset]

            operation = st.selectbox(
                "Processing operation",
                [
                    "Normalize amplitude",
                    "High-pass filter",
                    "Low-pass filter"
                ],
                index=["Normalize amplitude", "High-pass filter", "Low-pass filter"].index(recommended_operation)
            )

            if operation == "High-pass filter":

                cutoff = st.slider(
                    "Cutoff frequency (Hz)",
                    20,
                    max(21, min(2000, int(info["sample_rate"] * 0.45))),
                    max(20, min(2000, recommended_cutoff))
                )

            elif operation == "Low-pass filter":

                max_cutoff = max(101, min(18000, int(info["sample_rate"] * 0.45)))

                cutoff = st.slider(
                    "Cutoff frequency (Hz)",
                    100,
                    max_cutoff,
                    max(100, min(recommended_cutoff, max_cutoff))
                )

            else:

                cutoff = 100

                st.caption("Normalization adjusts peak amplitude to a target level.")

            strength = st.slider(
                "Output level",
                min_value=0.1,
                max_value=1.0,
                value=float(recommended_level),
                step=0.05
            )

            if st.button("Apply processing", use_container_width=True):

                try:

                    with st.spinner("Processing audio..."):

                        processing_result = run_processing(
                            info["audio"], info["sample_rate"], "dsp",
                            operation=operation, cutoff=cutoff, strength=strength
                        )
                        result = processing_result["audio"]
                        st.session_state.processed_audio = result
                        st.session_state.processed_name = operation

                    st.success("Processing completed.")

                except Exception as error:

                    st.error(f"Processing failed: {error}")

        with right:

            st.markdown(
                '<div class="section-heading">Processing information</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                """
                <div class="panel">
                    <div class="metric-label">AVAILABLE OPERATIONS</div>
                    <p>Amplitude normalization</p>
                    <p>High-pass filtering</p>
                    <p>Low-pass filtering</p>
                    <hr>
                    <div class="section-description">
                        These are conventional digital signal-processing
                        operations, not neural noise-reduction models.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        if st.session_state.processed_audio is not None:

            st.markdown("---")

            st.markdown(
                '<div class="section-heading">Output comparison</div>',
                unsafe_allow_html=True
            )

            original_col, processed_col = st.columns(2)

            processed_wav = audio_to_wav(
                st.session_state.processed_audio,
                info["sample_rate"]
            )

            with original_col:

                st.markdown("**Original audio**")
                original_preview_wav = audio_to_wav(
                    info["audio"],
                    info["sample_rate"]
                )
                st.audio(original_preview_wav, format="audio/wav")

            with processed_col:

                st.markdown("**Processed audio**")
                st.audio(processed_wav, format="audio/wav")

            st.download_button(
                "Download processed WAV",
                data=processed_wav,
                file_name="sonicai_processed_audio.wav",
                mime="audio/wav",
                use_container_width=True
            )


# ============================================================
# SOURCE SEPARATION
# ============================================================

elif selected_page == "Separation":

    st.markdown(
        '<div class="page-heading">Source Separation</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="page-description">Separate a mixed recording into vocal and instrumental stems when a compatible separation model is installed.</div>',
        unsafe_allow_html=True
    )

    st.info(
        "Source separation is different from environmental-noise removal. "
        "It separates sources such as vocals and accompaniment; it may not "
        "remove room noise while preserving every instrument perfectly."
    )

    if not st.session_state.audio_bytes:
        st.warning("Load an audio file in Studio first, then return here.")
    else:
        st.write(f"**Source recording:** {st.session_state.audio_name}")
        st.caption(
            "Best results depend on the model and recording. Processing may "
            "take time and can require additional model files and memory."
        )

        if st.button("Separate sources", type="primary", use_container_width=True):
            source_temp_path = None
            try:
                from audio_engine.source_separation import separate_audio

                suffix = os.path.splitext(st.session_state.audio_name or "audio.wav")[1]
                if not suffix:
                    suffix = ".wav"

                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
                    temp_file.write(st.session_state.audio_bytes)
                    source_temp_path = temp_file.name

                with st.spinner("Separating audio sources. This may take a while..."):
                    result = separate_audio(
                        source_temp_path,
                        output_dir="outputs/separated"
                    )

                if isinstance(result, (str, os.PathLike)):
                    result_paths = [str(result)]
                elif isinstance(result, (list, tuple)):
                    result_paths = [str(item) for item in result]
                elif isinstance(result, dict):
                    result_paths = [str(item) for item in result.values()]
                else:
                    result_paths = []

                result_paths = [path for path in result_paths if os.path.isfile(path)]
                st.session_state.separation_result_paths = result_paths

                if result_paths:
                    st.success(f"Separation complete. {len(result_paths)} output file(s) created.")
                else:
                    st.warning(
                        "The separation function ran, but no downloadable output paths were returned. "
                        "Check audio_engine/source_separation.py output handling."
                    )

            except ImportError:
                st.error(
                    "The optional audio-separator package is not installed. "
                    "The rest of SonicAI will continue to work without it."
                )
            except Exception as error:
                st.error(f"Source separation could not complete: {error}")
            finally:
                if source_temp_path and os.path.exists(source_temp_path):
                    try:
                        os.remove(source_temp_path)
                    except OSError:
                        pass

        result_paths = st.session_state.get("separation_result_paths", [])
        if result_paths:
            st.markdown("#### Separated stems")
            for index, output_path in enumerate(result_paths):
                if os.path.isfile(output_path):
                    output_name = os.path.basename(output_path)
                    st.write(f"**{output_name}**")
                    try:
                        with open(output_path, "rb") as output_file:
                            output_bytes = output_file.read()
                        st.audio(output_bytes)
                        st.download_button(
                            label=f"Download {output_name}",
                            data=output_bytes,
                            file_name=output_name,
                            mime="audio/wav" if output_name.lower().endswith(".wav") else "application/octet-stream",
                            key=f"separation_download_{index}_{output_name}"
                        )
                    except Exception as error:
                        st.warning(f"Could not preview {output_name}: {error}")



# ============================================================
# BATCH ANALYSIS
# ============================================================

elif selected_page == "Batch Analysis":

    st.markdown(
        '<div class="page-heading">Batch Audio Analysis</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="page-description">Compare the technical properties of multiple recordings in one report.</div>',
        unsafe_allow_html=True
    )

    st.info(
        "This workspace measures duration, sample rate, channels, loudness and clipping. "
        "It does not enhance or modify your recordings."
    )

    batch_files = st.file_uploader(
        "Upload audio recordings",
        type=["wav", "mp3", "flac", "ogg", "m4a", "aac", "aiff", "aif", "mp4", "mpeg", "mpga", "wma"],
        accept_multiple_files=True,
        help="For smoother processing, start with a small batch of a few recordings.",
        key="batch_audio_upload"
    )

    if batch_files:
        st.caption(f"{len(batch_files)} file(s) selected. Large batches may require more memory and processing time.")

        if st.button("Analyze all recordings", type="primary", use_container_width=True):
            try:
                from audio_engine.batch_analysis import analyze_audio_batch

                with st.spinner("Analyzing recordings..."):
                    batch_report = analyze_audio_batch(batch_files)

                st.session_state.batch_analysis_report = batch_report
                st.success("Batch analysis finished.")
            except Exception as error:
                st.error(f"Batch analysis could not complete: {error}")

    batch_report = st.session_state.get("batch_analysis_report")
    if batch_report is not None and not batch_report.empty:
        st.markdown("#### Comparison report")
        st.dataframe(batch_report, use_container_width=True, hide_index=True)

        successful = int((batch_report["Status"] == "Success").sum())
        failed = int((batch_report["Status"] == "Failed").sum())
        metric_a, metric_b = st.columns(2)
        metric_a.metric("Successfully analyzed", successful)
        metric_b.metric("Failed files", failed)

        st.download_button(
            "Download batch report (CSV)",
            data=batch_report.to_csv(index=False).encode("utf-8-sig"),
            file_name="sonicai_batch_analysis.csv",
            mime="text/csv",
            use_container_width=True,
            key="download_batch_analysis_report"
        )


# ============================================================
# GENERATION
# ============================================================

elif selected_page == "Generation":

    st.markdown(
        '<div class="page-heading">Audio Generation</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="page-description">Workspace for generative audio and synthetic speech systems.</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="panel">
            <div class="section-heading">Generation engine</div>
            <div class="section-description">
                This module is reserved for real generative models.
                It will not produce fabricated audio or simulated results.
            </div>
            <hr>
            <p><b>Planned capabilities</b></p>
            <p>Text-to-speech generation</p>
            <p>Consent-based synthetic voice generation</p>
            <p>Sound-effect and ambient audio generation</p>
            <p>Generation quality evaluation</p>
            <hr>
            <div class="status-line">
                <span class="status-dot"></span>
                Generation engine not connected yet
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# RESEARCH
# ============================================================

elif selected_page == "Research":

    st.markdown(
        '<div class="page-heading">Research Lab</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="page-description">Explore measurable audio characteristics and prepare model evaluation experiments.</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="panel">
            <div class="section-heading">Research environment</div>
            <div class="section-description">
                Record repeatable audio experiments and compare measured signal characteristics.
            </div>
            <hr>
            <p><b>Available research areas</b></p>
            <p>Audio enhancement measurements</p>
            <p>Signal quality and robustness measurements</p>
            <p>Experiment tracking and reproducibility</p>
            <hr>
            <div class="status-line">
                <span class="status-dot"></span>
                Local experiment database enabled
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if st.session_state.audio_info:

        info = st.session_state.audio_info

        st.markdown('<div class="section-heading">Current audio measurements</div>', unsafe_allow_html=True)
        research_metrics = pd.DataFrame(
            [
                ["RMS amplitude", info["rms"]],
                ["Peak amplitude", info["peak"]],
                ["Spectral centroid (Hz)", info["centroid"]],
                ["Zero crossing rate", info["zcr"]]
            ],
            columns=["Measurement", "Observed value"]
        )
        st.dataframe(research_metrics, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown('<div class="section-heading">Create research experiment</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-description">Choose an actual processing result, attach experiment details and save the measured comparison locally.</div>',
            unsafe_allow_html=True
        )

        result_options = ["Original audio (baseline)"]
        result_map = {"Original audio (baseline)": info["audio"]}
        time_map = {"Original audio (baseline)": None}

        if st.session_state.neural_enhanced_audio is not None:
            label = "DeepFilterNet neural speech enhancement"
            result_options.append(label)
            result_map[label] = st.session_state.neural_enhanced_audio
            time_map[label] = st.session_state.neural_processing_time

        if st.session_state.instrument_enhanced_audio is not None:
            label = "Instrument-preserving noise reduction"
            result_options.append(label)
            result_map[label] = st.session_state.instrument_enhanced_audio
            time_map[label] = st.session_state.instrument_processing_time

        if st.session_state.processed_audio is not None:
            label = f"Conventional DSP: {st.session_state.processed_name or 'processed audio'}"
            result_options.append(label)
            result_map[label] = st.session_state.processed_audio
            time_map[label] = None

        with st.form("research_experiment_form"):
            experiment_name = st.text_input(
                "Experiment name",
                value=f"Audio experiment - {datetime.now().strftime('%Y-%m-%d %H:%M')}"
            )
            selected_result = st.selectbox("Result / method to evaluate", result_options)
            experiment_notes = st.text_area(
                "Research notes",
                placeholder="Example: Recorded indoors; steady fan noise; low denoising strength."
            )
            save_experiment = st.form_submit_button("Save experiment to research log")

        if save_experiment:
            if not experiment_name.strip():
                st.error("Enter an experiment name before saving.")
            else:
                try:
                    comparison = evaluate_audio(
                        info["audio"],
                        result_map[selected_result],
                        info["sample_rate"],
                        processing_time=time_map.get(selected_result)
                    )
                    metric_payload = {
                        "Original": comparison["Original"],
                        "Evaluated result": comparison["Enhanced"],
                        "Comparison": comparison["Comparison"]
                    }
                    record = {
                        "created_at": datetime.now().isoformat(timespec="seconds"),
                        "experiment_name": experiment_name.strip(),
                        "method": selected_result,
                        "source_file": st.session_state.audio_name or "Unknown",
                        "sample_rate": int(info["sample_rate"]),
                        "duration_seconds": round(float(info["duration"]), 4),
                        "processing_time_seconds": time_map.get(selected_result),
                        "metrics": metric_payload,
                        "notes": experiment_notes.strip()
                    }
                    save_research_experiment(record)
                    st.success("Experiment saved to the local research database.")
                except Exception as error:
                    st.error(f"Could not save this experiment: {error}")

        st.markdown("---")
        st.markdown('<div class="section-heading">Audio enhancement benchmark</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-description">Compare the original recording with processing outputs already generated in this session. Run the desired methods in Enhancement first; this benchmark does not invent missing results.</div>',
            unsafe_allow_html=True
        )

        benchmark_labels = [label for label in result_options if label != "Original audio (baseline)"]
        if not benchmark_labels:
            st.info("No processed outputs are available yet. Generate one or more results in Enhancement, then return here to benchmark them against the original.")
        else:
            if st.button("Run benchmark on available results", key="run_audio_benchmark", use_container_width=True):
                benchmark_rows = []
                for method_label in benchmark_labels:
                    try:
                        measured = evaluate_audio(
                            info["audio"],
                            result_map[method_label],
                            info["sample_rate"],
                            processing_time=time_map.get(method_label)
                        )
                        original_values = measured["Original"]
                        output_values = measured["Enhanced"]
                        benchmark_rows.append({
                            "Method": method_label,
                            "RMS (output)": output_values["RMS Level"],
                            "Peak (output)": output_values["Peak Level"],
                            "Clipping % (output)": output_values["Clipping (%)"],
                            "Spectral centroid Hz (output)": output_values["Spectral Centroid (Hz)"],
                            "RMS change": output_values["RMS Level"] - original_values["RMS Level"],
                            "Peak change": output_values["Peak Level"] - original_values["Peak Level"],
                            "Processing time (s)": time_map.get(method_label)
                        })
                    except Exception as benchmark_error:
                        st.warning(f"Could not benchmark {method_label}: {benchmark_error}")
                st.session_state["sonicai_benchmark_rows"] = benchmark_rows
                st.session_state["sonicai_benchmark_source"] = st.session_state.audio_name

            benchmark_rows = st.session_state.get("sonicai_benchmark_rows", [])
            if benchmark_rows and st.session_state.get("sonicai_benchmark_source") == st.session_state.audio_name:
                benchmark_df = pd.DataFrame(benchmark_rows)
                st.dataframe(
                    benchmark_df.style.format({
                        "RMS (output)": "{:.6f}",
                        "Peak (output)": "{:.6f}",
                        "Clipping % (output)": "{:.4f}",
                        "Spectral centroid Hz (output)": "{:.2f}",
                        "RMS change": "{:+.6f}",
                        "Peak change": "{:+.6f}",
                        "Processing time (s)": "{:.3f}"
                    }, na_rep="—"),
                    use_container_width=True,
                    hide_index=True
                )
                st.download_button(
                    "Download benchmark results (CSV)",
                    data=benchmark_df.to_csv(index=False).encode("utf-8"),
                    file_name="sonicai_audio_enhancement_benchmark.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key="download_audio_benchmark"
                )
                st.caption("These are objective signal descriptors, not a validated perceptual-quality ranking. A lower or higher value is not automatically better; listen to each output and interpret metrics in context.")

    else:
        st.info("Load and analyze audio in Studio first. Research experiments use the analyzed source audio.")

    st.markdown("---")
    st.markdown('<div class="section-heading">Experiment history</div>', unsafe_allow_html=True)
    try:
        experiment_history = load_research_experiments()
        if experiment_history.empty:
            st.caption("No experiments saved yet. Create your first experiment above.")
        else:
            display_history = experiment_history.drop(columns=["metrics_json"])
            st.dataframe(display_history, use_container_width=True, hide_index=True)
            st.download_button(
                "Export experiment history (CSV)",
                data=experiment_history.drop(columns=["metrics_json"]).to_csv(index=False).encode("utf-8"),
                file_name="sonicai_research_experiment_history.csv",
                mime="text/csv",
                use_container_width=True
            )
            with st.expander("View saved metric details", expanded=False):
                chosen_id = st.selectbox(
                    "Choose an experiment",
                    experiment_history["id"].tolist(),
                    format_func=lambda value: (
                        f"#{value} · "
                        + str(experiment_history.loc[experiment_history["id"] == value, "experiment_name"].iloc[0])
                    ),
                    key="research_metric_record_selector"
                )
                selected_row = experiment_history.loc[experiment_history["id"] == chosen_id].iloc[0]
                saved_metrics = json.loads(selected_row["metrics_json"])

                metric_rows = []
                original_metrics = saved_metrics.get("Original", {})
                evaluated_metrics = saved_metrics.get("Evaluated result", {})
                comparison_metrics = saved_metrics.get("Comparison", {})

                for metric_name in original_metrics:
                    comparison_item = comparison_metrics.get(metric_name, {})
                    metric_rows.append({
                        "Metric": metric_name,
                        "Original": original_metrics.get(metric_name),
                        "Evaluated result": evaluated_metrics.get(metric_name),
                        "Change": comparison_item.get("Change")
                    })

                if metric_rows:
                    metric_details_df = pd.DataFrame(metric_rows)
                    st.dataframe(
                        metric_details_df.style.format({
                            "Original": "{:.6f}",
                            "Evaluated result": "{:.6f}",
                            "Change": "{:+.6f}"
                        }, na_rep="—"),
                        use_container_width=True,
                        hide_index=True
                    )
                else:
                    st.info("No metric values were stored for this experiment.")

                st.download_button(
                    "Download selected experiment metrics (JSON)",
                    data=json.dumps(saved_metrics, indent=2).encode("utf-8"),
                    file_name=f"sonicai_experiment_{chosen_id}_metrics.json",
                    mime="application/json",
                    key="download_selected_experiment_metrics"
                )
    except Exception as error:
        st.error(f"Research history could not be loaded: {error}")


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

footer_left, footer_right = st.columns(2)

with footer_left:

    st.markdown(
        f"""
        <div style="color:{MUTED};font-size:12px;">
            SONICAI · AUDIO INTELLIGENCE PLATFORM
        </div>
        """,
        unsafe_allow_html=True
    )

with footer_right:

    st.markdown(
        f"""
        <div style="color:{MUTED};font-size:12px;text-align:right;">
            DEVELOPMENT BUILD · {datetime.now().year}
        </div>
        """,
        unsafe_allow_html=True
    )
