"""
JournalMind - Cognitive Pattern Tracker
Streamlit app — 100% local, zero API calls, zero data leaving the device.
"""

import os
import tempfile
from datetime import datetime, timedelta
from io import BytesIO, StringIO
from pathlib import Path
from typing import List, Dict

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from wordcloud import WordCloud

from journal_loader import load_journal_entries, redact_names
from distortion_detector import detect_patterns, COGNITIVE_PATTERNS
from emotion_tracker import (
    extract_emotions,
    track_emotional_evolution,
    get_emotion_word_frequency,
    NRC_EMOTIONS,
)
from reframing_detector import detect_reframing, detect_reframing_across_entries
from reflection_generator import generate_weekly_reflection

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="JournalMind — Cognitive Pattern Tracker",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — dark background, violet accents, JetBrains Mono
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;700&display=swap');

/* Root variables */
:root {
    --bg-dark: #030309;
    --bg-card: #0d0d1a;
    --violet: #C3A6FF;
    --violet-dim: #8b6fc0;
    --text-main: #e0d8f0;
    --text-dim: #9b8fb8;
    --border: #2a1f40;
}

html, body, [class*="css"], [class*="st-"] {
    font-family: 'JetBrains Mono', monospace !important;
}

/* Main background */
.stApp {
    background-color: var(--bg-dark);
    color: var(--text-main);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #060612;
    border-right: 1px solid var(--border);
}

/* Cards */
div[data-testid="stMetric"] {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem;
}

/* Privacy badge */
.privacy-badge {
    background: linear-gradient(135deg, #1a0f2e 0%, #0d0620 100%);
    border: 1px solid var(--violet-dim);
    border-radius: 10px;
    padding: 0.8rem 1rem;
    text-align: center;
    margin-bottom: 1rem;
}
.privacy-badge p {
    color: var(--violet);
    font-size: 0.8rem;
    margin: 0;
    font-weight: 500;
}

/* Crisis box */
.crisis-box {
    background: #0a0618;
    border: 1px solid #3d2a6e;
    border-radius: 10px;
    padding: 1rem;
    margin: 1rem 0;
}
.crisis-box h4 {
    color: #e8b4f8;
    font-size: 0.85rem;
    margin-bottom: 0.5rem;
}
.crisis-box p {
    color: var(--text-dim);
    font-size: 0.75rem;
    margin: 0;
    line-height: 1.6;
}

/* Ethics banner */
.ethics-banner {
    background: linear-gradient(135deg, #0f0a1e 0%, #0a0618 100%);
    border: 1px solid #C3A6FF;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 2rem;
    text-align: center;
}
.ethics-banner p {
    color: #e0d0ff;
    font-size: 0.9rem;
    margin: 0;
    line-height: 1.7;
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
}
.stTabs [data-baseweb="tab"] {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 8px;
    color: var(--text-dim);
    padding: 0.5rem 1rem;
}
.stTabs [aria-selected="true"] {
    background: #1a0f2e !important;
    border-color: var(--violet) !important;
    color: var(--violet) !important;
}

/* Emotion badge */
.emotion-badge {
    display: inline-block;
    padding: 0.15rem 0.6rem;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 500;
}

/* Gentle heading */
h1, h2, h3, h4 {
    color: var(--violet) !important;
}

/* Expander */
.streamlit-expanderHeader {
    color: var(--text-main) !important;
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state defaults
# ---------------------------------------------------------------------------
if "entries" not in st.session_state:
    st.session_state.entries = []
if "folder_path" not in st.session_state:
    st.session_state.folder_path = ""

# ---------------------------------------------------------------------------
# Gentle colour palette (no red = bad)
# ---------------------------------------------------------------------------
GENTLE_PALETTE = [
    "#C3A6FF",  # violet
    "#A8D8EA",  # sky blue
    "#AA96DA",  # lavender
    "#FCBAD3",  # soft pink
    "#FFFFD2",  # cream yellow
    "#B5EAD7",  # mint
    "#FFB7B2",  # peach
    "#C7CEEA",  # periwinkle
    "#E2F0CB",  # soft green
    "#F0E6FF",  # lilac
    "#D4A5A5",  # dusty rose
]

EMOTION_COLORS = {
    "joy": "#FFD93D",
    "sadness": "#A8D8EA",
    "anger": "#D4A5A5",
    "fear": "#C7CEEA",
    "trust": "#B5EAD7",
    "disgust": "#AA96DA",
    "anticipation": "#E2F0CB",
    "surprise": "#FCBAD3",
    "gratitude": "#FFFFD2",
    "pride": "#F0E6FF",
    "self_compassion": "#C3A6FF",
}

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## 🌿 JournalMind")
    st.markdown("*Cognitive Pattern Tracker*")
    st.divider()

    # Privacy badge
    st.markdown(
        '<div class="privacy-badge">'
        '<p>🔒 Your data stays on this device</p>'
        '<p style="font-size:0.7rem;opacity:0.7;margin-top:4px;">'
        'Zero API calls · Zero cloud uploads</p>'
        "</div>",
        unsafe_allow_html=True,
    )

    # Crisis resources (always shown)
    st.markdown(
        '<div class="crisis-box">'
        "<h4>💜 If you are struggling</h4>"
        "<p>Talk to your doctor, a trusted person, or contact a crisis line.<br>"
        "You are not alone. Reaching out is a sign of strength.<br>"
        "<b>Samaritans (UK):</b> 116 123<br>"
        "<b>988 Lifeline (US):</b> 988<br>"
        "<b>Crisis Text Line:</b> Text HOME to 741741</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    st.divider()

    # Safe mode
    safe_mode = st.toggle("🌱 Safe Mode (extra gentle language)", value=False)

    # Anonymise names
    anonymise_names = st.toggle("🙈 Anonymise names in entries", value=False)

    st.divider()

    # File loader
    st.markdown("### 📁 Load Journal Entries")
    load_mode = st.radio("Load from:", ["Folder path", "Upload .txt files"], label_visibility="collapsed")

    if load_mode == "Folder path":
        folder_input = st.text_input(
            "Folder path (e.g. C:/Users/You/Journal)",
            value=st.session_state.folder_path,
        )
        if st.button("Load entries"):
            if folder_input and os.path.isdir(folder_input):
                st.session_state.folder_path = folder_input
                st.session_state.entries = load_journal_entries(folder_input, anonymise=anonymise_names)
                st.rerun()
            else:
                st.error("Please enter a valid folder path.")
    else:
        uploaded_files = st.file_uploader(
            "Upload .txt files",
            type=["txt"],
            accept_multiple_files=True,
        )
        if st.button("Process uploaded files") and uploaded_files:
            # Write to temp folder
            tmp_dir = tempfile.mkdtemp()
            for f in uploaded_files:
                Path(tmp_dir, f.name).write_bytes(f.getvalue())
            st.session_state.entries = load_journal_entries(tmp_dir, anonymise=anonymise_names)
            st.rerun()

    entries: List[Dict] = st.session_state.entries

    # Date range filter
    if entries:
        dates = [e["date"] for e in entries]
        min_date = min(dates).date()
        max_date = max(dates).date()
        date_range = st.date_input(
            "📅 Date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )
    else:
        date_range = None

    st.divider()
    st.markdown(
        '<p style="font-size:0.7rem;color:#6b5c8a;text-align:center;">'
        "JournalMind v1.0 · 100% Local · No API Keys</p>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Filter entries by date range
# ---------------------------------------------------------------------------

def filter_entries(all_entries: List[Dict], drange) -> List[Dict]:
    if drange is None or not all_entries:
        return all_entries
    if isinstance(drange, tuple) and len(drange) == 2:
        start, end = drange
        return [
            e for e in all_entries
            if start <= e["date"].date() <= end
        ]
    return all_entries

filtered_entries = filter_entries(entries, date_range)

# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------

# Ethics banner (always visible at top)
st.markdown(
    '<div class="ethics-banner">'
    "<p>🌿 <b>This is a personal reflection tool for self-awareness only.</b><br>"
    "Not a clinical assessment or substitute for therapy.<br>"
    "If struggling, please reach out to a mental health professional.</p>"
    "</div>",
    unsafe_allow_html=True,
)

if not filtered_entries:
    st.markdown("### 👋 Welcome to JournalMind")
    st.markdown(
        "Load your journal entries from the sidebar to begin exploring your thinking patterns.\n\n"
        "Supported format: `.txt` files named like `2025-06-15_my_thoughts.txt`\n\n"
        "Everything runs locally on your device. Your words never leave this machine."
    )
    st.stop()

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📖 My Journal Entries",
    "🔮 Thinking Patterns",
    "🎨 Emotional Landscape",
    "✨ Bright Spots",
    "📝 Weekly Reflection",
])

# ===========================================================================
# TAB 1 — My Journal Entries
# ===========================================================================
with tab1:
    st.markdown(f"**{len(filtered_entries)} entries** loaded")

    # Sort newest first for display
    display_entries = sorted(filtered_entries, key=lambda e: e["date"], reverse=True)

    for entry in display_entries:
        # Compute dominant emotion for badge
        emo = extract_emotions(entry["raw_text"])
        dom_emotion = emo["dominant_emotion"]
        dom_color = EMOTION_COLORS.get(dom_emotion, "#C3A6FF")

        header = (
            f"📅 {entry['date'].strftime('%B %d, %Y')}  ·  "
            f"{entry['word_count']} words  ·  "
            f"<span class='emotion-badge' style='background:{dom_color}33;color:{dom_color};'>"
            f"{dom_emotion}</span>"
        )

        with st.expander(header):
            # Pattern summary for this entry
            patterns = detect_patterns(entry["raw_text"])
            active_patterns = [p for p in patterns if p["hit_count"] > 0]

            if active_patterns:
                cols = st.columns(min(len(active_patterns), 4))
                for i, p in enumerate(active_patterns[:4]):
                    safe_name = p["gentle_name"]
                    if safe_mode:
                        safe_name = safe_name.replace("thinking", "noticing")
                    cols[i % 4].metric(safe_name, p["intensity"], help=p["description"])
                st.markdown("---")

            # Entry text
            text_display = entry["raw_text"]
            if anonymise_names:
                text_display = redact_names(text_display)
            st.markdown(
                f"<div style='background:#0d0d1a;padding:1rem;border-radius:8px;"
                f"border:1px solid #2a1f40;font-size:0.85rem;line-height:1.8;'>"
                f"{text_display}</div>",
                unsafe_allow_html=True,
            )

# ===========================================================================
# TAB 2 — Thinking Patterns
# ===========================================================================
with tab2:
    st.markdown("### 🔮 Cognitive Patterns Over Time")
    st.markdown(
        "*Patterns to notice, not problems to fix. Gentle intensity scale: None → Mild → Moderate → Notable.*"
    )

    # Build weekly pattern frequency DataFrame
    intensity_map = {"None": 0, "Mild": 1, "Moderate": 2, "Notable": 3}
    rows = []
    for entry in filtered_entries:
        results = detect_patterns(entry["raw_text"])
        week_label = entry["date"].strftime("%Y-W%U")
        for r in results:
            rows.append({
                "date": entry["date"],
                "week": week_label,
                "pattern": r["gentle_name"],
                "pattern_key": r["pattern_key"],
                "intensity": r["hit_count"],
            })

    if rows:
        df_patterns = pd.DataFrame(rows)
        # Aggregate by week
        weekly = (
            df_patterns.groupby(["week", "date", "pattern"])["intensity"]
            .sum()
            .reset_index()
        )
        # Use first date of each week for ordering
        weekly_first_date = weekly.groupby("week")["date"].min().reset_index()
        weekly_first_date.columns = ["week", "first_date"]
        weekly = weekly.merge(weekly_first_date, on="week")
        weekly = weekly.sort_values("first_date")

        fig = px.line(
            weekly,
            x="first_date",
            y="intensity",
            color="pattern",
            color_discrete_sequence=GENTLE_PALETTE,
            labels={"intensity": "Pattern frequency", "first_date": "Week", "pattern": "Pattern"},
            title="Thinking patterns — weekly frequency",
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#030309",
            plot_bgcolor="#0a0a1a",
            font=dict(family="JetBrains Mono", color="#e0d8f0"),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Trend labels per pattern
        st.markdown("#### Pattern trends")
        pattern_keys = list(COGNITIVE_PATTERNS.keys())
        cols = st.columns(min(3, len(pattern_keys)))
        for idx, key in enumerate(pattern_keys):
            info = COGNITIVE_PATTERNS[key]
            subset = weekly[weekly["pattern_key"] == key] if "pattern_key" in weekly.columns else pd.DataFrame()
            if len(subset) >= 2:
                first_half = subset["intensity"].iloc[:len(subset)//2].mean()
                second_half = subset["intensity"].iloc[len(subset)//2:].mean()
                if second_half < first_half * 0.7:
                    trend = "🌱 Improving"
                elif second_half > first_half * 1.3:
                    trend = "🔍 Worth exploring"
                else:
                    trend = "🌊 Stable"
            else:
                trend = "🌊 Stable"
            cols[idx % 3].markdown(f"**{info['gentle_name']}**  ·  {trend}")
    else:
        st.info("Not enough entries to display patterns yet.")

# ===========================================================================
# TAB 3 — Emotional Landscape
# ===========================================================================
with tab3:
    st.markdown("### 🎨 Your Emotional Landscape")

    emotion_df = track_emotional_evolution(filtered_entries)

    if not emotion_df.empty:
        # Stacked area chart
        emotion_cols = list(NRC_EMOTIONS.keys())
        fig_area = go.Figure()
        for emo in emotion_cols:
            if emo in emotion_df.columns:
                fig_area.add_trace(go.Scatter(
                    x=emotion_df["date"],
                    y=emotion_df[emo],
                    mode="lines",
                    stackgroup="emotions",
                    name=emo.replace("_", " ").title(),
                    line=dict(color=EMOTION_COLORS.get(emo, "#C3A6FF"), width=1),
                    fillcolor=EMOTION_COLORS.get(emo, "#C3A6FF") + "66",
                ))
        fig_area.update_layout(
            template="plotly_dark",
            paper_bgcolor="#030309",
            plot_bgcolor="#0a0a1a",
            font=dict(family="JetBrains Mono", color="#e0d8f0"),
            title="Emotional landscape over time",
            xaxis_title="Date",
            yaxis_title="Emotion intensity",
            legend=dict(bgcolor="rgba(0,0,0,0)"),
            height=400,
        )
        st.plotly_chart(fig_area, use_container_width=True)

        # Emotional vocabulary growth
        st.markdown("#### Emotional vocabulary growth")
        fig_vocab = go.Figure()
        fig_vocab.add_trace(go.Scatter(
            x=emotion_df["date"],
            y=emotion_df["rolling_richness"] if "rolling_richness" in emotion_df.columns else emotion_df["richness"],
            mode="lines+markers",
            name="Vocabulary richness (7-entry rolling avg)",
            line=dict(color="#C3A6FF", width=2),
        ))
        fig_vocab.update_layout(
            template="plotly_dark",
            paper_bgcolor="#030309",
            plot_bgcolor="#0a0a1a",
            font=dict(family="JetBrains Mono", color="#e0d8f0"),
            title="Emotional vocabulary richness",
            xaxis_title="Date",
            yaxis_title="Richness (type-token ratio)",
            height=300,
        )
        st.plotly_chart(fig_vocab, use_container_width=True)

        # Word cloud
        st.markdown("#### Emotion word cloud")
        word_freq = get_emotion_word_frequency(filtered_entries)
        if word_freq:
            wc = WordCloud(
                width=800, height=400,
                background_color="#030309",
                colormap="Purples",
                min_font_size=10,
                max_font_size=80,
            ).generate_from_frequencies(word_freq)
            st.image(wc.to_array(), use_container_width=True)
        else:
            st.info("No emotion words found yet.")
    else:
        st.info("Load entries to see your emotional landscape.")

# ===========================================================================
# TAB 4 — Bright Spots
# ===========================================================================
with tab4:
    st.markdown("### ✨ Bright Spots")
    st.markdown("*Moments of growth, self-compassion, and positive reframing in your writing.*")

    reframing_results = detect_reframing_across_entries(filtered_entries)

    if reframing_results:
        # Entries with reframing
        bright = [r for r in reframing_results if r["has_reframing"]]
        bright.sort(key=lambda x: x["total_score"], reverse=True)

        if bright:
            st.markdown(f"#### 🌟 {len(bright)} entries with positive reframing moments")

            for b in bright[:10]:
                st.markdown(
                    f"**{b['date'].strftime('%B %d, %Y')}**  ·  "
                    f"Top category: *{b['top_category']}*  ·  "
                    f"Score: {b['total_score']}"
                )
                if b["phrases"]:
                    for phrase in b["phrases"][:3]:
                        st.markdown(
                            f"<div style='background:#0d0d1a;padding:0.6rem 1rem;"
                            f"border-left:3px solid #C3A6FF;border-radius:0 8px 8px 0;"
                            f"margin:0.3rem 0;font-size:0.85rem;color:#e0d0ff;'>"
                            f"<i>...{phrase}...</i></div>",
                            unsafe_allow_html=True,
                        )
                st.markdown("")

            # Self-compassion score trend
            st.markdown("#### 🤍 Self-compassion score trend")
            sc_scores = []
            for entry in filtered_entries:
                r = detect_reframing(entry["raw_text"])
                sc = r["category_scores"].get("self_compassion", {}).get("score", 0)
                sc_scores.append({"date": entry["date"], "self_compassion": sc})

            sc_df = pd.DataFrame(sc_scores)
            if not sc_df.empty:
                fig_sc = go.Figure()
                fig_sc.add_trace(go.Scatter(
                    x=sc_df["date"],
                    y=sc_df["self_compassion"],
                    mode="lines+markers",
                    name="Self-compassion",
                    line=dict(color="#C3A6FF", width=2),
                    marker=dict(color="#C3A6FF", size=6),
                ))
                fig_sc.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#030309",
                    plot_bgcolor="#0a0a1a",
                    font=dict(family="JetBrains Mono", color="#e0d8f0"),
                    title="Self-compassion moments over time",
                    xaxis_title="Date",
                    yaxis_title="Self-compassion score",
                    height=300,
                )
                st.plotly_chart(fig_sc, use_container_width=True)

            # Growth language quotes
            st.markdown("#### 🌱 Growth language moments")
            growth_entries = [
                r for r in reframing_results
                if any(
                    p.get("score", 0) > 0
                    for k, p in detect_reframing(
                        next((e["raw_text"] for e in filtered_entries if e["entry_id"] == r["entry_id"]), "")
                    ).get("category_scores", {}).items()
                    if k == "growth_language"
                )
            ]
            for g in growth_entries[:5]:
                if g["phrases"]:
                    st.markdown(
                        f"<div style='background:#0a1a0a;padding:0.8rem 1rem;"
                        f"border-left:3px solid #B5EAD7;border-radius:0 8px 8px 0;"
                        f"margin:0.4rem 0;font-size:0.85rem;color:#d0f0d0;'>"
                        f"<b>{g['date'].strftime('%b %d')}</b>: "
                        f"<i>...{g['phrases'][0]}...</i></div>",
                        unsafe_allow_html=True,
                    )
        else:
            st.info(
                "No strong reframing moments detected yet. That's perfectly okay — "
                "growth shows up in many forms, not just the ones this tool can see."
            )
    else:
        st.info("Load entries to explore bright spots.")

# ===========================================================================
# TAB 5 — Weekly Reflection
# ===========================================================================
with tab5:
    st.markdown("### 📝 Weekly Reflection")
    st.markdown("*A compassionate, locally-generated look back at your week.*")

    if st.button("🌿 Generate this week's reflection"):
        with st.spinner("Reflecting on your entries..."):
            reflection = generate_weekly_reflection(filtered_entries)

        # Opening
        st.markdown(
            f"<div style='background:#0d0d1a;padding:1.2rem;border-radius:12px;"
            f"border:1px solid #C3A6FF;margin-bottom:1rem;'>"
            f"<p style='font-size:1rem;color:#e0d0ff;line-height:1.8;'>"
            f"{reflection['opening']}</p></div>",
            unsafe_allow_html=True,
        )

        # Patterns noted
        if reflection["patterns_noted"]:
            st.markdown("#### 🔍 Patterns worth noticing")
            for p in reflection["patterns_noted"]:
                st.markdown(
                    f"- **{p['gentle_name']}** — *{p['intensity_note']}*"
                )

        # Bright spots
        if reflection["bright_spots"]:
            st.markdown("#### ✨ Bright spots this week")
            for b in reflection["bright_spots"]:
                st.markdown(
                    f"<div style='background:#0a1a0a;padding:0.6rem 1rem;"
                    f"border-left:3px solid #B5EAD7;border-radius:0 8px 8px 0;"
                    f"margin:0.3rem 0;font-size:0.85rem;'>"
                    f"<b>{b['date']}</b> · {b['category']}<br>"
                    f"<i>{b['snippet']}</i></div>",
                    unsafe_allow_html=True,
                )

        # Curious questions
        if reflection["curious_questions"]:
            st.markdown("#### 💭 Curious questions for self-reflection")
            for i, q in enumerate(reflection["curious_questions"], 1):
                st.markdown(
                    f"<div style='background:#0d0d1a;padding:0.8rem 1rem;"
                    f"border-radius:8px;border:1px solid #2a1f40;margin:0.4rem 0;"
                    f"font-size:0.9rem;color:#C3A6FF;'>"
                    f"<b>{i}.</b> {q}</div>",
                    unsafe_allow_html=True,
                )

        # Gentle experiments
        if reflection["gentle_experiments"]:
            st.markdown("#### 🌱 Gentle experiments for the coming week")
            for i, exp in enumerate(reflection["gentle_experiments"], 1):
                st.markdown(f"{i}. {exp}")

        # Reminder
        st.markdown(
            f"<div style='background:#0a0618;padding:1rem;border-radius:10px;"
            f"border:1px solid #3d2a6e;margin-top:1.5rem;'>"
            f"<p style='color:#e8b4f8;font-size:0.85rem;line-height:1.7;'>"
            f"💜 {reflection['reminder']}</p></div>",
            unsafe_allow_html=True,
        )

        # Download as text
        st.markdown("---")
        # Build downloadable text
        dl_lines = [
            "═══════════════════════════════════════════",
            "  JournalMind — Weekly Reflection",
            f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            "═══════════════════════════════════════════",
            "",
            reflection["opening"],
            "",
        ]
        if reflection["patterns_noted"]:
            dl_lines.append("── Patterns Noted ──")
            for p in reflection["patterns_noted"]:
                dl_lines.append(f"  • {p['gentle_name']} — {p['intensity_note']}")
            dl_lines.append("")
        if reflection["bright_spots"]:
            dl_lines.append("── Bright Spots ──")
            for b in reflection["bright_spots"]:
                dl_lines.append(f"  [{b['date']}] {b['category']}: {b['snippet']}")
            dl_lines.append("")
        if reflection["curious_questions"]:
            dl_lines.append("── Curious Questions ──")
            for i, q in enumerate(reflection["curious_questions"], 1):
                dl_lines.append(f"  {i}. {q}")
            dl_lines.append("")
        if reflection["gentle_experiments"]:
            dl_lines.append("── Gentle Experiments ──")
            for i, exp in enumerate(reflection["gentle_experiments"], 1):
                dl_lines.append(f"  {i}. {exp}")
            dl_lines.append("")
        dl_lines.append("───────────────────────────────────────────")
        dl_lines.append(reflection["reminder"])

        dl_text = "\n".join(dl_lines)
        st.download_button(
            label="📥 Download weekly reflection as .txt",
            data=dl_text,
            file_name=f"journalmind_reflection_{datetime.now().strftime('%Y%m%d')}.txt",
            mime="text/plain",
        )
