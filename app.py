"""Watch the agents play.  streamlit run app.py"""
import json
import random
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

import agents
from images import COLOURS, SHAPES, make_all_images
from memory import get_memory, reset_memory

LOG_PATH = Path("rounds.jsonl")

# Record every raw model reply, including rejected ones, without editing agents.py
if not hasattr(agents, "original_ask_model"):
    agents.original_ask_model = agents.ask_model
    agents.raw_replies = []

    def recording_ask_model(content):
        reply = agents.original_ask_model(content)
        agents.raw_replies.append(reply)
        return reply

    agents.ask_model = recording_ask_model


def inject_custom_css():
    st.markdown("""
    <style>
    /* Use system fonts for better compatibility */
    * {
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif !important;
    }

    /* Sidebar text visibility fix */
    section[data-testid="stSidebar"] * {
        color: #1e293b !important;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] h4 {
        color: #0f172a !important;
        font-weight: 600 !important;
    }
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label {
        color: #334155 !important;
    }
    section[data-testid="stSidebar"] .stMarkdown {
        color: #334155 !important;
    }

    .main .block-container {
        padding-top: 1rem;
        max-width: 1400px;
    }

    /* Animated gradient header */
    .game-header {
        background: linear-gradient(-45deg, #667eea, #764ba2, #f093fb, #f5576c);
        background-size: 400% 400%;
        animation: gradient 15s ease infinite;
        padding: 2.5rem;
        border-radius: 20px;
        margin-bottom: 1.5rem;
        text-align: center;
        color: white;
        box-shadow: 0 10px 40px rgba(102, 126, 234, 0.3);
    }
    @keyframes gradient {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    .game-header h1 {
        margin: 0;
        font-size: 2.8rem;
        font-weight: 700;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
    }
    .game-header p {
        margin: 0.5rem 0 0 0;
        opacity: 0.95;
        font-size: 1.15rem;
    }

    /* Glass card effect */
    .glass-card {
        background: rgba(255, 255, 255, 0.95);
        backdrop-filter: blur(10px);
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.2);
        margin: 0.5rem 0;
    }

    /* Live feed styling */
    .live-feed {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 16px;
        padding: 1rem;
        max-height: 400px;
        overflow-y: auto;
    }
    .live-feed-item {
        display: flex;
        align-items: center;
        padding: 0.75rem;
        margin: 0.5rem 0;
        border-radius: 12px;
        background: rgba(255,255,255,0.05);
        border-left: 4px solid;
        transition: transform 0.2s;
    }
    .live-feed-item:hover {
        transform: translateX(5px);
    }
    .live-feed-item.success { border-color: #10b981; }
    .live-feed-item.failure { border-color: #ef4444; }
    .live-feed-item .round-num {
        font-size: 0.75rem;
        color: #94a3b8;
        margin-right: 1rem;
        min-width: 60px;
    }
    .live-feed-item .message {
        font-size: 1.5rem;
        letter-spacing: 4px;
        color: #00d9ff;
        text-shadow: 0 0 10px #00d9ff;
        margin-right: 1rem;
    }
    .live-feed-item .target {
        color: #e2e8f0;
        font-size: 0.9rem;
    }
    .live-feed-item .result {
        margin-left: auto;
        font-size: 1.2rem;
    }

    /* Signal display - enhanced */
    .signal-display {
        font-size: 72px;
        letter-spacing: 24px;
        text-align: center;
        padding: 1.5rem;
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a3e 100%);
        color: #00d9ff;
        border-radius: 16px;
        font-family: 'Courier New', monospace;
        text-shadow: 0 0 30px #00d9ff, 0 0 60px #00d9ff;
        margin: 1rem 0;
        border: 1px solid rgba(0, 217, 255, 0.3);
    }

    /* Stats cards - modern */
    .stat-card {
        background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
        border-radius: 16px;
        padding: 1.25rem;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.08);
        border: 1px solid #e2e8f0;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .stat-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 30px rgba(0, 0, 0, 0.12);
    }

    /* Live stats during play */
    .live-stats {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 1rem;
        margin: 1rem 0;
    }
    .live-stat {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        color: white;
    }
    .live-stat-value {
        font-size: 2rem;
        font-weight: 700;
    }
    .live-stat-label {
        font-size: 0.8rem;
        opacity: 0.9;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    /* Section headers */
    .section-header {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        margin: 2rem 0 1rem 0;
        padding-bottom: 0.75rem;
        border-bottom: 3px solid;
        border-image: linear-gradient(90deg, #667eea, #764ba2) 1;
    }
    .section-header h3 {
        margin: 0;
        color: #1e293b;
        font-weight: 600;
    }

    /* Sidebar enhancements */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f8fafc 0%, #e2e8f0 100%) !important;
    }
    section[data-testid="stSidebar"] > div {
        background: transparent !important;
    }
    section[data-testid="stSidebar"] .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        border: none !important;
        padding: 0.875rem;
        border-radius: 12px;
        font-weight: 600 !important;
        font-size: 1rem;
        transition: all 0.3s;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.5);
        color: white !important;
    }
    /* Radio button labels */
    section[data-testid="stSidebar"] .stRadio label {
        color: #1e293b !important;
    }
    section[data-testid="stSidebar"] .stRadio p {
        color: #1e293b !important;
    }
    /* Slider labels */
    section[data-testid="stSidebar"] .stSlider label {
        color: #1e293b !important;
    }

    /* Playing status */
    .playing-status {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 12px;
        display: flex;
        align-items: center;
        gap: 0.75rem;
        margin: 1rem 0;
        animation: pulse 2s infinite;
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.8; }
    }
    .playing-status .dot {
        width: 12px;
        height: 12px;
        background: white;
        border-radius: 50%;
        animation: blink 1s infinite;
    }
    @keyframes blink {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.3; }
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background: #f1f5f9;
        border-radius: 8px;
        padding: 0.5rem 1rem;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }

    /* Metric styling */
    [data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 700;
    }

    /* Current round display */
    .current-round-card {
        background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%);
        border: 2px solid #f59e0b;
        border-radius: 16px;
        padding: 1.5rem;
        margin: 1rem 0;
    }
    .current-round-title {
        color: #92400e;
        font-weight: 600;
        font-size: 1.1rem;
        margin-bottom: 0.5rem;
    }
    </style>
    """, unsafe_allow_html=True)


def show_signal(message):
    st.markdown(f'<div class="signal-display">{message}</div>', unsafe_allow_html=True)


def show_live_stats(wins, total, accuracy):
    """Display live statistics during gameplay."""
    st.markdown(f"""
    <div class="live-stats">
        <div class="live-stat">
            <div class="live-stat-value">{total}</div>
            <div class="live-stat-label">Rounds Played</div>
        </div>
        <div class="live-stat">
            <div class="live-stat-value">{wins}</div>
            <div class="live-stat-label">Wins</div>
        </div>
        <div class="live-stat">
            <div class="live-stat-value">{total - wins}</div>
            <div class="live-stat-label">Losses</div>
        </div>
        <div class="live-stat">
            <div class="live-stat-value">{accuracy:.0f}%</div>
            <div class="live-stat-label">Accuracy</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def show_live_feed(recent_rounds):
    """Display live feed of recent rounds."""
    feed_html = '<div class="live-feed">'
    for r in reversed(recent_rounds[-15:]):  # Show last 15
        status_class = "success" if r["correct"] else "failure"
        result_emoji = "✅" if r["correct"] else "❌"
        colour, shape = r["target"].split("_")
        feed_html += f'''
        <div class="live-feed-item {status_class}">
            <span class="round-num">#{r["round"]}</span>
            <span class="message">{r["message"]}</span>
            <span class="target">{colour.title()} {shape.title()}</span>
            <span class="result">{result_emoji}</span>
        </div>
        '''
    feed_html += '</div>'
    st.markdown(feed_html, unsafe_allow_html=True)


def show_round(result, folder="images"):
    st.markdown('<div class="section-header"><h3>🎯 Communication Round</h3></div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1.5, 0.5, 2])

    with col1:
        st.markdown("##### 👁️ Speaker Sees")
        st.image(f"{folder}/{result['target']}.png", use_container_width=True)
        colour, shape = result['target'].split('_')
        st.caption(f"Target: **{colour.title()} {shape.title()}**")

    with col2:
        st.markdown("<div style='display:flex;align-items:center;justify-content:center;height:100%;'>"
                    "<span style='font-size:3rem;'>➡️</span></div>", unsafe_allow_html=True)

    with col3:
        st.markdown("##### 📡 Signal Transmitted")
        show_signal(result["message"])
        st.caption(f"Message length: **{len(result['message'])}** symbols")

    st.markdown("---")
    st.markdown('<div class="section-header"><h3>👂 Listener\'s Choice</h3></div>', unsafe_allow_html=True)

    cols = st.columns(5)
    for i, (column, name) in enumerate(zip(cols, result["candidates"])):
        with column:
            is_picked = name == result["picked"]
            is_target = name == result["target"]

            if is_picked and result["correct"]:
                st.markdown('<div style="border:4px solid #10b981;border-radius:16px;padding:6px;background:rgba(16,185,129,0.1);">',
                           unsafe_allow_html=True)
            elif is_picked and not result["correct"]:
                st.markdown('<div style="border:4px solid #ef4444;border-radius:16px;padding:6px;background:rgba(239,68,68,0.1);">',
                           unsafe_allow_html=True)
            elif is_target:
                st.markdown('<div style="border:4px solid #3b82f6;border-radius:16px;padding:6px;background:rgba(59,130,246,0.1);">',
                           unsafe_allow_html=True)
            else:
                st.markdown('<div style="border:4px solid transparent;border-radius:16px;padding:6px;">',
                           unsafe_allow_html=True)

            st.image(f"{folder}/{name}.png", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

            colour, shape = name.split('_')
            st.caption(f"{colour.title()} {shape.title()}")

            if is_picked:
                if result["correct"]:
                    st.success("✅ Correct!")
                else:
                    st.error("❌ Wrong")
            elif is_target:
                st.info("🎯 Target")


def calculate_streak(history):
    if not history:
        return 0, "none"
    streak = 0
    streak_type = "win" if history[-1]["correct"] else "lose"
    for row in reversed(history):
        if row["correct"] == (streak_type == "win"):
            streak += 1
        else:
            break
    return streak, streak_type


def accuracy_by_feature(history):
    colour_stats = {c: {"correct": 0, "total": 0} for c in COLOURS}
    shape_stats = {s: {"correct": 0, "total": 0} for s in SHAPES}

    for row in history:
        colour, shape = row["target"].split("_")
        colour_stats[colour]["total"] += 1
        shape_stats[shape]["total"] += 1
        if row["correct"]:
            colour_stats[colour]["correct"] += 1
            shape_stats[shape]["correct"] += 1

    return colour_stats, shape_stats


def load_history(fake):
    if not LOG_PATH.exists():
        return []
    lines = LOG_PATH.read_text(encoding="utf-8").splitlines()
    return [row for row in map(json.loads, lines) if row["fake"] == fake]


def symbol_table(history):
    counts = Counter()
    for row in history:
        colour_name, shape_name = row["target"].split("_")
        for symbol in set(row["message"]):
            counts[symbol, colour_name] += 1
            counts[symbol, shape_name] += 1
    return pd.DataFrame(
        [[counts[symbol, feature] for feature in [*COLOURS, *SHAPES]]
         for symbol in agents.SYMBOLS],
        index=list(agents.SYMBOLS), columns=[*COLOURS, *SHAPES])


# Page config
st.set_page_config(
    page_title="Symbol Negotiators",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded"
)
inject_custom_css()

# Header
st.markdown("""
<div class="game-header">
    <h1>🎮 Symbol Negotiators</h1>
    <p>Watch AI agents develop their own language to communicate about shapes and colours</p>
</div>
""", unsafe_allow_html=True)

all_paths = make_all_images()

# Sidebar
with st.sidebar:
    st.markdown("## ⚙️ Game Settings")
    st.markdown("---")

    mode = st.radio(
        "Player Mode",
        ["🎲 Random (Demo)", "🤖 AI Model"],
        index=0,
        help="Random mode is fast for testing. AI mode uses the actual model."
    )
    fake = mode == "🎲 Random (Demo)"

    st.markdown("")
    number_of_rounds = st.slider(
        "Rounds to play",
        min_value=1,
        max_value=500,
        value=20,
        help="How many rounds to play when you click Play"
    )

    st.markdown("")
    play_button = st.button("▶️ Play Rounds", use_container_width=True, type="primary")

    st.markdown("---")
    st.markdown("""
    ### 📖 How It Works
    1. **Speaker** sees a target image
    2. Sends a **symbolic message**
    3. **Listener** picks from 5 options
    4. ✅ if the pick matches target

    *Watch the agents develop shared symbols!*
    """)

# Main content area
if play_button:
    memory = get_memory() if not fake else None

    # Create placeholders for real-time updates
    status_placeholder = st.empty()
    stats_placeholder = st.empty()

    col1, col2 = st.columns([2, 1])
    with col1:
        current_round_placeholder = st.empty()
    with col2:
        feed_placeholder = st.empty()

    progress_placeholder = st.empty()

    # Track rounds for live feed
    session_rounds = []
    wins = 0

    for round_index in range(number_of_rounds):
        # Update status
        with status_placeholder.container():
            st.markdown(f"""
            <div class="playing-status">
                <div class="dot"></div>
                <span><strong>Playing Round {round_index + 1} of {number_of_rounds}</strong></span>
            </div>
            """, unsafe_allow_html=True)

        agents.raw_replies.clear()
        candidate_paths = random.sample(all_paths, 5)
        target_path = random.choice(candidate_paths)

        try:
            if fake:
                message = "".join(random.sample(agents.SYMBOLS, 2))
                picked_path = random.choice(candidate_paths)
            else:
                message = agents.speaker(target_path, memory=memory)
                picked_path = candidate_paths[agents.listener(message, candidate_paths, memory=memory)]
        except ValueError as error:
            st.error(f"⚠️ Round {round_index + 1} stopped: {error}")
            break

        correct = picked_path == target_path
        if correct:
            wins += 1

        result = {
            "target": target_path.stem,
            "message": message,
            "picked": picked_path.stem,
            "candidates": [path.stem for path in candidate_paths],
            "correct": correct,
            "fake": fake,
            "raw_replies": list(agents.raw_replies),
            "round": round_index + 1
        }

        session_rounds.append(result)

        # Record in memory (including mistakes for learning)
        if memory is not None:
            memory.record_round(target_path.stem, message, correct, picked=picked_path.stem)

        # Save to log
        with LOG_PATH.open("a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(result, ensure_ascii=False) + "\n")

        # Update live stats
        total = round_index + 1
        accuracy = (wins / total * 100) if total > 0 else 0
        with stats_placeholder.container():
            show_live_stats(wins, total, accuracy)

        # Update current round display
        with current_round_placeholder.container():
            colour, shape = target_path.stem.split("_")
            result_emoji = "✅ SUCCESS" if correct else "❌ FAILED"
            result_color = "#10b981" if correct else "#ef4444"

            st.markdown(f"""
            <div class="current-round-card">
                <div class="current-round-title">🎯 Current Round #{round_index + 1}</div>
                <div style="display:flex;align-items:center;gap:1rem;flex-wrap:wrap;">
                    <div>
                        <strong>Target:</strong> {colour.title()} {shape.title()}
                    </div>
                    <div>
                        <strong>Message:</strong>
                        <span style="font-size:1.5rem;letter-spacing:4px;color:#667eea;">{message}</span>
                    </div>
                    <div>
                        <strong>Picked:</strong> {picked_path.stem.replace('_', ' ').title()}
                    </div>
                    <div style="margin-left:auto;">
                        <span style="font-size:1.2rem;font-weight:700;color:{result_color};">{result_emoji}</span>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Update live feed
        with feed_placeholder.container():
            st.markdown("##### 📜 Recent Rounds")
            show_live_feed(session_rounds)

        # Update progress
        with progress_placeholder.container():
            st.progress((round_index + 1) / number_of_rounds)

        # Small delay for visual effect in demo mode
        if fake:
            time.sleep(0.05)

    # Save memory after all rounds
    if memory is not None:
        memory.save()

    # Final status
    with status_placeholder.container():
        final_accuracy = (wins / number_of_rounds * 100)
        if final_accuracy >= 50:
            st.success(f"🎉 Session complete! {wins}/{number_of_rounds} correct ({final_accuracy:.1f}% accuracy)")
        elif final_accuracy >= 20:
            st.warning(f"📊 Session complete! {wins}/{number_of_rounds} correct ({final_accuracy:.1f}% accuracy)")
        else:
            st.info(f"📊 Session complete! {wins}/{number_of_rounds} correct ({final_accuracy:.1f}% accuracy)")

    st.balloons()

# Load history for display
history = load_history(fake)
if not history:
    st.markdown("""
    <div style="background:linear-gradient(135deg,#f0f9ff,#e0f2fe);border:2px solid #0ea5e9;border-radius:16px;padding:2rem;text-align:center;margin:2rem 0;">
        <h3 style="color:#0369a1;margin:0 0 1rem 0;">👋 Welcome to Symbol Negotiators!</h3>
        <p style="color:#475569;margin:0;">Click <strong>Play Rounds</strong> in the sidebar to begin watching the agents communicate.</p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# Statistics dashboard
st.markdown('<div class="section-header"><h3>📊 Overall Statistics</h3></div>', unsafe_allow_html=True)

correct_count = sum(1 for row in history if row["correct"])
accuracy = correct_count / len(history) * 100
streak, streak_type = calculate_streak(history)
last_result = "✅ Won" if history[-1]["correct"] else "❌ Lost"

col1, col2, col3, col4 = st.columns(4)

with col1:
    delta_color = "normal" if accuracy > 20 else "inverse"
    st.metric(
        label="Overall Accuracy",
        value=f"{accuracy:.1f}%",
        delta=f"{accuracy - 20:+.1f}% vs random",
        delta_color=delta_color,
        help="Random guessing = 20%"
    )

with col2:
    st.metric(
        label="Total Rounds",
        value=f"{len(history):,}",
        delta=f"{correct_count:,} wins"
    )

with col3:
    streak_emoji = "🔥" if streak_type == "win" else "❄️"
    st.metric(
        label="Current Streak",
        value=f"{streak_emoji} {streak}",
        delta=f"{'Winning' if streak_type == 'win' else 'Losing'}"
    )

with col4:
    st.metric(
        label="Last Round",
        value=last_result
    )

st.markdown("---")

# Round replay
st.markdown('<div class="section-header"><h3>🔄 Round Replay</h3></div>', unsafe_allow_html=True)

col1, col2 = st.columns([3, 1])
with col1:
    round_number = st.slider(
        "Select round to view",
        min_value=1,
        max_value=len(history),
        value=len(history),
        help="Drag to replay any previous round"
    )
with col2:
    st.markdown(f"### Round {round_number}")
    if history[round_number - 1]["correct"]:
        st.markdown("🎉 **Successful**")
    else:
        st.markdown("💭 **Failed**")

selected = history[round_number - 1]
show_round(selected)

if selected.get("raw_replies"):
    with st.expander("🔍 Raw Model Replies", expanded=False):
        st.json(selected["raw_replies"])

st.markdown("---")

# Analytics section
st.markdown('<div class="section-header"><h3>📈 Performance Analytics</h3></div>', unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["📉 Accuracy Trend", "🎨 By Feature", "🔤 Symbol Usage", "🧠 Learned Vocabulary"])

with tab1:
    correct_series = pd.Series([row["correct"] for row in history], dtype=float)
    chart_data = pd.DataFrame({
        "Accuracy (%)": correct_series.expanding().mean() * 100,
        "Random Baseline": 20
    })
    st.line_chart(chart_data, use_container_width=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        if len(history) >= 10:
            recent_acc = sum(1 for row in history[-10:] if row["correct"]) / 10 * 100
            st.metric("Last 10 Rounds", f"{recent_acc:.0f}%")
    with col2:
        if len(history) >= 50:
            recent_acc = sum(1 for row in history[-50:] if row["correct"]) / 50 * 100
            st.metric("Last 50 Rounds", f"{recent_acc:.0f}%")
    with col3:
        if len(history) >= 100:
            recent_acc = sum(1 for row in history[-100:] if row["correct"]) / 100 * 100
            st.metric("Last 100 Rounds", f"{recent_acc:.0f}%")

with tab2:
    colour_stats, shape_stats = accuracy_by_feature(history)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("##### 🎨 By Colour")
        colour_data = []
        for colour, stats in colour_stats.items():
            if stats["total"] > 0:
                acc = stats["correct"] / stats["total"] * 100
                colour_data.append({
                    "Colour": colour.title(),
                    "Accuracy": f"{acc:.1f}%",
                    "Wins": stats["correct"],
                    "Total": stats["total"]
                })
        if colour_data:
            st.dataframe(pd.DataFrame(colour_data), hide_index=True, use_container_width=True)

    with col2:
        st.markdown("##### 🔷 By Shape")
        shape_data = []
        for shape, stats in shape_stats.items():
            if stats["total"] > 0:
                acc = stats["correct"] / stats["total"] * 100
                shape_data.append({
                    "Shape": shape.title(),
                    "Accuracy": f"{acc:.1f}%",
                    "Wins": stats["correct"],
                    "Total": stats["total"]
                })
        if shape_data:
            st.dataframe(pd.DataFrame(shape_data), hide_index=True, use_container_width=True)

with tab3:
    st.markdown("##### Symbol-Feature Association Matrix")
    st.caption("How often each symbol appears in messages for each colour/shape")

    sym_table = symbol_table(history)
    st.dataframe(
        sym_table.style.background_gradient(cmap="Purples", axis=None),
        use_container_width=True
    )

    st.markdown("##### Symbol Usage Frequency")
    symbol_counts = Counter()
    for row in history:
        for symbol in row["message"]:
            symbol_counts[symbol] += 1

    if symbol_counts:
        sym_df = pd.DataFrame([
            {"Symbol": sym, "Times Used": count}
            for sym, count in symbol_counts.most_common()
        ])
        st.bar_chart(sym_df.set_index("Symbol"), use_container_width=True)

with tab4:
    st.markdown("##### Agent's Learned Vocabulary")
    st.caption("Symbol-feature associations and mistakes learned from rounds (AI mode only)")

    memory = get_memory()
    summary = memory.get_vocabulary_summary()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Rounds Processed", summary["rounds_processed"])
    with col2:
        st.metric("Associations", summary["total_associations"])
    with col3:
        st.metric("Mistakes Tracked", summary["total_mistakes"])
    with col4:
        if st.button("🗑️ Reset Memory", help="Clear all learned associations"):
            reset_memory()
            st.rerun()

    if summary["total_associations"] == 0 and summary["total_mistakes"] == 0:
        st.info("No associations learned yet. Play some rounds in AI mode to build vocabulary.")
    else:
        # Positive associations
        st.markdown("---")
        st.markdown("##### ✅ What Works (Positive Associations)")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("###### Symbol → Feature")
            symbol_data = []
            for symbol, mappings in summary["symbol_to_features"].items():
                for m in mappings[:3]:
                    symbol_data.append({
                        "Symbol": symbol,
                        "Feature": m["feature"].title(),
                        "Success": f"{m['confidence']:.0%}",
                        "Samples": m["samples"]
                    })
            if symbol_data:
                st.dataframe(pd.DataFrame(symbol_data), hide_index=True, use_container_width=True)
            else:
                st.caption("No positive associations yet")

        with col2:
            st.markdown("###### Feature → Symbol")
            feature_data = []
            for feature, symbols in summary["feature_to_symbols"].items():
                for s in symbols[:3]:
                    feature_data.append({
                        "Feature": feature.title(),
                        "Symbol": s["symbol"],
                        "Success": f"{s['confidence']:.0%}"
                    })
            if feature_data:
                st.dataframe(pd.DataFrame(feature_data), hide_index=True, use_container_width=True)
            else:
                st.caption("No positive associations yet")

        # Mistakes and confusions
        st.markdown("---")
        st.markdown("##### ⚠️ What Doesn't Work (Learned Mistakes)")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("###### Symbol Mistakes")
            st.caption("When symbol X was sent, listener wrongly picked Y")
            if summary["common_mistakes"]:
                mistake_data = [{
                    "Symbol": m["symbol"],
                    "Wrong Pick": m["wrong_feature"].title(),
                    "Times Wrong": m["count"]
                } for m in summary["common_mistakes"][:10]]
                st.dataframe(pd.DataFrame(mistake_data), hide_index=True, use_container_width=True)
            else:
                st.caption("No mistakes recorded yet")

        with col2:
            st.markdown("###### Common Confusions")
            st.caption("Target was X but listener picked Y")
            if summary["confusions"]:
                confusion_data = [{
                    "Target": c["target"].title(),
                    "Picked Instead": c["picked"].title(),
                    "Times": c["count"]
                } for c in summary["confusions"][:10]]
                st.dataframe(pd.DataFrame(confusion_data), hide_index=True, use_container_width=True)
            else:
                st.caption("No confusions recorded yet")

        # Sample context
        st.markdown("---")
        with st.expander("🔍 Sample Prompt Context (what agents see)"):
            st.markdown("**Speaker context for 'red star':**")
            ctx = memory.get_speaker_context("red", "star")
            st.code(ctx if ctx else "(No context yet)")

            st.markdown("**Listener context for 'φψ':**")
            ctx = memory.get_listener_context("φψ")
            st.code(ctx if ctx else "(No context yet)")
