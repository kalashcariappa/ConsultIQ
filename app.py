
import html
import inspect
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from database.db import (
    init_db, create_consultation, get_consultations, get_sections,
    add_feedback, save_prediction, get_feedback, get_section_id
)
from modules.sentiment import load_model, predict_sentiment
from modules.priority import detect_priority
from modules.keywords import extract_keywords

st.set_page_config(page_title="ConsultIQ", page_icon="📊", layout="wide")
init_db()

# ---------------------------------------------------------------------------
# Design tokens
# ---------------------------------------------------------------------------
BG, SIDEBAR_BG, CARD, CARD_2 = "#070B14", "#0B1120", "#0F172A", "#131C31"
TEXT, MUTED = "#F8FAFC", "#94A3B8"
TEAL, BLUE, VIOLET, AMBER = "#14B8A6", "#3B82F6", "#8B5CF6", "#F59E0B"
LINE = "rgba(148, 163, 184, 0.14)"
FONT_STACK = "Manrope, 'Source Sans', 'Segoe UI', system-ui, -apple-system, sans-serif"

SENTIMENTS = ["Positive", "Neutral", "Negative"]
SENTIMENT_COLORS = {"Positive": "#10B981", "Neutral": "#64748B", "Negative": "#F43F5E"}
ACCENT = BLUE
PROB_COLUMNS = ["positive_probability", "neutral_probability", "negative_probability"]
EXPECTED_COLUMNS = [
    "comment", "created_at", "section_name", "sentiment", "is_priority",
    "priority_reason", "source",
] + PROB_COLUMNS
MIN_SECTION_SAMPLE = 3   # sections with fewer analysed comments are flagged as low-sample
LOW_CONFIDENCE = 0.60
HIGH_CONFIDENCE = 0.80

TONES = {
    "pos": SENTIMENT_COLORS["Positive"], "neu": SENTIMENT_COLORS["Neutral"],
    "neg": SENTIMENT_COLORS["Negative"], "teal": TEAL, "blue": BLUE,
    "violet": VIOLET, "amber": AMBER, "slate": "#94A3B8",
}
TONE_TEXT = {
    "pos": "#34D399", "neu": "#CBD5E1", "neg": "#FB7185", "teal": "#2DD4BF",
    "blue": "#60A5FA", "violet": "#A78BFA", "amber": "#FBBF24", "slate": "#CBD5E1",
}
SENTIMENT_TONE = {"Positive": "pos", "Neutral": "neu", "Negative": "neg"}

# Streamlit renamed `use_container_width` to `width="stretch"`; support both.
_NEW_WIDTH_API = "width" in inspect.signature(st.plotly_chart).parameters
FILL = {"width": "stretch"} if _NEW_WIDTH_API else {"use_container_width": True}

# ---------------------------------------------------------------------------
# Global stylesheet (dark navy SaaS theme for custom + native widgets)
# ---------------------------------------------------------------------------
GLOBAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
:root {
  --bg:#070B14; --sidebar:#0B1120; --card:#0F172A; --card-2:#131C31;
  --line:rgba(148,163,184,.14); --line-strong:rgba(148,163,184,.26);
  --text:#F8FAFC; --muted:#94A3B8; --soft:#CBD5E1;
  --teal:#14B8A6; --blue:#3B82F6; --violet:#8B5CF6;
  --pos:#10B981; --neu:#64748B; --neg:#F43F5E; --amber:#F59E0B;
  --radius:12px;
}
.stApp, .stApp button, .stApp input, .stApp textarea { font-family: Manrope, 'Source Sans', 'Segoe UI', system-ui, -apple-system, sans-serif; }
/* Streamlit gives markdown containers a -1rem bottom margin that swallows the layout gap; neutralise it for our components */
[data-testid="stMarkdownContainer"]:has(> [class*="ciq-"]) { margin-bottom: 0; }
.stApp { background: var(--bg); color: var(--text); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stAppDeployButton"], [data-testid="stDecoration"], footer { display: none !important; }
[data-testid="stMainBlockContainer"] { max-width: 1320px; padding: 2.1rem 2.6rem 4.5rem; }
[data-testid="stMain"] [data-testid="stVerticalBlock"] { gap: 1.05rem; }
@media (max-width: 760px) { [data-testid="stMainBlockContainer"] { padding: 1.2rem 1rem 3rem; } }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"], [data-testid="stSidebar"] > div { background: var(--sidebar); }
[data-testid="stSidebar"] { border-right: 1px solid var(--line); }
[data-testid="stSidebarHeader"] { height: auto; padding: .6rem .8rem 0; }
[data-testid="stSidebarUserContent"] { padding: .4rem 1.1rem 1.2rem; display: flex; flex-direction: column; min-height: calc(100vh - 3.4rem); }
[data-testid="stSidebarUserContent"] > div { flex: 1; display: flex; }
[data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] { flex: 1; gap: .55rem; }
[data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] > div:last-child { margin-top: auto; }
[data-testid="stSidebar"] [data-testid="stRadioGroup"] { gap: .2rem; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"] {
  width: 100%; margin: 0; padding: .62rem .8rem; border-radius: 10px;
  border: 1px solid transparent; cursor: pointer; transition: background .15s, border-color .15s;
}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child { display: none; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"] p { color: var(--muted); font-size: .92rem; font-weight: 600; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover { background: rgba(148,163,184,.07); }
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover p { color: var(--text); }
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] {
  background: linear-gradient(90deg, rgba(20,184,166,.16), rgba(59,130,246,.07));
  border-color: rgba(20,184,166,.32); box-shadow: inset 3px 0 0 var(--teal);
}
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] p { color: var(--text); }
.ciq-brand { display: flex; align-items: center; gap: .8rem; padding: .35rem .1rem 1.15rem; margin-bottom: .4rem; border-bottom: 1px solid var(--line); }
.ciq-brand-badge { width: 40px; height: 40px; border-radius: 11px; display: grid; place-items: center; color: #fff;
  background: linear-gradient(135deg, var(--teal), var(--blue)); box-shadow: 0 6px 18px rgba(20,184,166,.28); flex: none; }
.ciq-brand-title { font-size: 1.2rem; font-weight: 800; letter-spacing: -.01em; color: var(--text); line-height: 1.15; }
.ciq-brand-sub { font-size: .74rem; color: var(--muted); line-height: 1.3; margin-top: 2px; }
.ciq-nav-label { font-size: .74rem; font-weight: 700; color: var(--muted); padding: .2rem .3rem 0; }
.ciq-status { display: flex; align-items: center; gap: .6rem; padding: .7rem .85rem; border-radius: 10px;
  background: rgba(148,163,184,.06); border: 1px solid var(--line); }
.ciq-status b { display: block; font-size: .8rem; color: var(--text); font-weight: 700; }
.ciq-status small { display: block; font-size: .7rem; color: var(--muted); margin-top: 1px; }
.ciq-dot { width: 9px; height: 9px; border-radius: 50%; flex: none; background: var(--c, var(--pos)); box-shadow: 0 0 0 4px color-mix(in srgb, var(--c, var(--pos)) 20%, transparent); }

/* ---------- Page + section headers ---------- */
.ciq-ph { display: flex; justify-content: space-between; align-items: flex-end; gap: 1.5rem; flex-wrap: wrap;
  padding-bottom: 1.15rem; margin-bottom: .35rem; border-bottom: 1px solid var(--line); }
.ciq-ph h1 { margin: 0; padding: 0; font-size: 1.95rem; font-weight: 800; letter-spacing: -.025em; color: var(--text); line-height: 1.15; }
.ciq-ph p { margin: .45rem 0 0; color: var(--muted); font-size: .96rem; max-width: 72ch; line-height: 1.5; }
.ciq-ph-aside { display: flex; gap: .45rem; flex-wrap: wrap; align-items: center; }
.ciq-sec { display: flex; justify-content: space-between; align-items: flex-end; gap: 1rem; margin: 1.4rem 0 .1rem; }
.ciq-sec h2 { margin: 0; padding: 0; font-size: 1.28rem; font-weight: 800; letter-spacing: -.015em; color: var(--text); }
.ciq-sec p { margin: .25rem 0 0; font-size: .86rem; color: var(--muted); max-width: 78ch; line-height: 1.5; }
.ciq-sec-bar { width: 4px; align-self: stretch; border-radius: 4px; background: linear-gradient(180deg, var(--teal), var(--blue)); margin-right: .8rem; flex: none; }
.ciq-sec-head { display: flex; }
.ciq-card-title { font-size: 1.02rem; font-weight: 800; color: var(--text); margin: 0 0 .2rem; letter-spacing: -.01em; }
p.ciq-card-sub { font-size: .84rem !important; color: var(--muted); margin: 0 0 .9rem; line-height: 1.5; }
.ciq-note { font-size: .8rem; color: var(--muted); line-height: 1.5; margin-top: .2rem; }
.ciq-label { font-size: .78rem; font-weight: 700; color: var(--muted); margin: 0 0 .35rem; }

/* ---------- Cards (HTML + native keyed containers + forms) ---------- */
.ciq-card, div[class*="st-key-card"], [data-testid="stForm"] {
  background: var(--card); border: 1px solid var(--line); border-radius: var(--radius);
}
.ciq-card { padding: 1.15rem 1.3rem; }
div[class*="st-key-card"] { padding: 1.05rem 1.2rem 1.1rem !important; }
[data-testid="stForm"] { padding: 1.4rem 1.5rem 1.5rem; }
div[class*="st-key-card-toolbar"] { background: var(--card-2); padding: .9rem 1.2rem .6rem !important; }

/* ---------- KPI cards ---------- */
.ciq-grid { display: grid; grid-template-columns: repeat(var(--cols, 4), minmax(0, 1fr)); gap: 1rem; }
@media (max-width: 1000px) { .ciq-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (max-width: 600px) { .ciq-grid { grid-template-columns: 1fr; } }
.ciq-kpi { position: relative; overflow: hidden; background: var(--card); border: 1px solid var(--line); border-radius: var(--radius);
  padding: 1.05rem 1.2rem 1.1rem; display: flex; flex-direction: column; gap: .15rem; min-height: 138px; }
.ciq-kpi::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 3px; background: var(--accent); }
.ciq-kpi::after { content: ""; position: absolute; right: -40px; top: -40px; width: 120px; height: 120px; border-radius: 50%;
  background: radial-gradient(circle, color-mix(in srgb, var(--accent) 20%, transparent), transparent 70%); pointer-events: none; }
.ciq-kpi-top { display: flex; justify-content: space-between; align-items: center; gap: .6rem; }
.ciq-kpi-label { font-size: .82rem; font-weight: 600; color: var(--muted); }
.ciq-kpi-icon { width: 30px; height: 30px; border-radius: 9px; display: grid; place-items: center; color: var(--accent);
  background: color-mix(in srgb, var(--accent) 14%, transparent); border: 1px solid color-mix(in srgb, var(--accent) 28%, transparent); z-index: 1; }
.ciq-kpi-value { font-size: 2.15rem; font-weight: 800; letter-spacing: -.03em; color: var(--text); line-height: 1.15; margin-top: .3rem; font-variant-numeric: tabular-nums; }
.ciq-kpi-hint { font-size: .78rem; color: var(--muted); line-height: 1.4; }
.ciq-kpi-visual { margin-top: auto; padding-top: .7rem; }
.ciq-meter { height: 6px; border-radius: 6px; background: rgba(148,163,184,.16); overflow: hidden; }
.ciq-meter > i { display: block; height: 100%; border-radius: 6px; background: var(--fill, var(--teal)); }
.ciq-stack { display: flex; height: 7px; border-radius: 7px; overflow: hidden; background: rgba(148,163,184,.14); gap: 2px; }
.ciq-stack > i { display: block; height: 100%; min-width: 2px; }

/* ---------- Badges + pills ---------- */
.ciq-badge { display: inline-flex; align-items: center; gap: .38rem; padding: .22rem .6rem; border-radius: 999px; font-size: .74rem; font-weight: 700;
  line-height: 1.3; white-space: nowrap; background: color-mix(in srgb, var(--t) 15%, transparent); border: 1px solid color-mix(in srgb, var(--t) 36%, transparent); color: var(--tt); }
.ciq-badge i { width: 6px; height: 6px; border-radius: 50%; background: var(--t); }
.ciq-badge.ghost { background: transparent; border-style: dashed; }
.ciq-pill { display: inline-flex; align-items: center; padding: .28rem .7rem; border-radius: 8px; font-size: .78rem; font-weight: 600;
  color: var(--soft); background: rgba(148,163,184,.09); border: 1px solid var(--line); }
.ciq-pills { display: flex; flex-wrap: wrap; gap: .4rem; }

/* ---------- Callouts + empty states ---------- */
.ciq-callout { display: flex; gap: .8rem; align-items: flex-start; padding: .85rem 1rem; border-radius: var(--radius);
  background: color-mix(in srgb, var(--t) 9%, var(--card)); border: 1px solid color-mix(in srgb, var(--t) 28%, transparent); border-left: 3px solid var(--t); }
.ciq-callout svg { flex: none; margin-top: 2px; color: var(--t); }
.ciq-callout b { display: block; color: var(--text); font-size: .9rem; font-weight: 700; margin-bottom: 1px; }
.ciq-callout span { color: var(--soft); font-size: .85rem; line-height: 1.5; }
.ciq-empty { display: flex; flex-direction: column; align-items: center; text-align: center; gap: .4rem; padding: 2.6rem 1.5rem;
  border: 1px dashed var(--line-strong); border-radius: var(--radius); background: rgba(15,23,42,.55); }
.ciq-empty-icon { width: 48px; height: 48px; border-radius: 14px; display: grid; place-items: center; margin-bottom: .4rem; color: var(--t, var(--teal));
  background: color-mix(in srgb, var(--t, var(--teal)) 13%, transparent); border: 1px solid color-mix(in srgb, var(--t, var(--teal)) 30%, transparent); }
.ciq-empty b { font-size: 1.05rem; color: var(--text); font-weight: 800; }
.ciq-empty span { color: var(--muted); font-size: .88rem; max-width: 52ch; line-height: 1.55; }

/* ---------- Overview hero ---------- */
.ciq-hero { position: relative; overflow: hidden; border-radius: 16px; border: 1px solid rgba(94,234,212,.18); padding: 2rem 2.2rem;
  display: grid; grid-template-columns: minmax(0, 1.65fr) minmax(0, 1fr); gap: 2rem;
  background:
    radial-gradient(520px 260px at 92% -10%, rgba(20,184,166,.28), transparent 70%),
    radial-gradient(520px 300px at -5% 115%, rgba(59,130,246,.26), transparent 70%),
    radial-gradient(360px 200px at 55% 120%, rgba(139,92,246,.16), transparent 70%),
    linear-gradient(135deg, #0F172A 0%, #0B1630 100%); }
.ciq-hero::before { content: ""; position: absolute; inset: 0; pointer-events: none;
  background-image: linear-gradient(rgba(148,163,184,.055) 1px, transparent 1px), linear-gradient(90deg, rgba(148,163,184,.055) 1px, transparent 1px);
  background-size: 34px 34px; mask-image: linear-gradient(110deg, transparent 25%, #000 100%); -webkit-mask-image: linear-gradient(110deg, transparent 25%, #000 100%); }
.ciq-hero > * { position: relative; }
@media (max-width: 900px) { .ciq-hero { grid-template-columns: 1fr; padding: 1.5rem; } }
.ciq-hero h1 { margin: .7rem 0 .55rem; padding: 0; font-size: 2.15rem; font-weight: 800; letter-spacing: -.03em; line-height: 1.14; color: var(--text); max-width: 24ch; }
.ciq-hero p { margin: 0; color: var(--soft); font-size: .98rem; line-height: 1.6; max-width: 56ch; }
.ciq-steps { display: flex; flex-direction: column; gap: .55rem; margin-top: 1.4rem; }
.ciq-step { display: flex; align-items: center; gap: .8rem; padding: .6rem .8rem; border-radius: 10px; background: rgba(7,11,20,.45); border: 1px solid var(--line); }
.ciq-step-n { width: 26px; height: 26px; border-radius: 50%; display: grid; place-items: center; font-size: .78rem; font-weight: 800; flex: none;
  color: var(--muted); border: 1px solid var(--line-strong); }
.ciq-step b { display: block; font-size: .88rem; color: var(--text); font-weight: 700; }
.ciq-step small { display: block; font-size: .78rem; color: var(--muted); }
.ciq-step.done .ciq-step-n { background: var(--teal); border-color: var(--teal); color: #04201d; }
.ciq-step.current { border-color: rgba(59,130,246,.55); background: rgba(59,130,246,.1); }
.ciq-step.current .ciq-step-n { background: var(--blue); border-color: var(--blue); color: #fff; }
.ciq-step .ciq-badge { margin-left: auto; }
.ciq-sysbox { align-self: stretch; border-radius: var(--radius); border: 1px solid var(--line); background: rgba(7,11,20,.55); padding: 1.1rem 1.2rem; display: flex; flex-direction: column; }
.ciq-sysrow { display: flex; justify-content: space-between; align-items: center; gap: 1rem; padding: .62rem 0; border-bottom: 1px solid var(--line); font-size: .86rem; color: var(--muted); }
.ciq-sysrow:last-child { border-bottom: 0; }
.ciq-sysrow strong { color: var(--text); font-size: 1rem; font-weight: 800; font-variant-numeric: tabular-nums; }

/* ---------- Feedback lists ---------- */
.ciq-feed { padding: .3rem 1.3rem; }
.ciq-feed-item { padding: .95rem 0; border-bottom: 1px solid var(--line); }
.ciq-feed-item:last-child { border-bottom: 0; }
.ciq-feed-meta { display: flex; flex-wrap: wrap; gap: .4rem; align-items: center; margin-bottom: .5rem; }
.ciq-feed-where { font-size: .78rem; color: var(--muted); margin-right: auto; font-weight: 600; }
p.ciq-feed-text { margin: 0 !important; font-size: .9rem !important; color: var(--soft); font-size: .9rem; line-height: 1.55; display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden; }
.ciq-bars { display: flex; flex-direction: column; gap: .95rem; margin-top: .6rem; }
.ciq-bars-row .top { display: flex; justify-content: space-between; gap: .8rem; font-size: .84rem; margin-bottom: .4rem; }
.ciq-bars-row .top b { color: var(--text); font-weight: 700; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.ciq-bars-row .top span { color: var(--muted); font-variant-numeric: tabular-nums; white-space: nowrap; }
.ciq-legend { display: flex; flex-wrap: wrap; gap: .9rem; margin-top: 1rem; font-size: .76rem; color: var(--muted); }
.ciq-legend span { display: inline-flex; align-items: center; gap: .4rem; }
.ciq-legend i { width: 9px; height: 9px; border-radius: 3px; background: var(--c); }

/* ---------- Consultation cards ---------- */
.ciq-consults { display: flex; flex-direction: column; gap: .9rem; }
.ciq-consult { padding: 1.2rem 1.35rem; border-radius: var(--radius); background: var(--card); border: 1px solid var(--line); border-top: 2px solid var(--teal); }
.ciq-consult-head { display: flex; justify-content: space-between; gap: 1rem; align-items: flex-start; }
.ciq-consult h3 { margin: 0; padding: 0; font-size: 1.08rem; font-weight: 800; color: var(--text); letter-spacing: -.01em; line-height: 1.3; }
.ciq-consult p { margin: .55rem 0 .95rem; color: var(--muted); font-size: .88rem; line-height: 1.55; }
.ciq-consult-foot { display: flex; justify-content: space-between; align-items: center; gap: 1rem; flex-wrap: wrap; margin-top: .9rem; padding-top: .8rem; border-top: 1px solid var(--line); font-size: .78rem; color: var(--muted); }

/* ---------- Insights ---------- */
.ciq-insights { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .8rem; }
@media (max-width: 800px) { .ciq-insights { grid-template-columns: 1fr; } }
.ciq-insight { display: flex; gap: .8rem; padding: .95rem 1.05rem; border-radius: 10px; background: rgba(148,163,184,.05); border: 1px solid var(--line); }
.ciq-insight-mark { width: 3px; border-radius: 3px; flex: none; background: linear-gradient(180deg, var(--teal), var(--blue)); }
.ciq-insight p { margin: 0; color: var(--soft); font-size: .9rem; line-height: 1.6; }
.ciq-insight strong { color: var(--text); font-weight: 700; }
.ciq-insights-wrap { padding: 1.2rem 1.3rem; border-radius: var(--radius); border: 1px solid var(--line);
  background: radial-gradient(600px 160px at 100% 0%, rgba(20,184,166,.1), transparent 70%), var(--card); }
.ciq-insights-wrap .head { display: flex; justify-content: space-between; align-items: center; margin-bottom: .9rem; }

/* ---------- Share rows / highlights / tables ---------- */
.ciq-share { display: flex; flex-direction: column; gap: 1.25rem; justify-content: center; height: 100%; }
.ciq-share-row .top { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: .45rem; }
.ciq-share-row .top span { font-size: .86rem; color: var(--soft); font-weight: 600; display: inline-flex; align-items: center; gap: .5rem; }
.ciq-share-row .top span i { width: 9px; height: 9px; border-radius: 50%; background: var(--c); }
.ciq-share-row .top b { font-size: 1.55rem; font-weight: 800; letter-spacing: -.02em; color: var(--text); font-variant-numeric: tabular-nums; }
.ciq-share-row small { display: block; margin-top: .35rem; color: var(--muted); font-size: .76rem; }
.ciq-highs { display: flex; flex-direction: column; gap: .8rem; }
.ciq-high { padding: 1rem 1.15rem; border-radius: var(--radius); background: var(--card); border: 1px solid var(--line); border-left: 3px solid var(--accent); }
.ciq-high .l { font-size: .78rem; font-weight: 700; color: var(--accent); }
.ciq-high .n { font-size: 1.12rem; font-weight: 800; color: var(--text); margin: .3rem 0 .15rem; letter-spacing: -.01em; overflow-wrap: anywhere; }
.ciq-high .d { font-size: .8rem; color: var(--muted); line-height: 1.45; }
.ciq-tablewrap { max-height: 440px; overflow: auto; border-radius: var(--radius); border: 1px solid var(--line); background: var(--card); }
table.ciq-table { width: 100%; border-collapse: collapse; font-size: .85rem; }
.ciq-table th { position: sticky; top: 0; background: var(--card-2); color: var(--muted); font-weight: 700; font-size: .76rem; text-align: left; padding: .75rem 1rem; border-bottom: 1px solid var(--line); white-space: nowrap; }
.ciq-table td { padding: .75rem 1rem; color: var(--soft); border-bottom: 1px solid var(--line); vertical-align: middle; }
.ciq-table tr:last-child td { border-bottom: 0; }
.ciq-table td.num, .ciq-table th.num { text-align: right; font-variant-numeric: tabular-nums; }
.ciq-table td.name { color: var(--text); font-weight: 700; max-width: 260px; overflow-wrap: anywhere; }
.ciq-table td.dist { min-width: 150px; }
.ciq-riskstats { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); border-radius: var(--radius); border: 1px solid var(--line); background: var(--card); overflow: hidden; border-top: 2px solid var(--neg); }
.ciq-riskstats > div { padding: 1.05rem 1.25rem; border-right: 1px solid var(--line); }
.ciq-riskstats > div:last-child { border-right: 0; }
.ciq-riskstats .l { font-size: .8rem; color: var(--muted); font-weight: 600; }
.ciq-riskstats .v { font-size: 2rem; font-weight: 800; color: var(--text); letter-spacing: -.03em; margin-top: .25rem; font-variant-numeric: tabular-nums; }
.ciq-riskstats .v small { font-size: .85rem; color: var(--muted); font-weight: 600; margin-left: .3rem; letter-spacing: 0; }
@media (max-width: 700px) { .ciq-riskstats { grid-template-columns: 1fr; } .ciq-riskstats > div { border-right: 0; border-bottom: 1px solid var(--line); } }

/* ---------- Prediction result + escalation cards ---------- */
.ciq-result { margin-top: 1rem; padding: 1.3rem 1.4rem; border-radius: var(--radius); background: var(--card-2); border: 1px solid var(--line-strong); }
.ciq-result-head { display: flex; justify-content: space-between; align-items: center; gap: 1rem; flex-wrap: wrap; margin-bottom: 1.1rem; }
.ciq-result-head .big { display: flex; align-items: center; gap: .8rem; }
.ciq-result-head .big b { font-size: 1.35rem; font-weight: 800; color: var(--text); letter-spacing: -.02em; }
.ciq-prob { display: grid; grid-template-columns: 78px 1fr 52px; align-items: center; gap: .8rem; margin: .55rem 0; font-size: .84rem; color: var(--soft); }
.ciq-prob .v { text-align: right; color: var(--text); font-weight: 700; font-variant-numeric: tabular-nums; }
.ciq-esc { display: flex; background: var(--card); border: 1px solid var(--line); border-radius: var(--radius); overflow: hidden; }
.ciq-esc-bar { width: 5px; flex: none; background: linear-gradient(180deg, #F43F5E, #BE123C); }
.ciq-esc-body { padding: 1.1rem 1.3rem 1.2rem; flex: 1; min-width: 0; }
.ciq-esc-head { display: flex; flex-wrap: wrap; align-items: center; gap: .45rem; margin-bottom: .8rem; }
.ciq-esc-meta { margin-left: auto; font-size: .76rem; color: var(--muted); }
.ciq-esc-reason { padding: .6rem .8rem; border-radius: 8px; background: rgba(244,63,94,.1); border: 1px solid rgba(244,63,94,.26); color: #FDA4AF; font-size: .84rem; font-weight: 600; line-height: 1.45; margin-bottom: .8rem; }
.ciq-esc-reason span { color: #FB7185; font-weight: 800; margin-right: .4rem; }
p.ciq-esc-comment { margin: 0 !important; font-size: .93rem !important; color: var(--soft); font-size: .93rem; line-height: 1.65; max-width: 100ch; overflow-wrap: anywhere; }
.ciq-stack-list { display: flex; flex-direction: column; gap: .9rem; }

/* ---------- Native widgets ---------- */
[data-testid="stWidgetLabel"] p { color: var(--soft); font-size: .84rem; font-weight: 600; }
[data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea,
[data-testid="stSelectbox"] [data-baseweb="select"] > div, [data-testid="stSelectbox"] div[role="combobox"] {
  background: var(--sidebar); border-color: var(--line-strong); border-radius: 10px; color: var(--text); }
[data-testid="stTextInput"] input:focus, [data-testid="stTextArea"] textarea:focus { border-color: var(--teal); box-shadow: 0 0 0 1px var(--teal); }
[data-testid="stTextInput"] input::placeholder, [data-testid="stTextArea"] textarea::placeholder { color: #64748B; opacity: 1; }
[data-testid="stTextInputRootElement"], [data-testid="stTextAreaRootElement"] { border-radius: 10px; border-color: var(--line-strong); background: var(--sidebar); }
button[data-testid^="stBaseButton-primary"] { background: linear-gradient(135deg, var(--teal), var(--blue)); border: 0; color: #fff; font-weight: 700; border-radius: 10px; padding: .55rem 1.3rem; box-shadow: 0 6px 18px rgba(20,184,166,.22); }
button[data-testid^="stBaseButton-primary"]:hover { filter: brightness(1.1); border: 0; color: #fff; }
button[data-testid^="stBaseButton-secondary"] { background: rgba(148,163,184,.08); border: 1px solid var(--line-strong); color: var(--text); border-radius: 10px; font-weight: 600; }
button[data-testid^="stBaseButton-secondary"]:hover { border-color: var(--teal); color: var(--text); background: rgba(20,184,166,.1); }
[data-testid="stFileUploaderDropzone"] { background: var(--sidebar); border: 1px dashed var(--line-strong); border-radius: var(--radius); }
[data-testid="stAlert"] { border-radius: var(--radius); border: 1px solid var(--line); }
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: var(--radius); overflow: hidden; }
[data-testid="stMetric"] { background: var(--card); border: 1px solid var(--line); border-radius: var(--radius); padding: 14px 16px; }
[data-testid="stPlotlyChart"] { border-radius: 8px; }
hr { border-color: var(--line); }
</style>
"""

# ---------------------------------------------------------------------------
# HTML helpers (every helper starting with `render_` RETURNS an HTML string;
# `show()` is the single place where HTML is written to the page)
# ---------------------------------------------------------------------------
ICONS = {
    "bars": '<line x1="12" y1="20" x2="12" y2="10"/><line x1="18" y1="20" x2="18" y2="4"/><line x1="6" y1="20" x2="6" y2="16"/>',
    "inbox": '<polyline points="22 12 16 12 14 15 10 15 8 12 2 12"/><path d="M5.45 5.11 2 12v6a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-6l-3.45-6.89A2 2 0 0 0 16.76 4H7.24a2 2 0 0 0-1.79 1.11z"/>',
    "message": '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
    "check": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    "layers": '<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/><path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/><path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "upload": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/>',
    "shield": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="m9 12 2 2 4-4"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    "tick": '<polyline points="20 6 9 17 4 12"/>',
}


def icon(name, size=18):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>'
    )


def esc(value):
    """Escape any dynamic database/user string for use inside custom HTML.

    Also collapses whitespace (a blank line would end a Markdown HTML block)
    and neutralises `$` so Streamlit never treats it as LaTeX.
    """
    text = re.sub(r"\s+", " ", "" if value is None else str(value))
    return html.escape(text, quote=True).replace("$", "&#36;")


def compact(markup):
    return "".join(line.strip() for line in markup.splitlines() if line.strip())


def show(markup):
    st.markdown(compact(markup), unsafe_allow_html=True)


def rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)}, {int(h[2:4], 16)}, {int(h[4:6], 16)}, {alpha})"


def md_escape(text):
    """Escape Markdown characters in user-provided text (section names, etc.)."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|>~$])", r"\\\1", str(text))


def md_to_html(text):
    """Convert build_insights() Markdown (`**bold**` plus md_escape escapes) to safe HTML."""
    out, buf, bold, i = [], [], False, 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            buf.append(text[i + 1])
            i += 2
            continue
        if text.startswith("**", i):
            out.append(esc("".join(buf)))
            buf = []
            out.append("</strong>" if bold else "<strong>")
            bold = not bold
            i += 2
            continue
        buf.append(ch)
        i += 1
    out.append(esc("".join(buf)))
    if bold:
        out.append("</strong>")
    return "".join(out)


def plural(n, word="comment"):
    return f"{n} {word}" + ("" if n == 1 else "s")


def verb(n, singular, plural_form):
    return singular if n == 1 else plural_form


def fmt_date(value):
    try:
        return pd.to_datetime(value).strftime("%d %b %Y")
    except Exception:
        return str(value) if value else ""


def render_badge(text, tone="slate", dot=False, ghost=False):
    cls = "ciq-badge ghost" if ghost else "ciq-badge"
    marker = "<i></i>" if dot else ""
    return f'<span class="{cls}" style="--t:{TONES[tone]};--tt:{TONE_TEXT[tone]}">{marker}{esc(text)}</span>'


def render_sentiment_badge(sentiment):
    if sentiment in SENTIMENT_TONE:
        return render_badge(sentiment, SENTIMENT_TONE[sentiment], dot=True)
    return render_badge("Not analysed", "slate", ghost=True)


def render_pill(text):
    return f'<span class="ciq-pill">{esc(text)}</span>'


def render_page_header(title, subtitle="", aside=""):
    sub = f"<p>{esc(subtitle)}</p>" if subtitle else ""
    return f'<div class="ciq-ph"><div><h1>{esc(title)}</h1>{sub}</div><div class="ciq-ph-aside">{aside}</div></div>'


def render_section_header(title, subtitle="", aside=""):
    sub = f"<p>{esc(subtitle)}</p>" if subtitle else ""
    return (
        f'<div class="ciq-sec"><div class="ciq-sec-head"><div class="ciq-sec-bar"></div>'
        f"<div><h2>{esc(title)}</h2>{sub}</div></div><div>{aside}</div></div>"
    )


def render_card_title(title, subtitle=""):
    sub = f'<p class="ciq-card-sub">{esc(subtitle)}</p>' if subtitle else ""
    return f'<div><div class="ciq-card-title">{esc(title)}</div>{sub}</div>'


def render_meter(fraction, color=TEAL):
    pct = max(0.0, min(1.0, float(fraction))) * 100
    return f'<div class="ciq-meter" style="--fill:{color}"><i style="width:{pct:.1f}%"></i></div>'


def render_split_bar(parts):
    """parts: list of (value, color). Zero-width parts are skipped."""
    total = sum(v for v, _ in parts)
    if total <= 0:
        return '<div class="ciq-stack"></div>'
    cells = "".join(
        f'<i style="width:{v * 100.0 / total:.2f}%;background:{c}"></i>' for v, c in parts if v > 0
    )
    return f'<div class="ciq-stack">{cells}</div>'


def render_kpi_card(label, value, hint="", tone="teal", icon_name="layers", visual=""):
    vis = f'<div class="ciq-kpi-visual">{visual}</div>' if visual else ""
    return (
        f'<div class="ciq-kpi" style="--accent:{TONES[tone]}">'
        f'<div class="ciq-kpi-top"><span class="ciq-kpi-label">{esc(label)}</span>'
        f'<span class="ciq-kpi-icon">{icon(icon_name, 16)}</span></div>'
        f'<div class="ciq-kpi-value">{esc(value)}</div><div class="ciq-kpi-hint">{esc(hint)}</div>{vis}</div>'
    )


def render_kpi_row(cards):
    return f'<div class="ciq-grid" style="--cols:{len(cards)}">{"".join(cards)}</div>'


def render_callout(kind, title, text=""):
    tone, icon_name = {
        "info": ("blue", "info"), "success": ("pos", "check"),
        "warning": ("amber", "alert"), "danger": ("neg", "alert"),
    }[kind]
    body = f"<span>{esc(text)}</span>" if text else ""
    return (
        f'<div class="ciq-callout" style="--t:{TONES[tone]}">{icon(icon_name, 18)}'
        f"<div><b>{esc(title)}</b>{body}</div></div>"
    )


def render_empty_state(title, text, icon_name="inbox", tone="teal"):
    return (
        f'<div class="ciq-empty" style="--t:{TONES[tone]}"><div class="ciq-empty-icon">{icon(icon_name, 22)}</div>'
        f"<b>{esc(title)}</b><span>{esc(text)}</span></div>"
    )


def render_feedback_item(record):
    flagged = bool(record.get("is_priority"))
    badges = render_sentiment_badge(record.get("sentiment"))
    if flagged:
        badges += render_badge("Priority", "neg")
    return (
        f'<div class="ciq-feed-item"><div class="ciq-feed-meta">'
        f'<span class="ciq-feed-where">{esc(record.get("consultation_title"))} / {esc(record.get("section_name"))}</span>'
        f'{badges}</div><p class="ciq-feed-text">{esc(record.get("comment"))}</p></div>'
    )


def render_prob_bars(probabilities):
    rows = []
    for s in SENTIMENTS:
        value = float(probabilities.get(s, 0))
        rows.append(
            f'<div class="ciq-prob"><span>{s}</span>'
            f'{render_meter(value, SENTIMENT_COLORS[s])}<span class="v">{value:.0%}</span></div>'
        )
    return "".join(rows)


def render_ring(fraction, color=TEAL, size=58):
    pct = max(0.0, min(1.0, float(fraction))) * 100
    return (
        f'<div style="width:{size}px;height:{size}px;border-radius:50%;'
        f"background:conic-gradient({color} {pct:.1f}%, rgba(148,163,184,.18) 0);"
        f'display:grid;place-items:center"><div style="width:{size - 14}px;height:{size - 14}px;'
        f'border-radius:50%;background:{CARD}"></div></div>'
    )


def card(name):
    """Bordered container with a stable CSS hook (`st-key-card-<name>`)."""
    try:
        return st.container(border=True, key=f"card-{name}")
    except TypeError:  # older Streamlit without container keys
        return st.container(border=True)


def show_chart(fig, key):
    st.plotly_chart(fig, key=key, theme=None, config={"displayModeBar": False}, **FILL)


st.markdown(GLOBAL_CSS, unsafe_allow_html=True)


@st.cache_resource
def get_model():
    return load_model()

try:
    model = get_model()
    model_error = None
except Exception as exc:
    model = None
    model_error = str(exc)

PAGES = ["Overview", "Consultations", "Submit Feedback", "Analytics", "Priority Review", "Feedback Explorer"]


def render_sidebar():
    """Brand header, styled radio navigation and model status pill."""
    with st.sidebar:
        show(
            '<div class="ciq-brand"><div class="ciq-brand-badge">' + icon("bars", 22) + "</div>"
            '<div><div class="ciq-brand-title">ConsultIQ</div>'
            '<div class="ciq-brand-sub">E-Consultation Feedback Analytics</div></div></div>'
        )
        selected = st.radio("Navigation", PAGES, label_visibility="collapsed")
        if model_error:
            dot, title, sub = TONES["neg"], "Model unavailable", "Run python ml/train_model.py"
        else:
            dot, title, sub = TONES["pos"], "Sentiment model ready", "Predictions are available"
        show(
            f'<div class="ciq-status"><span class="ciq-dot" style="--c:{dot}"></span>'
            f"<div><b>{esc(title)}</b><small>{esc(sub)}</small></div></div>"
        )
    return selected


page = render_sidebar()

consultations = get_consultations()

def analyze_and_store(feedback_id, comment):
    if model is None:
        raise RuntimeError("Model is not available. Train it using `python ml/train_model.py`.")
    sentiment, probabilities = predict_sentiment(comment, model)
    flagged, reason = detect_priority(comment, sentiment, probabilities)
    save_prediction(feedback_id, sentiment, probabilities, flagged, reason)
    return sentiment, probabilities, flagged, reason

def choose_consultation(label="Select consultation"):
    if not consultations:
        show(render_empty_state(
            "No consultations yet",
            "Create a consultation first, then come back to this page.",
            "layers",
        ))
        return None
    labels = {f'{c["title"]} (ID: {c["consultation_id"]})': c["consultation_id"] for c in consultations}
    selected = st.selectbox(label, list(labels.keys()))
    return labels[selected]

# ---------------------------------------------------------------------------
# Analytics page helpers
# ---------------------------------------------------------------------------
def prepare_analytics_frame(records):
    """Build a clean DataFrame from get_feedback() records.

    A comment counts as 'analysed' only if it has a valid sentiment label AND
    all three probabilities. Missing columns/values are handled safely.
    """
    df = pd.DataFrame(records)
    for column in EXPECTED_COLUMNS:
        if column not in df.columns:
            df[column] = None

    df["sentiment"] = df["sentiment"].apply(
        lambda v: v.strip().title() if isinstance(v, str) else None
    )
    for column in PROB_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["is_analysed"] = df["sentiment"].isin(SENTIMENTS) & df[PROB_COLUMNS].notna().all(axis=1)
    df["confidence"] = df[PROB_COLUMNS].max(axis=1).where(df["is_analysed"])
    df["is_priority"] = pd.to_numeric(df["is_priority"], errors="coerce").fillna(0).astype(int).astype(bool)
    df["priority_reason"] = df["priority_reason"].fillna("").astype(str)
    df["section_name"] = df["section_name"].fillna("Unspecified").astype(str)
    df["comment"] = df["comment"].fillna("").astype(str)
    df["created_dt"] = pd.to_datetime(df["created_at"], errors="coerce")
    return df


def style_fig(fig, title, height=340, legend=True):
    """Shared Plotly styling: transparent background, compact margins, top legend."""
    fig.update_layout(
        title=dict(text=title, x=0, xanchor="left", font=dict(size=15, color=TEXT)),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_STACK, color=MUTED, size=12),
        margin=dict(t=62, b=30, l=10, r=10),
        height=height,
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color=MUTED)),
        hoverlabel=dict(bgcolor=SIDEBAR_BG, bordercolor="rgba(148, 163, 184, 0.3)", font=dict(family=FONT_STACK, color=TEXT)),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor="rgba(148, 163, 184, 0.22)", tickfont=dict(color=MUTED), automargin=True)
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.12)", zeroline=False, tickfont=dict(color=MUTED), automargin=True)
    return fig


def whole_numbers(fig, axis, max_value):
    """Count axes: integer ticks only (no 0.5 / 1.5 comments), starting at zero."""
    update = fig.update_xaxes if axis == "x" else fig.update_yaxes
    update(tickformat="d", rangemode="tozero", **({"dtick": 1} if max_value <= 8 else {}))


def section_stats(analysed):
    """Per-section counts and percentages (over analysed comments only)."""
    rows = []
    for name, group in analysed.groupby("section_name"):
        total = len(group)
        row = {"section": name, "total": total}
        for sentiment in SENTIMENTS:
            count = int((group["sentiment"] == sentiment).sum())
            row[sentiment.lower()] = count
            row[f"{sentiment.lower()}_pct"] = count * 100.0 / total
        rows.append(row)
    stats = pd.DataFrame(rows)
    return stats.sort_values(["total", "section"], ascending=[False, True]).reset_index(drop=True)


def parse_priority_reasons(reasons):
    """Count risk terms / reason types from the stored priority_reason text."""
    counter = Counter()
    for reason in reasons:
        for part in str(reason).split(";"):
            part = part.strip()
            if not part:
                continue
            lowered = part.lower()
            if lowered.startswith("risk term"):
                for term in part.split(":", 1)[-1].split(","):
                    term = term.strip()
                    if term:
                        counter[term] += 1
            elif lowered.startswith("high negative"):
                counter["high negative probability"] += 1
            else:
                counter[part] += 1
    return counter


def keyword_chart(keywords, color, title):
    """Horizontal bar chart for extract_keywords() output (phrases solid, words lighter)."""
    keywords = sorted(keywords, key=lambda k: k["count"], reverse=True)
    fig = go.Figure(go.Bar(
        x=[k["count"] for k in keywords],
        y=[k["keyword"] for k in keywords],
        orientation="h",
        marker=dict(color=[color if k["type"] == "Phrase" else rgba(color, 0.55) for k in keywords]),
        customdata=[k["type"] for k in keywords],
        hovertemplate="%{y}<br>%{x} mentions (%{customdata})<extra></extra>",
    ))
    style_fig(fig, title, height=max(260, 30 * len(keywords) + 90), legend=False)
    fig.update_layout(yaxis=dict(autorange="reversed"), xaxis_title="Mentions", bargap=0.35)
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148, 163, 184, 0.12)")
    fig.update_yaxes(showgrid=False)
    whole_numbers(fig, "x", max(k["count"] for k in keywords))
    return fig


# ---------------------------------------------------------------------------
# Analytics page sections
# ---------------------------------------------------------------------------
def render_overall(df, analysed):
    total, n = len(df), len(analysed)
    unanalysed = total - n
    counts = {s: int((analysed["sentiment"] == s).sum()) for s in SENTIMENTS}
    avg_conf = analysed["confidence"].mean()

    show(render_section_header(
        "Overall sentiment",
        "How stakeholders feel across every analysed comment in this consultation.",
    ))
    show(render_kpi_row([
        render_kpi_card(
            "Total comments", total, f"{plural(n)} with a stored prediction", "blue", "inbox",
            render_split_bar([(n, TEAL), (unanalysed, "#334155")]),
        ),
        render_kpi_card(
            "Analysed comments", n, f"{n * 100.0 / total:.0f}% of all comments", "teal", "check",
            render_split_bar([(counts[s], SENTIMENT_COLORS[s]) for s in SENTIMENTS]),
        ),
        render_kpi_card(
            "Not yet analysed", unanalysed,
            "Excluded from every chart below" if unanalysed else "Every comment has a prediction",
            "violet", "clock",
        ),
        render_kpi_card(
            "Average confidence", f"{avg_conf:.1%}", "Mean of the highest class probability", "blue", "target",
            render_meter(avg_conf, BLUE),
        ),
    ]))
    if unanalysed:
        show(render_callout(
            "warning", "Some comments are not analysed",
            f"{plural(unanalysed)} {verb(unanalysed, 'has', 'have')} no stored prediction. They are excluded from every "
            "percentage and chart below.",
        ))

    left, right = st.columns([3, 2], gap="medium")
    with left:
        with card("overall-donut"):
            fig = go.Figure(go.Pie(
                labels=SENTIMENTS,
                values=[counts[s] for s in SENTIMENTS],
                hole=0.68,
                sort=False,
                marker=dict(colors=[SENTIMENT_COLORS[s] for s in SENTIMENTS], line=dict(color=CARD, width=3)),
                textinfo="none",
                hovertemplate="%{label}: %{value} comments (%{percent})<extra></extra>",
            ))
            style_fig(fig, "Sentiment distribution", height=340)
            fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.02, xanchor="center", x=0.5))
            fig.add_annotation(
                text=f"<b>{n}</b><br><span style='font-size:13px;color:{MUTED}'>analysed</span>",
                x=0.5, y=0.5, showarrow=False, font=dict(size=34, color=TEXT),
            )
            show_chart(fig, "overall_donut")
    with right:
        rows = "".join(
            f'<div class="ciq-share-row" style="--c:{SENTIMENT_COLORS[s]}"><div class="top">'
            f"<span><i></i>{s}</span><b>{counts[s] * 100.0 / n:.1f}%</b></div>"
            f"{render_meter(counts[s] / n, SENTIMENT_COLORS[s])}<small>{esc(plural(counts[s]))}</small></div>"
            for s in SENTIMENTS
        )
        show(
            '<div class="ciq-card" style="height:100%">'
            + render_card_title("Share of analysed comments", "Percentages use analysed comments only.")
            + f'<div class="ciq-share">{rows}</div></div>'
        )


def build_insights(analysed, sec_df, neg_keywords, priority_count, low_count):
    """Generate 4-6 insights strictly from the filtered records."""
    n = len(analysed)
    insights = []

    pos = int((analysed["sentiment"] == "Positive").sum())
    neg = int((analysed["sentiment"] == "Negative").sum())
    pos_pct, neg_pct = pos * 100.0 / n, neg * 100.0 / n
    if pos > neg:
        insights.append(f"Positive feedback ({pos_pct:.1f}%) outweighs negative ({neg_pct:.1f}%) across {plural(n)} analysed.")
    elif neg > pos:
        insights.append(f"Negative feedback ({neg_pct:.1f}%) outweighs positive ({pos_pct:.1f}%) across {plural(n)} analysed.")
    else:
        insights.append(f"Positive and negative feedback are evenly balanced ({pos_pct:.1f}% each) across {plural(n)} analysed.")

    top = sec_df.iloc[0]
    insights.append(
        f"**{md_escape(top['section'])}** received the most feedback: {plural(int(top['total']))} "
        f"({top['total'] * 100.0 / n:.1f}% of analysed)."
    )

    eligible = sec_df[sec_df["total"] >= MIN_SECTION_SAMPLE]
    if len(eligible) >= 2:
        worst = eligible.sort_values(["negative_pct", "negative", "total"], ascending=False).iloc[0]
        if worst["negative"] == 0:
            insights.append(f"No section with at least {MIN_SECTION_SAMPLE} analysed comments has negative feedback.")
        else:
            insights.append(
                f"Among sections with at least {MIN_SECTION_SAMPLE} analysed comments, "
                f"**{md_escape(worst['section'])}** has the highest negative share "
                f"({worst['negative_pct']:.1f}%, {int(worst['negative'])} of {int(worst['total'])})."
            )
    else:
        insights.append(
            f"Fewer than two sections have {MIN_SECTION_SAMPLE}+ analysed comments, "
            "so sections cannot be ranked reliably yet."
        )

    if neg_keywords:
        terms = ", ".join(k["keyword"] for k in sorted(neg_keywords, key=lambda k: k["count"], reverse=True)[:4])
        insights.append(f"Most frequent terms in negative comments: {terms}.")

    if priority_count:
        pri_sections = analysed[analysed["is_priority"]]["section_name"].value_counts()
        insights.append(
            f"{plural(priority_count)} ({priority_count * 100.0 / n:.1f}% of analysed) flagged for human review; "
            f"most are in **{md_escape(pri_sections.index[0])}** ({int(pri_sections.iloc[0])})."
        )
    else:
        insights.append("No comments were flagged for priority review.")

    if low_count:
        insights.append(
            f"{plural(low_count)} ({low_count * 100.0 / n:.1f}%) {verb(low_count, 'has', 'have')} model confidence below "
            f"{LOW_CONFIDENCE:.0%} and merit manual review."
        )
    else:
        insights.append(f"All analysed comments have model confidence of {LOW_CONFIDENCE:.0%} or higher.")

    return insights


def render_insights(insights):
    tiles = "".join(
        f'<div class="ciq-insight"><span class="ciq-insight-mark"></span><p>{md_to_html(text)}</p></div>'
        for text in insights
    )
    show(
        '<div class="ciq-insights-wrap"><div class="head">'
        + render_card_title("Automated key insights", "Generated only from this consultation's stored records.")
        + render_badge("Auto-generated", "teal", dot=True)
        + f'</div><div class="ciq-insights">{tiles}</div></div>'
    )


def render_trends(analysed):
    show(render_section_header(
        "Sentiment trends over time",
        "Daily volume for short periods, weekly volume once the data spans more than 30 days.",
    ))
    dated = analysed.dropna(subset=["created_dt"]).copy()
    missing = len(analysed) - len(dated)
    day = dated["created_dt"].dt.normalize()

    if day.nunique() < 2:
        show(render_empty_state(
            "Not enough dates for a trend yet",
            "Trend analysis needs feedback saved on at least two different dates "
            f"(found {day.nunique()}). Nothing is simulated, so the chart appears once more data exists.",
            "clock", "blue",
        ))
        return

    if (day.max() - day.min()).days <= 30:
        dated["bucket"], freq, bucket_label = day, "1D", "Day"
    else:
        dated["bucket"] = day - pd.to_timedelta(day.dt.dayofweek, unit="D")
        freq, bucket_label = "7D", "Week starting"

    counts = (
        dated.groupby(["bucket", "sentiment"]).size().unstack(fill_value=0)
        .reindex(columns=SENTIMENTS, fill_value=0)
    )
    counts = counts.reindex(pd.date_range(counts.index.min(), counts.index.max(), freq=freq), fill_value=0)

    with card("trend"):
        fig = go.Figure()
        fig.add_bar(
            x=counts.index, y=counts.sum(axis=1), name="Total volume",
            marker_color=rgba(ACCENT, 0.28), marker_line_width=0,
        )
        for s in SENTIMENTS:
            fig.add_scatter(
                x=counts.index, y=counts[s], name=s, mode="lines+markers",
                line=dict(color=SENTIMENT_COLORS[s], width=2.6),
                marker=dict(size=7, color=SENTIMENT_COLORS[s], line=dict(color=CARD, width=2)),
            )
        style_fig(fig, f"Feedback volume and sentiment by {bucket_label.split()[0].lower()}", height=380)
        fig.update_layout(hovermode="x unified", yaxis_title="Comments", xaxis_title=bucket_label, bargap=0.4)
        whole_numbers(fig, "y", int(counts.sum(axis=1).max()))
        show_chart(fig, "trend_chart")

    note = "Dates show when each comment was saved in ConsultIQ (CSV imports share their import time)."
    if missing:
        note += f" {plural(missing)} without a valid timestamp excluded."
    show(f'<div class="ciq-note">{esc(note)}</div>')


def render_highlight(label, name, detail, tone):
    return (
        f'<div class="ciq-high" style="--accent:{TONE_TEXT[tone]}"><div class="l">{esc(label)}</div>'
        f'<div class="n">{esc(name)}</div><div class="d">{esc(detail)}</div></div>'
    )


def render_section_table(sec_df):
    rows = []
    for r in sec_df.itertuples():
        low = r.total < MIN_SECTION_SAMPLE
        sample = render_badge(f"Low sample (<{MIN_SECTION_SAMPLE})", "amber") if low else render_badge("OK", "teal", dot=True)
        dist = render_split_bar([(r.positive, SENTIMENT_COLORS["Positive"]), (r.neutral, SENTIMENT_COLORS["Neutral"]), (r.negative, SENTIMENT_COLORS["Negative"])])
        rows.append(
            f'<tr><td class="name">{esc(r.section)}</td><td class="num">{r.total}</td><td class="dist">{dist}</td>'
            f'<td class="num">{r.positive} ({r.positive_pct:.0f}%)</td><td class="num">{r.neutral} ({r.neutral_pct:.0f}%)</td>'
            f'<td class="num">{r.negative} ({r.negative_pct:.0f}%)</td><td>{sample}</td></tr>'
        )
    head = (
        '<tr><th>Section</th><th class="num">Comments</th><th>Mix</th><th class="num">Positive</th>'
        '<th class="num">Neutral</th><th class="num">Negative</th><th>Sample</th></tr>'
    )
    return f'<div class="ciq-tablewrap"><table class="ciq-table"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table></div>'


def render_sections(sec_df):
    show(render_section_header(
        "Section-wise analysis",
        "Compare how each part of the consultation is being received.",
    ))

    eligible = sec_df[sec_df["total"] >= MIN_SECTION_SAMPLE]
    can_compare = len(eligible) >= 2
    top_volume = sec_df.iloc[0]

    left, right = st.columns([3, 2], gap="medium")
    with left:
        with card("section-chart"):
            fig = go.Figure()
            for s in SENTIMENTS:
                fig.add_bar(
                    y=sec_df["section"], x=sec_df[s.lower()], name=s, orientation="h",
                    marker_color=SENTIMENT_COLORS[s], marker_line_width=0,
                )
            style_fig(fig, "Sentiment by consultation section", height=max(320, 46 * len(sec_df) + 130))
            fig.update_layout(barmode="stack", xaxis_title="Comments", yaxis=dict(autorange="reversed"), bargap=0.38, legend=dict(traceorder="normal"))
            fig.update_xaxes(showgrid=True, gridcolor="rgba(148, 163, 184, 0.12)")
            fig.update_yaxes(showgrid=False)
            whole_numbers(fig, "x", int(sec_df["total"].max()))
            show_chart(fig, "section_chart")
    with right:
        highs = [render_highlight(
            "Highest volume", top_volume["section"], f"{plural(int(top_volume['total']))} analysed", "blue",
        )]
        if can_compare:
            neg_row = eligible.sort_values(["negative_pct", "negative", "total"], ascending=False).iloc[0]
            pos_row = eligible.sort_values(["positive_pct", "positive", "total"], ascending=False).iloc[0]
            highs.append(render_highlight(
                "Most negatively rated", neg_row["section"],
                f"{neg_row['negative_pct']:.1f}% negative · {int(neg_row['negative'])} of {int(neg_row['total'])}", "neg",
            ))
            highs.append(render_highlight(
                "Most positively rated", pos_row["section"],
                f"{pos_row['positive_pct']:.1f}% positive · {int(pos_row['positive'])} of {int(pos_row['total'])}", "pos",
            ))
        else:
            detail = f"Needs 2+ sections with {MIN_SECTION_SAMPLE}+ analysed comments"
            highs.append(render_highlight("Most negatively rated", "Not enough data", detail, "neg"))
            highs.append(render_highlight("Most positively rated", "Not enough data", detail, "pos"))
        show(f'<div class="ciq-highs">{"".join(highs)}</div>')

    show(render_section_table(sec_df))
    if (sec_df["total"] < MIN_SECTION_SAMPLE).any():
        show(
            f'<div class="ciq-note">Sections with fewer than {MIN_SECTION_SAMPLE} analysed comments are marked as low sample '
            "and are left out of the most negative / most positive rankings.</div>"
        )


def render_topics(analysed, pos_keywords, neg_keywords, pos_count, neg_count):
    show(render_section_header(
        "Positive and negative topics",
        "Keywords come from simple word and phrase frequency counts (stop words removed). "
        "This is frequency-based keyword extraction, not topic modelling.",
        aside=render_badge("Solid bars: phrases", "slate") + " " + render_badge("Light bars: single words", "slate"),
    ))
    left, right = st.columns(2, gap="medium")
    for column, label, keywords, count, color in (
        (left, "Positive", pos_keywords, pos_count, SENTIMENT_COLORS["Positive"]),
        (right, "Negative", neg_keywords, neg_count, SENTIMENT_COLORS["Negative"]),
    ):
        with column:
            if count == 0:
                show(render_empty_state(
                    f"No {label.lower()} comments",
                    f"There are no {label.lower()} comments in this consultation.", "message", SENTIMENT_TONE[label],
                ))
                continue
            if count < 5:
                show(render_callout(
                    "warning", f"Only {count} {label.lower()} {verb(count, 'comment', 'comments')}",
                    "Treat these keywords with caution.",
                ))
            if keywords:
                with card(f"keywords-{label.lower()}"):
                    show_chart(
                        keyword_chart(keywords, color, f"Top terms in {label.lower()} comments ({count})"),
                        f"keywords_{label}",
                    )
            else:
                show(render_callout(
                    "info", "Not enough text", f"Not enough text in {label.lower()} comments to extract keywords.",
                ))


def render_priority(analysed):
    show(render_section_header(
        "Priority and risk analysis",
        "Where flagged comments concentrate and which risk terms triggered them.",
    ))
    n = len(analysed)
    pri = analysed[analysed["is_priority"]]

    show(
        '<div class="ciq-riskstats">'
        f'<div><div class="l">Priority comments</div><div class="v">{len(pri)}</div></div>'
        f'<div><div class="l">Share of analysed</div><div class="v">{len(pri) * 100.0 / n:.1f}%</div></div>'
        f'<div><div class="l">Sections affected</div><div class="v">{pri["section_name"].nunique()}</div></div>'
        "</div>"
    )
    show(render_callout(
        "info", "Decision support, not diagnosis",
        "Priority flags are decision-support signals for human review. They are not confirmed emergencies.",
    ))
    if pri.empty:
        show(render_empty_state(
            "No comments are flagged", "No comments are currently flagged for review.", "shield", "pos",
        ))
        return

    by_section = pri["section_name"].value_counts()
    reasons = parse_priority_reasons(pri["priority_reason"]).most_common(8)

    left, right = st.columns(2, gap="medium")
    with left:
        with card("priority-sections"):
            fig = go.Figure(go.Bar(x=by_section.index, y=by_section.values, marker_color=VIOLET, marker_line_width=0))
            style_fig(fig, "Priority comments by section", height=320, legend=False)
            fig.update_layout(yaxis_title="Comments", bargap=0.45)
            whole_numbers(fig, "y", int(by_section.max()))
            show_chart(fig, "priority_by_section")
    with right:
        if reasons:
            with card("priority-reasons"):
                fig = go.Figure(go.Bar(
                    x=[count for _, count in reasons], y=[term for term, _ in reasons],
                    orientation="h", marker_color=SENTIMENT_COLORS["Negative"], marker_line_width=0,
                ))
                style_fig(fig, "Most common risk terms / reasons", height=320, legend=False)
                fig.update_layout(yaxis=dict(autorange="reversed"), xaxis_title="Comments", bargap=0.4)
                fig.update_xaxes(showgrid=True, gridcolor="rgba(148, 163, 184, 0.12)")
                fig.update_yaxes(showgrid=False)
                whole_numbers(fig, "x", max(count for _, count in reasons))
                show_chart(fig, "priority_reasons")
        else:
            show(render_empty_state(
                "No reasons stored", "No priority reasons were stored for these comments.", "info", "blue",
            ))

    show(render_card_title("Highest negative probability among flagged comments"))
    top = pri.sort_values("negative_probability", ascending=False).head(5)
    table = pd.DataFrame({
        "Section": top["section_name"],
        "Sentiment": top["sentiment"],
        "Negative probability": top["negative_probability"] * 100,
        "Comment": top["comment"],
        "Reason": top["priority_reason"],
    })
    st.dataframe(
        table, hide_index=True, **FILL,
        column_config={"Negative probability": st.column_config.ProgressColumn(
            "Negative probability", format="%.0f%%", min_value=0, max_value=100,
        )},
    )


def render_confidence(analysed):
    show(render_section_header(
        "Model confidence",
        "How sure the model was about each stored prediction.",
    ))
    n = len(analysed)
    conf = analysed["confidence"]
    low_mask = conf < LOW_CONFIDENCE
    high_mask = conf > HIGH_CONFIDENCE
    moderate_mask = ~low_mask & ~high_mask
    low_count = int(low_mask.sum())
    high_share = high_mask.sum() / n

    show(render_kpi_row([
        render_kpi_card(
            "Average confidence", f"{conf.mean():.1%}", "Highest class probability, averaged", "blue", "target",
            render_meter(conf.mean(), BLUE),
        ),
        render_kpi_card(
            "Low-confidence comments", low_count, f"Confidence below {LOW_CONFIDENCE:.0%}", "violet", "alert",
            render_meter(low_count / n, VIOLET),
        ),
        render_kpi_card(
            "High-confidence share", f"{high_share * 100.0:.1f}%", f"Confidence above {HIGH_CONFIDENCE:.0%}", "teal", "check",
            render_meter(high_share, TEAL),
        ),
    ]))

    left, right = st.columns([2, 3], gap="medium")
    with left:
        with card("confidence-chart"):
            labels = ["Low (<60%)", "Moderate (60–80%)", "High (>80%)"]
            values = [low_count, int(moderate_mask.sum()), int(high_mask.sum())]
            fig = go.Figure(go.Bar(
                x=labels, y=values, marker_color=[VIOLET, BLUE, TEAL], marker_line_width=0,
                text=values, textposition="outside", textfont=dict(color=TEXT),
                hovertemplate="%{x}: %{y} comments<extra></extra>",
            ))
            style_fig(fig, "Confidence distribution", height=340, legend=False)
            fig.update_layout(yaxis_title="Comments", bargap=0.4)
            fig.update_yaxes(range=[0, max(values) * 1.18 + 1])
            whole_numbers(fig, "y", max(values))
            show_chart(fig, "confidence_chart")
    with right:
        show(render_card_title("Low-confidence comments worth a manual check"))
        if low_count == 0:
            show(render_empty_state(
                "Every prediction is confident", f"No comments are below {LOW_CONFIDENCE:.0%} confidence.", "check", "pos",
            ))
        else:
            low = analysed[low_mask].sort_values("confidence").head(10)
            table = pd.DataFrame({
                "Section": low["section_name"],
                "Predicted": low["sentiment"],
                "Confidence": low["confidence"] * 100,
                "Comment": low["comment"],
            })
            st.dataframe(
                table, hide_index=True, **FILL,
                column_config={"Confidence": st.column_config.ProgressColumn(
                    "Confidence", format="%.0f%%", min_value=0, max_value=100,
                )},
            )
            if low_count > 10:
                show(f'<div class="ciq-note">Showing the 10 lowest of {low_count}.</div>')
    show('<div class="ciq-note">Confidence is the highest of the three stored class probabilities. Stored predictions are not changed.</div>')


def render_analytics(consultation_id):
    records = get_feedback(consultation_id=consultation_id)
    if not records:
        show(render_empty_state(
            "No feedback for this consultation yet",
            "Submit a comment or import a CSV on the Submit Feedback page and the analysis will appear here.",
            "inbox",
        ))
        return

    df = prepare_analytics_frame(records)
    analysed = df[df["is_analysed"]].copy()
    if analysed.empty:
        show(render_kpi_row([render_kpi_card("Total comments", len(df), "", "blue", "inbox")]))
        show(render_callout(
            "warning", "Nothing to analyse yet",
            "None of these comments have a stored prediction yet, so there is nothing to analyse.",
        ))
        return

    n = len(analysed)
    sec_df = section_stats(analysed)
    pos_comments = analysed.loc[analysed["sentiment"] == "Positive", "comment"].tolist()
    neg_comments = analysed.loc[analysed["sentiment"] == "Negative", "comment"].tolist()
    pos_keywords = extract_keywords(pos_comments, limit=10) if pos_comments else []
    neg_keywords = extract_keywords(neg_comments, limit=10) if neg_comments else []
    priority_count = int(analysed["is_priority"].sum())
    low_count = int((analysed["confidence"] < LOW_CONFIDENCE).sum())

    render_overall(df, analysed)
    show('<div style="height:.9rem"></div>')
    render_insights(build_insights(analysed, sec_df, neg_keywords, priority_count, low_count))

    render_trends(analysed)
    render_sections(sec_df)
    render_topics(analysed, pos_keywords, neg_keywords, len(pos_comments), len(neg_comments))
    render_priority(analysed)
    render_confidence(analysed)


# ---------------------------------------------------------------------------
# Page helpers
# ---------------------------------------------------------------------------
def flash(kind, title, text=""):
    """Queue a callout to display after the next rerun (used after creating a consultation)."""
    st.session_state["_flash"] = (kind, title, text)


def show_flash():
    item = st.session_state.pop("_flash", None)
    if item:
        show(render_callout(*item))


def find_consultation(consultation_id):
    return next((c for c in consultations if c["consultation_id"] == consultation_id), None)


def render_consultation_context(consultation_id):
    """ID / status / section-count badges for the selected consultation."""
    c = find_consultation(consultation_id)
    if not c:
        return ""
    n_sections = len(get_sections(consultation_id))
    return (
        '<div class="ciq-pills" style="justify-content:flex-end;padding-top:1.7rem">'
        + render_badge(f"ID {c['consultation_id']}", "blue")
        + render_badge(c.get("status") or "Active", "teal", dot=True)
        + render_badge(plural(n_sections, "section"), "slate")
        + "</div>"
    )


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_overview():
    show(render_page_header(
        "Overview",
        "Analyse stakeholder feedback and identify recurring concerns from e-consultations.",
    ))
    records = get_feedback()
    total = len(records)
    labelled = [r for r in records if r["sentiment"]]
    priority_count = sum(int(r["is_priority"] or 0) for r in records)
    active = sum(1 for c in consultations if str(c.get("status") or "Active").lower() == "active")
    awaiting = total - len(labelled)
    with_feedback = len({r["consultation_id"] for r in records})

    # --- Hero: quick start + live system status ---
    steps = [
        ("Create a consultation", "Define the topic and the sections people will comment on.", bool(consultations)),
        ("Add feedback", "Type a comment or import a CSV. Each one is analysed when saved.", total > 0),
        ("Review the insights", "Open Analytics, Priority Review and the Feedback Explorer.", len(labelled) > 0),
    ]
    current = next((i for i, s in enumerate(steps) if not s[2]), len(steps))
    step_html = ""
    for i, (title, text, done) in enumerate(steps):
        state = "done" if done else ("current" if i == current else "")
        marker = icon("tick", 14) if done else str(i + 1)
        tag = render_badge("Next", "blue") if i == current else ""
        step_html += (
            f'<div class="ciq-step {state}"><span class="ciq-step-n">{marker}</span>'
            f"<div><b>{esc(title)}</b><small>{esc(text)}</small></div>{tag}</div>"
        )
    model_badge = (
        render_badge("Unavailable", "neg", dot=True) if model_error else render_badge("Ready", "pos", dot=True)
    )
    show(
        '<div class="ciq-hero"><div>'
        "<h1>Welcome to ConsultIQ</h1>"
        "<p>ConsultIQ turns open-ended consultation feedback into sentiment, recurring themes and priority flags your team can act on.</p>"
        f'<div class="ciq-steps">{step_html}</div></div>'
        '<div class="ciq-sysbox">' + render_card_title("System status", "Live from your database.")
        + f'<div class="ciq-sysrow"><span>Sentiment model</span>{model_badge}</div>'
        f'<div class="ciq-sysrow"><span>Consultations</span><strong>{len(consultations)}</strong></div>'
        f'<div class="ciq-sysrow"><span>Feedback records</span><strong>{total}</strong></div>'
        f'<div class="ciq-sysrow"><span>Awaiting analysis</span><strong>{awaiting}</strong></div>'
        "</div></div>"
    )

    # --- KPI cards ---
    coverage = len(labelled) / total if total else 0
    show(render_kpi_row([
        render_kpi_card(
            "Total feedback", total,
            f"Across {plural(with_feedback, 'consultation')}" if total else "Nothing submitted yet",
            "blue", "message",
        ),
        render_kpi_card(
            "Analysed comments", len(labelled),
            f"{coverage:.0%} of all feedback" if total else "Appears after the first submission",
            "teal", "check", render_meter(coverage, TEAL),
        ),
        render_kpi_card(
            "Priority escalations", priority_count,
            f"{priority_count * 100.0 / len(labelled):.1f}% of analysed" if labelled else "No analysed comments yet",
            "neg", "alert",
        ),
        render_kpi_card(
            "Active consultations", active, f"{len(consultations)} in total", "violet", "layers",
        ),
    ]))

    if not records:
        show(render_empty_state(
            "No feedback yet",
            "No feedback yet. Create a consultation and submit feedback to get started.",
            "inbox",
        ))
    else:
        left, right = st.columns([3, 2], gap="medium")
        with left:
            show(render_card_title("Recent feedback", "The latest comments across all consultations."))
            show('<div class="ciq-card ciq-feed">' + "".join(render_feedback_item(r) for r in records[:8]) + "</div>")
        with right:
            counts = {s: sum(1 for r in labelled if str(r["sentiment"]).strip().title() == s) for s in SENTIMENTS}
            show(render_card_title("Sentiment mix", "All analysed comments."))
            with card("overview-mix"):
                if sum(counts.values()):
                    fig = go.Figure(go.Pie(
                        labels=SENTIMENTS, values=[counts[s] for s in SENTIMENTS], hole=0.7, sort=False, textinfo="none",
                        marker=dict(colors=[SENTIMENT_COLORS[s] for s in SENTIMENTS], line=dict(color=CARD, width=3)),
                        hovertemplate="%{label}: %{value} comments (%{percent})<extra></extra>",
                    ))
                    style_fig(fig, "", height=250)
                    fig.update_layout(
                        title=None, margin=dict(t=10, b=40, l=10, r=10),
                        legend=dict(orientation="h", yanchor="top", y=-0.02, xanchor="center", x=0.5),
                    )
                    fig.add_annotation(
                        text=f"<b>{sum(counts.values())}</b><br><span style='font-size:12px;color:{MUTED}'>analysed</span>",
                        x=0.5, y=0.5, showarrow=False, font=dict(size=28, color=TEXT),
                    )
                    show_chart(fig, "overview_donut")
                else:
                    show(render_empty_state("No predictions yet", "Sentiment appears once comments are analysed.", "clock", "blue"))

            groups = {}
            for r in records:
                g = groups.setdefault(r["consultation_id"], {"title": r["consultation_title"], "n": 0, **{s: 0 for s in SENTIMENTS}, "none": 0})
                g["n"] += 1
                label = str(r["sentiment"]).strip().title() if r["sentiment"] else None
                g[label if label in SENTIMENTS else "none"] += 1
            top_groups = sorted(groups.values(), key=lambda g: g["n"], reverse=True)[:5]
            rows = "".join(
                f'<div class="ciq-bars-row"><div class="top"><b>{esc(g["title"])}</b><span>{plural(g["n"])}</span></div>'
                + render_split_bar([(g[s], SENTIMENT_COLORS[s]) for s in SENTIMENTS] + [(g["none"], "#334155")]) + "</div>"
                for g in top_groups
            )
            legend = "".join(
                f'<span><i style="--c:{c}"></i>{label}</span>'
                for label, c in [*SENTIMENT_COLORS.items(), ("Not analysed", "#334155")]
            )
            show(
                '<div class="ciq-card">' + render_card_title("Feedback by consultation", "Top consultations by volume.")
                + f'<div class="ciq-bars">{rows}</div><div class="ciq-legend">{legend}</div></div>'
            )
    show('<div class="ciq-note">Priority flags are intended to support administrator review, not confirm emergencies.</div>')


def page_consultations():
    show(render_page_header(
        "Consultations",
        "Create a consultation, define its sections, then collect feedback against each one.",
        render_badge(plural(len(consultations), "consultation"), "teal", dot=True),
    ))
    show_flash()
    left, right = st.columns([2, 3], gap="large")
    with left:
        with st.form("create_consultation"):
            show(render_card_title("Create consultation", "Sections organise the feedback you collect."))
            title = st.text_input("Consultation title", placeholder="Proposed City Infrastructure Improvements")
            description = st.text_area("Description")
            sections_text = st.text_input(
                "Sections (comma-separated)",
                placeholder="Road Infrastructure, Public Transport, Pedestrian Safety"
            )
            submitted = st.form_submit_button("Create consultation", type="primary")
            if submitted:
                try:
                    consultation_id = create_consultation(
                        title, description, sections_text.split(",")
                    )
                    flash("success", "Consultation created", f"Consultation created successfully. ID: {consultation_id}")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

    with right:
        show(render_card_title("Existing consultations", "Newest first."))
        if consultations:
            cards = []
            for c in consultations:
                secs = get_sections(c["consultation_id"])
                pills = "".join(render_pill(s["section_name"]) for s in secs) or '<span class="ciq-note">No sections</span>'
                cards.append(
                    '<div class="ciq-consult"><div class="ciq-consult-head">'
                    f'<h3>{esc(c["title"])}</h3><div class="ciq-pills" style="flex:none">'
                    + render_badge(f"ID {c['consultation_id']}", "blue")
                    + render_badge(c.get("status") or "Active", "teal", dot=True)
                    + "</div></div>"
                    f'<p>{esc(c["description"] or "No description provided.")}</p>'
                    f'<div class="ciq-pills">{pills}</div>'
                    f'<div class="ciq-consult-foot"><span>{esc(plural(len(secs), "section"))}</span>'
                    f'<span>Created {esc(fmt_date(c.get("created_at")))}</span></div></div>'
                )
            show(f'<div class="ciq-consults">{"".join(cards)}</div>')
        else:
            show(render_empty_state(
                "No consultations have been created",
                "Use the form to add your first consultation and its sections.", "layers",
            ))


def render_prediction_result(sentiment, probs, flagged, reason):
    confidence = max(float(v) for v in probs.values())
    show(
        '<div class="ciq-result"><div class="ciq-result-head"><div>'
        '<div class="ciq-label">Predicted sentiment</div>'
        f'<div class="big">{render_sentiment_badge(str(sentiment))}<b>{confidence:.0%} confidence</b></div></div>'
        + render_badge("Feedback saved", "teal", dot=True) + "</div>"
        '<div class="ciq-label">Prediction probabilities</div>'
        + render_prob_bars(probs) + "</div>"
    )
    if flagged:
        show(render_callout("danger", "Flagged for review", reason))
    else:
        show(render_callout("success", "No priority signals", "No risk terms or high negative probability were detected."))


def page_submit():
    show(render_page_header(
        "Submit feedback",
        "Add a single comment or import many at once. Every comment is analysed as soon as it is saved.",
    ))
    if not consultations:
        show(render_empty_state("No consultations yet", "Create a consultation first, then submit feedback to it.", "layers"))
        return

    with card("toolbar-submit"):
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            consultation_id = choose_consultation()
        section_names = [s["section_name"] for s in get_sections(consultation_id)]
        with c2:
            if section_names:
                section_name = st.selectbox("Consultation section", section_names)
    if not section_names:
        show(render_callout("warning", "No sections", "Add a section to this consultation first."))
        return

    left, right = st.columns([3, 2], gap="medium")
    with left:
        with st.form("single_feedback"):
            show(render_card_title("Individual feedback", f"Your comment will be filed under {section_name}."))
            comment = st.text_area("Your feedback", height=150, placeholder="Type or paste the stakeholder's comment here")
            send = st.form_submit_button("Submit and analyse", type="primary")
        if send:
            try:
                if not comment.strip():
                    raise ValueError("Please enter a comment.")
                feedback_id = add_feedback(
                    get_section_id(consultation_id, section_name), comment, "Manual"
                )
                sentiment, probs, flagged, reason = analyze_and_store(feedback_id, comment)
                render_prediction_result(sentiment, probs, flagged, reason)
            except Exception as exc:
                st.error(str(exc))

    with right:
        with card("bulk-upload"):
            show(
                render_card_title("Bulk CSV upload", "Import many comments at once; each row is analysed on import.")
                + '<div class="ciq-label">Required columns</div>'
                f'<div class="ciq-pills">{render_pill("section")}{render_pill("comment")}</div>'
                '<div class="ciq-note" style="margin:.6rem 0 .8rem">Section names must match the selected consultation.</div>'
            )
            uploaded = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")
            if uploaded is not None and st.button("Import and analyse CSV", type="primary"):
                try:
                    df = pd.read_csv(uploaded)
                    if not {"section", "comment"}.issubset(df.columns):
                        raise ValueError("CSV must contain section and comment columns.")
                    imported, skipped = 0, 0
                    for _, row in df.iterrows():
                        section = str(row["section"]).strip()
                        comment = str(row["comment"]).strip()
                        section_id = get_section_id(consultation_id, section)
                        if not section_id or not comment or comment.lower() == "nan":
                            skipped += 1
                            continue
                        feedback_id = add_feedback(section_id, comment, "CSV")
                        analyze_and_store(feedback_id, comment)
                        imported += 1
                    show(render_callout(
                        "success", "Import complete",
                        f"Imported and analysed {imported} comments. Skipped {skipped} invalid or unmatched rows.",
                    ))
                except Exception as exc:
                    st.error(f"Import failed: {exc}")

    recent = get_feedback(consultation_id=consultation_id)[:5]
    if recent:
        show(render_card_title("Recent submissions", "The latest comments in this consultation."))
        show('<div class="ciq-card ciq-feed">' + "".join(render_feedback_item(r) for r in recent) + "</div>")


def page_analytics():
    show(render_page_header(
        "Feedback analytics",
        "Sentiment, trends, sections, topics, priority signals and model confidence for one consultation.",
    ))
    if not consultations:
        show(render_empty_state("No consultations yet", "Create a consultation first, then come back to this page.", "layers"))
        return
    with card("toolbar-analytics"):
        c1, c2 = st.columns([3, 2], gap="medium")
        with c1:
            consultation_id = choose_consultation()
        with c2:
            show(render_consultation_context(consultation_id))
    render_analytics(consultation_id)


def render_escalation(item):
    prob = item.get("negative_probability")
    prob_badge = ""
    if prob is not None and pd.notna(prob):
        prob_badge = render_badge(f"Negative {float(prob):.0%}", "neg")
    meta = " · ".join(
        part for part in (f"#{item.get('feedback_id')}", fmt_date(item.get("created_at")), item.get("source") or "") if part
    )
    reason = item.get("priority_reason") or "Flagged for review"
    return (
        '<div class="ciq-esc"><div class="ciq-esc-bar"></div><div class="ciq-esc-body"><div class="ciq-esc-head">'
        + render_pill(item.get("section_name")) + render_sentiment_badge(item.get("sentiment")) + prob_badge
        + f'<span class="ciq-esc-meta">{esc(meta)}</span></div>'
        f'<div class="ciq-esc-reason"><span>Why flagged</span>{esc(reason)}</div>'
        f'<p class="ciq-esc-comment">{esc(item.get("comment"))}</p></div></div>'
    )


def page_priority():
    show(render_page_header(
        "Priority review",
        "Comments the system flagged for a human to read first. Flags support review; they do not confirm emergencies.",
    ))
    if not consultations:
        show(render_empty_state("No consultations yet", "Create a consultation first, then come back to this page.", "layers"))
        return
    with card("toolbar-priority"):
        c1, c2 = st.columns([3, 2], gap="medium")
        with c1:
            consultation_id = choose_consultation()
        with c2:
            show(render_consultation_context(consultation_id))

    records = get_feedback(consultation_id=consultation_id)
    flagged = [r for r in records if r["is_priority"]]
    probs = [float(r["negative_probability"]) for r in flagged if r.get("negative_probability") is not None]
    show(render_kpi_row([
        render_kpi_card("Comments flagged for review", len(flagged), "In this consultation", "neg", "alert"),
        render_kpi_card(
            "Share of feedback", f"{len(flagged) * 100.0 / len(records):.1f}%" if records else "—",
            f"{plural(len(records))} in total", "violet", "layers",
            render_meter(len(flagged) / len(records), VIOLET) if records else "",
        ),
        render_kpi_card(
            "Sections affected", len({r["section_name"] for r in flagged}), "Sections with at least one flag", "blue", "target",
        ),
        render_kpi_card(
            "Highest negative probability", f"{max(probs):.0%}" if probs else "—", "Among flagged comments", "neg", "shield",
            render_meter(max(probs), SENTIMENT_COLORS["Negative"]) if probs else "",
        ),
    ]))
    if flagged:
        show('<div class="ciq-stack-list">' + "".join(render_escalation(item) for item in flagged) + "</div>")
    else:
        show(render_empty_state(
            "Nothing needs review right now", "No comments are currently flagged for review.", "shield", "pos",
        ))


def sentiment_cell_style(value):
    if value in SENTIMENT_TONE:
        tone = SENTIMENT_TONE[value]
        return f"color: {TONE_TEXT[tone]}; font-weight: 700; background-color: {rgba(TONES[tone], 0.16)}"
    return f"color: {MUTED}"


def priority_cell_style(value):
    if value == "Flagged":
        return f"color: {TONE_TEXT['neg']}; font-weight: 700; background-color: {rgba(TONES['neg'], 0.16)}"
    return f"color: {MUTED}"


def page_explorer():
    show(render_page_header(
        "Feedback explorer",
        "Filter every comment in a consultation by section, sentiment or keyword.",
    ))
    if not consultations:
        show(render_empty_state("No consultations yet", "Create a consultation first, then come back to this page.", "layers"))
        return

    with card("toolbar-explorer"):
        c1, c2, c3, c4 = st.columns([2.6, 2, 1.3, 2], gap="medium")
        with c1:
            consultation_id = choose_consultation("Consultation")
        sections = get_sections(consultation_id)
        with c2:
            options = ["All sections"] + [s["section_name"] for s in sections]
            chosen = st.selectbox("Section", options)
        section_id = None
        if chosen != "All sections":
            section_id = get_section_id(consultation_id, chosen)
        records = get_feedback(consultation_id=consultation_id, section_id=section_id)
        df = pd.DataFrame(records)
        has_data = not df.empty
        with c3:
            sentiment_options = ["All"] + (sorted(df["sentiment"].dropna().unique().tolist()) if has_data else [])
            sentiment_filter = st.selectbox("Sentiment", sentiment_options, disabled=not has_data)
        with c4:
            search = st.text_input("Keyword search", placeholder="Search comment text", disabled=not has_data)

    if has_data:
        if sentiment_filter != "All":
            df = df[df["sentiment"] == sentiment_filter]
        if search:
            df = df[df["comment"].str.contains(search, case=False, na=False, regex=False)]
    if not has_data or df.empty:
        show(render_empty_state(
            "No matching feedback found", "Try a different section, sentiment or keyword.", "inbox",
        ))
        return

    # Summary strip: how many rows match and how they split by sentiment
    labels = df["sentiment"].apply(lambda v: v if v in SENTIMENT_TONE else None)
    parts = [(int((labels == s).sum()), s) for s in SENTIMENTS]
    flagged_n = int(pd.to_numeric(df["is_priority"], errors="coerce").fillna(0).astype(int).sum())
    show(
        '<div class="ciq-card" style="padding:.9rem 1.2rem;display:flex;align-items:center;gap:1.1rem;flex-wrap:wrap">'
        f'<b style="color:{TEXT};font-size:.95rem">{len(df)} of {len(records)} comments</b>'
        '<div style="flex:1;min-width:160px">'
        + render_split_bar([(n, SENTIMENT_COLORS[s]) for n, s in parts] + [(len(df) - int(labels.notna().sum()), "#334155")])
        + "</div><div class='ciq-pills'>"
        + "".join(render_badge(f"{s} {n}", SENTIMENT_TONE[s], dot=True) for n, s in parts if n)
        + (render_badge(f"Priority {flagged_n}", "neg") if flagged_n else "")
        + "</div></div>"
    )

    view = df[["created_at", "section_name", "comment", "sentiment", "is_priority", "priority_reason"]].copy()
    stamp = pd.to_datetime(view["created_at"], errors="coerce").dt.strftime("%d %b %Y, %H:%M")
    view["created_at"] = stamp.fillna(view["created_at"].astype(str))
    view["sentiment"] = view["sentiment"].where(view["sentiment"].isin(SENTIMENTS), "Not analysed")
    view["is_priority"] = view["is_priority"].apply(lambda v: "Flagged" if pd.notna(v) and int(v) else "—")
    view["priority_reason"] = view["priority_reason"].fillna("")
    view.columns = ["Date", "Section", "Comment", "Sentiment", "Priority", "Priority reason"]

    styler = view.style
    styler = (getattr(styler, "map", None) or styler.applymap)(sentiment_cell_style, subset=["Sentiment"])
    styler = (getattr(styler, "map", None) or styler.applymap)(priority_cell_style, subset=["Priority"])
    st.dataframe(
        styler, hide_index=True, height=min(640, 36 * (len(view) + 1) + 4), **FILL,
        column_config={
            "Date": st.column_config.TextColumn("Date", width="medium"),
            "Comment": st.column_config.TextColumn("Comment", width="large"),
            "Sentiment": st.column_config.TextColumn("Sentiment", width="small"),
            "Priority": st.column_config.TextColumn("Priority", width="small"),
        },
    )


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
if model_error:
    show(render_callout("danger", "The sentiment model has not been created yet.", "Train it with the command below, then reload."))
    st.code("python ml/train_model.py")
    st.caption(f"Details: {model_error}")

PAGE_RENDERERS = {
    "Overview": page_overview,
    "Consultations": page_consultations,
    "Submit Feedback": page_submit,
    "Analytics": page_analytics,
    "Priority Review": page_priority,
    "Feedback Explorer": page_explorer,
}
PAGE_RENDERERS[page]()
