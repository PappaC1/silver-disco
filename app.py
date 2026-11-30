import streamlit as st
import requests
import numpy as np
import pandas as pd
from scipy.stats import poisson
from datetime import datetime, timedelta
import difflib
import re

st.set_page_config(page_title="Soccer Challenge Hub", layout="centered")

API_KEY = st.secrets["FOOTBALL_DATA_KEY"]
HEADERS = {"X-Auth-Token": API_KEY}
BASE_URL = "https://api.football-data.org/v4"


@st.cache_data(ttl=3600)
def get_two_day_fixtures(start_date):
    d1 = start_date.strftime("%Y-%m-%d")
    d2 = (start_date + timedelta(days=2)).strftime("%Y-%m-%d")
    url = f"{BASE_URL}/matches"
    params = {"dateFrom": d1, "dateTo": d2}
    res = requests.get(url, headers=HEADERS, params=params)
    if res.status_code != 200:
        st.error(f"API Error ({res.status_code}): Check FOOTBALL_DATA_KEY in Secrets.")
        return []
    return res.json().get("matches", [])

@st.cache_data(ttl=86400)
def get_team_goal_rates(team_id, is_home):
    url = f"{BASE_URL}/teams/{team_id}/matches"
    params = {"status": "FINISHED", "limit": 12}
    res = requests.get(url, headers=HEADERS, params=params).json()
    matches = res.get("matches", [])

    scored, conceded = [], []
    for m in matches:
        home_match = m["homeTeam"]["id"] == team_id
        if is_home and not home_match:
            continue
        if not is_home and home_match:
            continue

        ft = m.get("score", {}).get("fullTime", {})
        gh, ga = ft.get("home"), ft.get("away")
        if gh is None or ga is None:
            continue

        if home_match:
            scored.append(gh)
            conceded.append(ga)
        else:
            scored.append(ga)
            conceded.append(gh)

    avg_scored = np.mean(scored) if scored else 1.25
    avg_conceded = np.mean(conceded) if conceded else 1.15
    return float(avg_scored), float(avg_conceded)

def predict_margins(home_xg, away_xg, max_goals=6):
    home_probs = [poisson.pmf(i, home_xg) for i in range(max_goals)]
    away_probs = [poisson.pmf(j, away_xg) for j in range(max_goals)]
    matrix = np.outer(home_probs, away_probs)

    margins = {
        "Home by 3+": 0.0, "Home by 2": 0.0, "Home by 1": 0.0,
        "Draw": 0.0,
        "Away by 1": 0.0, "Away by 2": 0.0, "Away by 3+": 0.0,
    }
    outcome_probs = {"Home": 0.0, "Draw": 0.0, "Away": 0.0}
    scorelines = []

    for h in range(max_goals):
        for a in range(max_goals):
            p = float(matrix[h, a])
            scorelines.append((f"{h}-{a}", p))
            diff = h - a
            if diff > 0:
                outcome_probs["Home"] += p
            elif diff == 0:
                outcome_probs["Draw"] += p
            else:
                outcome_probs["Away"] += p

            if diff >= 3:
                margins["Home by 3+"] += p
            elif diff == 2:
                margins["Home by 2"] += p
            elif diff == 1:
                margins["Home by 1"] += p
            elif diff == 0:
                margins["Draw"] += p
            elif diff == -1:
                margins["Away by 1"] += p
            elif diff == -2:
                margins["Away by 2"] += p
            else:
                margins["Away by 3+"] += p

    top_scores = sorted(scorelines, key=lambda x: x[1], reverse=True)[:3]
    return margins, top_scores, outcome_probs

def filter_challenge_round(fixtures, raw_paste):
    if not raw_paste.strip():
        return fixtures

    cleaned = re.sub(r"\([^)]*\)", "", raw_paste)
    lines = [line.strip() for line in cleaned.splitlines() if len(line.strip()) > 2]
    candidates = []
    for line in lines:
        parts = re.split(r"\s+vs\.?\s+|\s+v\s+|\s+-\s+", line, flags=re.IGNORECASE)
        for p in parts:
            p_clean = re.sub(r"\bFC\b", "", p.strip(" -–—:•|")).strip()
            if len(p_clean) > 2:
                candidates.append(p_clean)

    api_team_map = {}
    for m in fixtures:
        api_team_map[m["homeTeam"]["name"].lower()] = m
        api_team_map[m["awayTeam"]["name"].lower()] = m

    api_names = list(api_team_map.keys())
    matched, seen_ids = [], set()

    for cand in candidates:
        cand_lower = cand.lower()
        direct = [name for name in api_names if cand_lower in name or name in cand_lower]
        best_name = min(direct, key=len) if direct else (
            difflib.get_close_matches(cand_lower, api_names, n=1, cutoff=0.60) or [None]
        )[0]
        if best_name:
            fix = api_team_map[best_name]
            if fix["id"] not in seen_ids:
                seen_ids.add(fix["id"])
                matched.append(fix)

    return matched

st.title("⚽ Soccer Challenge Hub")
selected_date = st.date_input("Round Start Date (Loads 2-Day Window)", datetime.today())
fixtures = get_two_day_fixtures(selected_date)

with st.expander("📋 Filter Hollywood Soccer Challenge Round", expanded=True):
    pasted_card = st.text_area("Paste your Hollywoodbets fixture list here:", height=120)

active_fixtures = filter_challenge_round(fixtures, pasted_card)
st.info(f"Showing {len(active_fixtures)} matches (out of {len(fixtures)} loaded).")

for idx, match in enumerate(active_fixtures, start=1):
    home = match["homeTeam"]["name"]
    away = match["awayTeam"]["name"]
    comp = match["competition"]["name"]
    utc_dt = match["utcDate"][:16].replace("T", " ")

    with st.container(border=True):
        st.caption(f"Match #{idx} • {comp} | 🕒 {utc_dt} UTC")
        st.subheader(f"{home} vs {away}")

        if st.button("Run Poisson Model", key=f"pred_{match['id']}"):
            h_att, h_def = get_team_goal_rates(match["homeTeam"]["id"], is_home=True)
            a_att, a_def = get_team_goal_rates(match["awayTeam"]["id"], is_home=False)
            home_xg = (h_att + a_def) / 2
            away_xg = (a_att + h_def) / 2
            margins, top_scores, outcome_probs = predict_margins(home_xg, away_xg)

            best_margin, best_prob = max(margins.items(), key=lambda x: x[1])
            c1, c2 = st.columns(2)
            c1.metric("Top Margin Pick", best_margin, f"{best_prob*100:.1f}%")
            c2.metric("Expected Goals (xG)", f"{home_xg:.2f} - {away_xg:.2f}")

            o_cols = st.columns(3)
            o_cols[0].metric("Home (1)", f"{outcome_probs['Home']*100:.0f}%")
            o_cols[1].metric("Draw (X)", f"{outcome_probs['Draw']*100:.0f}%")
            o_cols[2].metric("Away (2)", f"{outcome_probs['Away']*100:.0f}%")

            st.bar_chart(margins)
