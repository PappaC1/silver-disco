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

def odds_to_xg(home_frac, away_frac):
    h_dec = home_frac + 1.0
    a_dec = away_frac + 1.0
    p_home = 1.0 / h_dec
    p_away = 1.0 / a_dec
    total_p = p_home + p_away
    share_home = p_home / total_p if total_p > 0 else 0.5
    home_xg = max(0.35, min(3.5, 2.65 * share_home))
    away_xg = max(0.35, min(3.5, 2.65 * (1.0 - share_home)))
    return home_xg, away_xg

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

def check_draw_alert(home_xg, away_xg, outcome_probs):
    xg_gap = abs(home_xg - away_xg)
    draw_prob = outcome_probs["Draw"]
    if xg_gap <= 0.25 and draw_prob >= 0.26:
        return True, f"⚖️ DRAW ({draw_prob*100:.0f}%)"
    return False, ""

def parse_hollywoodbets_paste(raw_paste):
    parsed_matches = []
    lines = [line.strip() for line in raw_paste.splitlines() if len(line.strip()) > 3]
    pattern = re.compile(
        r"^(.*?)\s*(?:\((\d+(?:\.\d+)?)\))?\s+vs\.?\s+(.*?)\s*(?:\((\d+(?:\.\d+)?)\))?$",
        re.IGNORECASE
    )
    for line in lines:
        m = pattern.match(line)
        if m:
            home_name = m.group(1).strip(" -–—:•|")
            home_odd = float(m.group(2)) if m.group(2) else None
            away_name = m.group(3).strip(" -–—:•|")
            away_odd = float(m.group(4)) if m.group(4) else None
            if len(home_name) > 2 and len(away_name) > 2:
                parsed_matches.append({
                    "home": home_name,
                    "away": away_name,
                    "home_odd": home_odd,
                    "away_odd": away_odd
                })
    return parsed_matches

def find_api_fixture(home_name, away_name, fixtures):
    api_map = {}
    for f in fixtures:
        api_map[f["homeTeam"]["name"].lower()] = f
        api_map[f["awayTeam"]["name"].lower()] = f
    api_names = list(api_map.keys())

    for cand in (home_name, away_name):
        c_clean = re.sub(r"\b(FC|WFC|SK|FK|AS|US|BC)\b", "", cand, flags=re.IGNORECASE).strip().lower()
        direct = [n for n in api_names if c_clean in n or n in c_clean]
        if direct:
            return api_map[min(direct, key=len)]
        close = difflib.get_close_matches(c_clean, api_names, n=1, cutoff=0.62)
        if close:
            return api_map[close[0]]
    return None

st.title("⚽ Soccer Challenge Hub")

if "analyze_clicked" not in st.session_state:
    st.session_state.analyze_clicked = False

selected_date = st.date_input("Round Start Date (Loads 2-Day Window)", datetime.today())
api_fixtures = get_two_day_fixtures(selected_date)

with st.expander("📋 Paste Punters Soccer Challenge Matches", expanded=True):
    pasted_card = st.text_area(
        "Paste your Hollywoodbets fixture list here:",
        height=140,
        placeholder="e.g.\nGOZTEPE IZMIR (2.50) vs TRABZONSPOR (0.90)\nUS Lecce vs Atalanta BC"
    )
    col1, col2 = st.columns(2)
    if col1.button("⚡ Analyze Challenge Matches", type="primary", use_container_width=True):
        st.session_state.analyze_clicked = True
    if col2.button("Show API Fixtures", use_container_width=True):
        st.session_state.analyze_clicked = False

if st.session_state.analyze_clicked and pasted_card.strip():
    challenge_list = parse_hollywoodbets_paste(pasted_card)
    if not challenge_list:
        st.warning("Could not find 'Team A vs Team B' lines. Make sure each match has 'vs' between the teams.")
    else:
        st.success(f"Loaded {len(challenge_list)} Punters Challenge matches!")
        summary_rows = []
        computed_cards = []

        with st.spinner("Calculating Poisson margins, Draw alerts & value edges..."):
            for idx, item in enumerate(challenge_list, start=1):
                api_match = find_api_fixture(item["home"], item["away"], api_fixtures)

                if api_match:
                    h_att, h_def = get_team_goal_rates(api_match["homeTeam"]["id"], is_home=True)
                    a_att, a_def = get_team_goal_rates(api_match["awayTeam"]["id"], is_home=False)
                    home_xg = (h_att + a_def) / 2
                    away_xg = (a_att + h_def) / 2
                    source_tag = f"API Stats • {api_match['competition']['name']}"
                elif item["home_odd"] is not None and item["away_odd"] is not None:
                    home_xg, away_xg = odds_to_xg(item["home_odd"], item["away_odd"])
                    source_tag = f"Odds Model • H ({item['home_odd']:.2f}) vs A ({item['away_odd']:.2f})"
                else:
                    home_xg, away_xg = 1.35, 1.15
                    source_tag = "Baseline Model (No API stats or odds)"

                margins, top_scores, outcome_probs = predict_margins(home_xg, away_xg)
                best_margin, best_prob = max(margins.items(), key=lambda x: x[1])
                top_score, top_score_prob = top_scores[0]
                is_draw_alert, draw_badge = check_draw_alert(home_xg, away_xg, outcome_probs)

                # Value & Tight-Match Draw Alert tag
                alert_tags = []
                if is_draw_alert:
                    alert_tags.append(draw_badge)

                if item["home_odd"] is not None:
                    imp_h = 1.0 / (item["home_odd"] + 1.0)
                    if outcome_probs["Home"] - imp_h >= 0.05:
                        alert_tags.append(f"🔥 1 ({item['home_odd']:.2f})")
                if item["away_odd"] is not None:
                    imp_a = 1.0 / (item["away_odd"] + 1.0)
                    if outcome_probs["Away"] - imp_a >= 0.05:
                        alert_tags.append(f"🔥 2 ({item['away_odd']:.2f})")

                alert_display = " | ".join(alert_tags) if alert_tags else "-"

                summary_rows.append({
                    "#": idx,
                    "Match": f"{item['home']} vs {item['away']}",
                    "Top Pick": f"{best_margin} ({best_prob*100:.0f}%)",
                    "Alert / Value": alert_display,
                    "Score": f"{top_score} ({top_score_prob*100:.0f}%)"
                })
                computed_cards.append((idx, item, source_tag, home_xg, away_xg, margins, top_scores, outcome_probs, best_margin, best_prob, is_draw_alert))

        st.subheader("⚡ Quick Picks & Draw Alerts")
        st.dataframe(pd.DataFrame(summary_rows), hide_index=True, use_container_width=True)
        st.divider()

        for idx, item, source_tag, home_xg, away_xg, margins, top_scores, outcome_probs, best_margin, best_prob, is_draw_alert in computed_cards:
            with st.container(border=True):
                st.caption(f"Match #{idx} • {source_tag}")
                st.subheader(f"{item['home']} vs {item['away']}")

                if is_draw_alert:            
                   st.warning(f"**⚖️ TIGHT-MATCH DRAW ALERT:** xG gap is only {abs(home_xg - away_xg):.2f} goals ({outcome_probs['Draw']*100:.0f}% Draw chance) — high-value Draw candidate!")

                c1, c2 = st.columns(2)
                c1.metric("Top Margin Pick", best_margin, f"{best_prob*100:.1f}%")
                c2.metric("Expected Goals (xG)", f"{home_xg:.2f} - {away_xg:.2f}")

                o_cols = st.columns(3)
                o_cols.metric("Home (1)", f"{outcome_probs['Home']*100:.0f}%")
                o_cols.metric("Draw (X)", f"{outcome_probs['Draw']*100:.0f}%")
                o_cols.metric("Away (2)", f"{outcome_probs['Away']*100:.0f}%")

                st.write("**Top 3 Most Likely Scorelines:**")
                s_cols = st.columns(3)
                for s_idx, (sc, pr) in enumerate(top_scores):
                    s_cols[s_idx].metric(sc, f"{pr*100:.1f}%")

                st.bar_chart(margins)
else:
    st.info(f"Loaded {len(api_fixtures)} top-tier API matches. Paste your Punters Challenge list above and tap 'Analyze Challenge Matches'.")
    for idx, match in enumerate(api_fixtures, start=1):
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
                is_draw_alert, _ = check_draw_alert(home_xg, away_xg, outcome_probs)

                if is_draw_alert:
                    st.warning(f"**⚖️ TIGHT-MATCH DRAW ALERT:** xG gap is only {abs(home_xg - away_xg):.2f} goals ({outcome_probs['Draw']*100:.0f}% Draw chance) — high-value Draw candidate!")

                best_margin, best_prob = max(margins.items(), key=lambda x: x)
                c1, c2 = st.columns(2)
                c1.metric("Top Margin Pick", best_margin, f"{best_prob*100:.1f}%")
                c2.metric("Expected Goals (xG)", f"{home_xg:.2f} - {away_xg:.2f}")

                o_cols = st.columns(3)
                o_cols.metric("Home (1)", f"{outcome_probs['Home']*100:.0f}%")
                o_cols.metric("Draw (X)", f"{outcome_probs['Draw']*100:.0f}%")
                o_cols.metric("Away (2)", f"{outcome_probs['Away']*100:.0f}%")

                st.bar_chart(margins)



