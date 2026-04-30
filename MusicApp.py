import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
 
# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Music Recommender",
    page_icon="🎵",
    layout="wide",
)
 
st.title("🎵 Music Recommendation System")
st.caption("Powered by Spotify dataset · Cosine similarity on audio features")
 
# ─────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────
@st.cache_data
def load_data():
    data        = pd.read_csv("data/data.csv")
    genre_data  = pd.read_csv("data/data_by_genres.csv")
    year_data   = pd.read_csv("data/data_by_year.csv")
    artist_data = pd.read_csv("data/data_by_artist.csv")
    return data, genre_data, year_data, artist_data
 
@st.cache_resource
def build_model(data):
    features = [
        "danceability", "energy", "loudness",
        "acousticness", "instrumentalness",
        "valence", "tempo",
    ]
    X = data[features]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    svd = TruncatedSVD(n_components=5, random_state=42)
    embeddings = svd.fit_transform(X_scaled)
    return embeddings
 
def get_decade(year):
    return "{}s".format(int(year / 10) * 10)
 
# ─────────────────────────────────────────────
# Load
# ─────────────────────────────────────────────
try:
    data, genre_data, year_data, artist_data = load_data()
except FileNotFoundError:
    st.error(
        "📂 **Data files not found.**  \n"
        "Place the four CSVs (`data.csv`, `data_by_genres.csv`, "
        "`data_by_year.csv`, `data_by_artist.csv`) inside a `data/` folder "
        "in the same directory as this script, then relaunch."
    )
    st.stop()
 
data["decade"] = data["year"].apply(get_decade)
year_data["decade"] = year_data["year"].apply(get_decade)
song_embeddings = build_model(data)
 
# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
st.sidebar.header("⚙️ Settings")
top_n = st.sidebar.slider("Number of recommendations", min_value=3, max_value=20, value=5)
page  = st.sidebar.radio(
    "Navigate",
    ["🎧 Recommendations", "📈 Music Over Time", "🏆 Top Genres", "🎤 Decade Highlights"],
)
 
# ─────────────────────────────────────────────
# Helper
# ─────────────────────────────────────────────
def recommend_songs(song_name, top_n=5):
    matches = data[data["name"].str.lower() == song_name.strip().lower()]
    if matches.empty:
        return None
    idx = matches.index[0]
    scores = cosine_similarity([song_embeddings[idx]], song_embeddings)[0]
    top_indices = scores.argsort()[::-1][1 : top_n + 1]
    result = data.iloc[top_indices][["name", "artists", "year", "popularity"]].copy()
    result["similarity"] = scores[top_indices].round(4)
    result = result.reset_index(drop=True)
    result.index += 1
    return result
 
# ─────────────────────────────────────────────
# Pages
# ─────────────────────────────────────────────
 
# ── 1. Recommendations ──────────────────────
if page == "🎧 Recommendations":
    st.subheader("Find Similar Songs")
 
    all_song_names = sorted(data["name"].dropna().unique().tolist())
    song_input = st.selectbox(
        "Search for a song",
        options=[""] + all_song_names,
        format_func=lambda x: "Type to search…" if x == "" else x,
    )
 
    if song_input:
        with st.spinner("Finding recommendations…"):
            results = recommend_songs(song_input, top_n=top_n)
 
        if results is None:
            st.warning(f'"{song_input}" was not found in the dataset.')
        else:
            st.success(f"Top {top_n} songs similar to **{song_input}**")
            st.dataframe(
                results.style.background_gradient(subset=["similarity"], cmap="Blues"),
                use_container_width=True,
            )
 
            fig = px.bar(
                results.reset_index(),
                x="name",
                y="similarity",
                color="similarity",
                color_continuous_scale="Blues",
                labels={"name": "Song", "similarity": "Similarity Score"},
                title="Similarity Scores",
            )
            fig.update_layout(xaxis_tickangle=-30, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("👆 Select a song above to get recommendations.")
 
 
# ── 2. Music Over Time ───────────────────────
elif page == "📈 Music Over Time":
    st.subheader("How Music Has Changed (1921 – 2020)")
 
    decade_counts = data["decade"].value_counts().sort_index().reset_index()
    decade_counts.columns = ["decade", "count"]
 
    fig1 = px.bar(
        decade_counts,
        x="decade",
        y="count",
        color="count",
        color_continuous_scale="Teal",
        title="Number of Songs per Decade",
        labels={"decade": "Decade", "count": "Song Count"},
    )
    fig1.update_layout(showlegend=False)
    st.plotly_chart(fig1, use_container_width=True)
 
    st.markdown("---")
    sound_features = ["acousticness", "danceability", "energy",
                      "instrumentalness", "liveness", "valence"]
    fig2 = px.line(
        year_data,
        x="year",
        y=sound_features,
        title="Audio Feature Trends Over Time",
        labels={"value": "Score", "year": "Year", "variable": "Feature"},
    )
    st.plotly_chart(fig2, use_container_width=True)
 
 
# ── 3. Top Genres ────────────────────────────
elif page == "🏆 Top Genres":
    st.subheader("Top 10 Genres by Popularity")
 
    top10 = genre_data.nlargest(10, "popularity")
    fig = px.bar(
        top10,
        x="genres",
        y=["valence", "energy", "danceability", "acousticness"],
        barmode="group",
        title="Audio Feature Comparison — Top 10 Genres",
        labels={"value": "Score", "genres": "Genre", "variable": "Feature"},
    )
    fig.update_layout(xaxis_tickangle=-30)
    st.plotly_chart(fig, use_container_width=True)
 
    st.markdown("---")
    st.subheader("Popularity vs. Energy by Genre")
    fig2 = px.scatter(
        top10,
        x="energy",
        y="popularity",
        text="genres",
        size="danceability",
        color="valence",
        color_continuous_scale="Viridis",
        title="Top Genres · Energy vs. Popularity",
    )
    fig2.update_traces(textposition="top center")
    st.plotly_chart(fig2, use_container_width=True)
 
 
# ── 4. Decade Highlights ─────────────────────
elif page == "🎤 Decade Highlights":
    col1, col2 = st.columns(2)
 
    with col1:
        st.subheader("Most Popular Artist per Decade")
        top_artists = (
            data.sort_values("popularity", ascending=False)
                .drop_duplicates(subset="decade")
        )
        fig1 = px.bar(
            top_artists,
            x="popularity",
            y="decade",
            orientation="h",
            text="artists",
            color="popularity",
            color_continuous_scale="Teal",
            title="Top Artist by Decade",
        )
        fig1.update_layout(yaxis=dict(autorange="reversed"), showlegend=False)
        fig1.update_traces(textposition="outside")
        st.plotly_chart(fig1, use_container_width=True)
 
    with col2:
        st.subheader("Most Popular Song per Decade")
        top_songs = (
            data.sort_values("popularity", ascending=False)
                .drop_duplicates(subset="decade")
        )
        fig2 = px.bar(
            top_songs,
            x="popularity",
            y="decade",
            orientation="h",
            text="name",
            color="popularity",
            color_continuous_scale="Purples",
            title="Top Song by Decade",
        )
        fig2.update_layout(yaxis=dict(autorange="reversed"), showlegend=False)
        fig2.update_traces(textposition="outside")
        st.plotly_chart(fig2, use_container_width=True)
 
# ─────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────
st.markdown("---")
st.caption("Dataset: Spotify · Model: TruncatedSVD + Cosine Similarity · Built with Streamlit")
 