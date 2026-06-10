# =============================================================================
# PROJECT  : AI Recommendation System
# FILE     : recommendation_system.py
# AUTHOR   : Senior AI/ML Engineer
# PYTHON   : 3.13+
# PURPOSE  : Content-based movie recommendation engine using TF-IDF
#            vectorisation and cosine similarity, with ratings, history,
#            CSV export, and matplotlib visualisations.
# =============================================================================
#
# PIPELINE:
#   1.  Create 50-movie internal dataset
#   2.  Feature engineering (genre + keywords → combined text)
#   3.  TF-IDF vectorisation of all movie features
#   4.  User provides preferred genres + optional keywords
#   5.  Build user profile vector and compute cosine similarity
#   6.  Rank movies by similarity score; display top 10
#   7.  User rates recommendations (1–5); ratings saved to CSV
#   8.  Load saved ratings to influence future recommendations (hybrid)
#   9.  Export recommendations.csv and two PNG visualisation charts
#  10.  Repeat until user exits
#
# =============================================================================

import os
import sys
import json
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — no display needed
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")

# ── File paths for persistence ────────────────────────────────────────────────
RATINGS_CSV   = "user_ratings.csv"
HISTORY_JSON  = "user_history.json"
EXPORT_CSV    = "recommendations.csv"
SCORES_PNG    = "recommendation_scores.png"
GENRE_PNG     = "genre_distribution.png"


# =============================================================================
# FUNCTION 1 — create_dataset()
# =============================================================================
def create_dataset() -> pd.DataFrame:
    """
    Build an internal dataset of 50 movies.

    Each movie has:
        title    (str)  — movie name
        genre    (str)  — primary genre
        rating   (float)— IMDb-style rating out of 10
        keywords (str)  — space-separated descriptive tags

    Returns
    -------
    df : pd.DataFrame with columns [title, genre, rating, keywords]
    """
    movies = [
        # ── Action ────────────────────────────────────────────────────────────
        {"title": "The Dark Knight",       "genre": "Action",    "rating": 9.0,
         "keywords": "batman superhero villain crime justice gotham thriller"},
        {"title": "Mad Max: Fury Road",    "genre": "Action",    "rating": 8.1,
         "keywords": "apocalypse survival desert chase cars war fury"},
        {"title": "John Wick",             "genre": "Action",    "rating": 7.4,
         "keywords": "assassin revenge combat guns underworld thriller"},
        {"title": "Mission Impossible",    "genre": "Action",    "rating": 7.1,
         "keywords": "spy espionage mission impossible heist gadgets chase"},
        {"title": "Die Hard",              "genre": "Action",    "rating": 8.2,
         "keywords": "hero terrorist building hostage cops fight survival"},
        {"title": "The Raid",              "genre": "Action",    "rating": 7.6,
         "keywords": "martial arts building police drug gang fight combat"},
        {"title": "Speed Racer",           "genre": "Action",    "rating": 6.1,
         "keywords": "racing cars competition fast speed rivalry adventure"},

        # ── Sci-Fi ────────────────────────────────────────────────────────────
        {"title": "Inception",             "genre": "Sci-Fi",    "rating": 8.8,
         "keywords": "dreams heist mind reality layers subconscious thriller"},
        {"title": "Interstellar",          "genre": "Sci-Fi",    "rating": 8.6,
         "keywords": "space wormhole time future planet survival gravity"},
        {"title": "The Matrix",            "genre": "Sci-Fi",    "rating": 8.7,
         "keywords": "simulation reality robots ai future hacker consciousness"},
        {"title": "Blade Runner 2049",     "genre": "Sci-Fi",    "rating": 8.0,
         "keywords": "android future dystopia identity memory detective ai"},
        {"title": "Arrival",               "genre": "Sci-Fi",    "rating": 7.9,
         "keywords": "alien language communication time future linguistics"},
        {"title": "Ex Machina",            "genre": "Sci-Fi",    "rating": 7.7,
         "keywords": "artificial intelligence robot consciousness test ethics"},
        {"title": "Dune",                  "genre": "Sci-Fi",    "rating": 8.0,
         "keywords": "desert planet prophecy empire war spice future power"},
        {"title": "2001 A Space Odyssey",  "genre": "Sci-Fi",    "rating": 8.3,
         "keywords": "space ai evolution jupiter monolith future discovery"},

        # ── Comedy ────────────────────────────────────────────────────────────
        {"title": "The Grand Budapest Hotel","genre": "Comedy",  "rating": 8.1,
         "keywords": "hotel europe war mystery quirky concierge friendship"},
        {"title": "Superbad",              "genre": "Comedy",    "rating": 7.6,
         "keywords": "teens party friendship school coming of age humor"},
        {"title": "Knives Out",            "genre": "Comedy",    "rating": 7.9,
         "keywords": "mystery detective murder family inheritance whodunit"},
        {"title": "Game Night",            "genre": "Comedy",    "rating": 7.0,
         "keywords": "game mystery kidnap fun friends party twist"},
        {"title": "The Nice Guys",         "genre": "Comedy",    "rating": 7.4,
         "keywords": "detective duo mystery 1970s crime humor case"},

        # ── Drama ─────────────────────────────────────────────────────────────
        {"title": "The Shawshank Redemption","genre": "Drama",   "rating": 9.3,
         "keywords": "prison hope friendship redemption escape justice life"},
        {"title": "Forrest Gump",          "genre": "Drama",     "rating": 8.8,
         "keywords": "life journey love history destiny kindness america"},
        {"title": "Parasite",              "genre": "Drama",     "rating": 8.5,
         "keywords": "class poverty wealth family deception social korea"},
        {"title": "Whiplash",              "genre": "Drama",     "rating": 8.5,
         "keywords": "music drum ambition obsession talent mentor pressure"},
        {"title": "A Beautiful Mind",      "genre": "Drama",     "rating": 8.2,
         "keywords": "genius math mental illness schizophrenia struggle Nobel"},
        {"title": "The Pursuit of Happyness","genre": "Drama",   "rating": 8.0,
         "keywords": "poverty father son ambition hardship success motivational"},
        {"title": "Schindler's List",      "genre": "Drama",     "rating": 9.0,
         "keywords": "war holocaust rescue humanity courage history Jewish"},

        # ── Romance ───────────────────────────────────────────────────────────
        {"title": "La La Land",            "genre": "Romance",   "rating": 8.0,
         "keywords": "love music dreams jazz ambition Los Angeles couple"},
        {"title": "The Notebook",          "genre": "Romance",   "rating": 7.8,
         "keywords": "love letters memory old couple war separation reunion"},
        {"title": "Before Sunrise",        "genre": "Romance",   "rating": 8.1,
         "keywords": "strangers conversation love Vienna philosophy overnight"},
        {"title": "Crazy Rich Asians",     "genre": "Romance",   "rating": 6.9,
         "keywords": "wealth Asia family culture love modern Singapore"},
        {"title": "About Time",            "genre": "Romance",   "rating": 7.8,
         "keywords": "time travel love family moments happiness life lessons"},

        # ── Horror ────────────────────────────────────────────────────────────
        {"title": "Hereditary",            "genre": "Horror",    "rating": 7.3,
         "keywords": "family grief occult cult demon supernatural dread"},
        {"title": "Get Out",               "genre": "Horror",    "rating": 7.7,
         "keywords": "racism hypnosis thriller mystery social commentary"},
        {"title": "A Quiet Place",         "genre": "Horror",    "rating": 7.5,
         "keywords": "silence monsters survival family post apocalypse"},
        {"title": "The Shining",           "genre": "Horror",    "rating": 8.4,
         "keywords": "hotel isolation madness supernatural winter ghost"},
        {"title": "It Follows",            "genre": "Horror",    "rating": 6.8,
         "keywords": "supernatural curse teens fear chase dread entity"},

        # ── Adventure ─────────────────────────────────────────────────────────
        {"title": "Indiana Jones",         "genre": "Adventure", "rating": 8.4,
         "keywords": "archaeologist treasure jungle ancient artifact discovery"},
        {"title": "The Lord of the Rings", "genre": "Adventure", "rating": 9.0,
         "keywords": "fantasy quest fellowship ring evil magic journey war"},
        {"title": "Jurassic Park",         "genre": "Adventure", "rating": 8.2,
         "keywords": "dinosaurs island science ethics survival genetic park"},
        {"title": "Cast Away",             "genre": "Adventure", "rating": 7.8,
         "keywords": "island survival isolation alone ocean rescue willpower"},
        {"title": "Into the Wild",         "genre": "Adventure", "rating": 8.1,
         "keywords": "nature freedom wilderness solitude escape society Alaska"},
        {"title": "The Revenant",          "genre": "Adventure", "rating": 8.0,
         "keywords": "wilderness survival revenge nature bear hunter frontier"},

        # ── Thriller ──────────────────────────────────────────────────────────
        {"title": "Gone Girl",             "genre": "Thriller",  "rating": 8.1,
         "keywords": "marriage mystery disappearance deception manipulation"},
        {"title": "Prisoners",             "genre": "Thriller",  "rating": 8.1,
         "keywords": "kidnapping father desperate search detective truth"},
        {"title": "Zodiac",                "genre": "Thriller",  "rating": 7.7,
         "keywords": "serial killer investigation detective journalist obsession"},
        {"title": "Oldboy",                "genre": "Thriller",  "rating": 8.4,
         "keywords": "revenge mystery imprisonment twist identity dark Korea"},
        {"title": "Sicario",               "genre": "Thriller",  "rating": 7.6,
         "keywords": "cartel border war drugs FBI agent moral ambiguity"},

        # ── Animation ─────────────────────────────────────────────────────────
        {"title": "Spirited Away",         "genre": "Animation", "rating": 8.6,
         "keywords": "spirit world magic journey courage girl fantasy Japan"},
        {"title": "Spider-Man Into the Spider-Verse","genre": "Animation","rating": 8.4,
         "keywords": "superhero multiverse teen identity art style comic"},
    ]

    df = pd.DataFrame(movies)

    # Validate shape
    assert len(df) == 50, f"Expected 50 movies, got {len(df)}"

    return df


# =============================================================================
# FUNCTION 2 — preprocess_data()
# =============================================================================
def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer a unified 'features' column by combining genre and keywords.

    Why combine?
    ------------
    TF-IDF needs a single string per document. Concatenating genre + keywords
    gives each movie a rich textual fingerprint that captures both
    high-level category and specific thematic tags.

    Example:
        genre='Sci-Fi', keywords='space robot future'
        → features='sci-fi space robot future sci-fi sci-fi'
                   (genre repeated to give it extra TF weight)

    Parameters
    ----------
    df : raw DataFrame from create_dataset()

    Returns
    -------
    df : DataFrame with new 'features' column added
    """
    # Normalise text: lowercase, strip whitespace
    df["genre_clean"]    = df["genre"].str.lower().str.strip()
    df["keywords_clean"] = df["keywords"].str.lower().str.strip()

    # Repeat genre 3× so it carries more weight in TF-IDF
    # (genre is the most important signal for user preference)
    df["features"] = (
        df["genre_clean"] + " " +
        df["genre_clean"] + " " +
        df["genre_clean"] + " " +
        df["keywords_clean"]
    )

    return df


# =============================================================================
# FUNCTION 3 — build_similarity_matrix()
# =============================================================================
def build_similarity_matrix(df: pd.DataFrame):
    """
    Vectorise all movie feature strings with TF-IDF and compute a
    pairwise cosine similarity matrix.

    TF-IDF Parameters:
        ngram_range=(1, 2) — captures both single words and bigrams
                              e.g. 'sci fi', 'dark knight'
        max_features=500   — vocabulary cap (more than enough for 50 movies)
        stop_words='english' — removes 'the', 'and', etc.

    Returns
    -------
    tfidf_matrix : scipy sparse matrix (50 × vocab_size)
    vectorizer   : fitted TfidfVectorizer (reused for user query)
    sim_matrix   : numpy ndarray (50 × 50) pairwise cosine similarities
    """
    vectorizer = TfidfVectorizer(
        ngram_range  = (1, 2),
        max_features = 500,
        stop_words   = "english"
    )

    # Fit on all movie features and transform each into a vector
    tfidf_matrix = vectorizer.fit_transform(df["features"])

    # Compute pairwise cosine similarity between all movies
    # sim_matrix[i][j] = similarity between movie i and movie j
    sim_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)

    return tfidf_matrix, vectorizer, sim_matrix


# =============================================================================
# FUNCTION 4 — load_user_history()  &  save_user_history()
# =============================================================================
def load_user_history() -> dict:
    """
    Load persisted user session history from HISTORY_JSON.
    Returns an empty dict if no history file exists yet.

    History structure:
        {
          "sessions": [
            {"timestamp": "...", "query": "...", "top_titles": [...]},
            ...
          ]
        }
    """
    if os.path.exists(HISTORY_JSON):
        try:
            with open(HISTORY_JSON, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return {"sessions": []}
    return {"sessions": []}


def save_user_history(history: dict, query: str, top_titles: list):
    """
    Append the current session to the history JSON file.

    Parameters
    ----------
    history    : existing history dict
    query      : the user's input string this session
    top_titles : list of recommended movie titles
    """
    history["sessions"].append({
        "timestamp" : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "query"     : query,
        "top_titles": top_titles
    })
    try:
        with open(HISTORY_JSON, "w") as f:
            json.dump(history, f, indent=2)
    except IOError as e:
        print(f"  [WARNING] Could not save history: {e}")


# =============================================================================
# FUNCTION 5 — load_ratings()
# =============================================================================
def load_ratings() -> pd.DataFrame:
    """
    Load previously saved user ratings from RATINGS_CSV.

    Returns
    -------
    ratings_df : DataFrame with columns [title, rating, timestamp]
                 Empty DataFrame if file does not exist yet.
    """
    if os.path.exists(RATINGS_CSV):
        try:
            return pd.read_csv(RATINGS_CSV)
        except Exception:
            pass
    return pd.DataFrame(columns=["title", "user_rating", "timestamp"])


def save_rating(title: str, user_rating: int):
    """
    Append a single rating to the ratings CSV file.

    Parameters
    ----------
    title       : movie title rated
    user_rating : integer 1–5
    """
    new_row = pd.DataFrame([{
        "title"      : title,
        "user_rating": user_rating,
        "timestamp"  : datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }])
    if os.path.exists(RATINGS_CSV):
        new_row.to_csv(RATINGS_CSV, mode="a", header=False, index=False)
    else:
        new_row.to_csv(RATINGS_CSV, index=False)


# =============================================================================
# FUNCTION 6 — get_recommendations()
# =============================================================================
def get_recommendations(
    df          : pd.DataFrame,
    vectorizer,
    tfidf_matrix,
    sim_matrix  : np.ndarray,
    genres      : list,
    keywords    : str,
    ratings_df  : pd.DataFrame,
    top_n       : int = 10
) -> pd.DataFrame:
    """
    Build a user profile from input genres + keywords, compute cosine
    similarity against all movies, optionally boost by prior ratings,
    and return the top-N recommendations.

    Hybrid Scoring:
    ---------------
    final_score = 0.80 × cosine_similarity + 0.20 × rating_boost

    rating_boost is derived from the user's historical ratings:
        - If the user gave a movie 5 stars, movies with similar features
          get a small positive boost.
        - Computed as the mean user rating (normalised 0–1) for movies
          whose genre matches the recommended movie's genre.

    Parameters
    ----------
    df           : movie DataFrame (preprocessed)
    vectorizer   : fitted TfidfVectorizer
    tfidf_matrix : TF-IDF matrix of all movies
    sim_matrix   : pairwise cosine similarity matrix
    genres       : list of preferred genre strings (e.g. ['Sci-Fi','Action'])
    keywords     : optional extra keyword string
    ratings_df   : saved user ratings DataFrame
    top_n        : number of recommendations to return

    Returns
    -------
    results : DataFrame with [title, genre, rating, similarity, match_pct,
                               final_score]
    """
    # ── Build user query string ───────────────────────────────────────────────
    # Repeat each genre 3× (mirrors the weight applied in preprocess_data)
    genre_text  = " ".join([g.lower() + " " + g.lower() + " " + g.lower()
                             for g in genres])
    query       = (genre_text + " " + keywords.lower()).strip()

    # ── Vectorise user query with the same fitted TF-IDF ─────────────────────
    # transform() (not fit_transform!) — we reuse the vocabulary learned
    # from the movie corpus
    query_vector = vectorizer.transform([query])

    # Cosine similarity between the user query and every movie
    cos_scores = cosine_similarity(query_vector, tfidf_matrix).flatten()

    # ── Rating boost (hybrid component) ──────────────────────────────────────
    rating_boost = np.zeros(len(df))

    if not ratings_df.empty:
        # Compute mean user rating per genre (normalised to 0–1 scale)
        genre_avg = (
            ratings_df
            .merge(df[["title", "genre"]], on="title", how="left")
            .groupby("genre")["user_rating"]
            .mean()
            / 5.0          # normalise: 5 stars → 1.0
        )
        for i, row in df.iterrows():
            g = row["genre"]
            if g in genre_avg.index:
                rating_boost[i] = genre_avg[g]

    # ── Hybrid final score ────────────────────────────────────────────────────
    final_scores = 0.80 * cos_scores + 0.20 * rating_boost

    # ── Build results DataFrame ───────────────────────────────────────────────
    df_results = df[["title", "genre", "rating"]].copy()
    df_results["similarity"]  = cos_scores
    df_results["match_pct"]   = (cos_scores * 100).round(1)
    df_results["final_score"] = final_scores

    # Sort by final_score descending, then by IMDb rating as tiebreaker
    df_results = (
        df_results
        .sort_values(["final_score", "rating"], ascending=[False, False])
        .reset_index(drop=True)
    )

    # Return top N (exclude scores of exactly 0 — no match at all)
    top = df_results[df_results["similarity"] > 0].head(top_n)

    # If fewer than top_n matches, pad with highest-rated regardless
    if len(top) < top_n:
        remainder = df_results[~df_results["title"].isin(top["title"])].head(
            top_n - len(top)
        )
        top = pd.concat([top, remainder], ignore_index=True)

    return top.head(top_n).reset_index(drop=True)


# =============================================================================
# FUNCTION 7 — display_recommendations()
# =============================================================================
def display_recommendations(results: pd.DataFrame, history: dict):
    """
    Pretty-print the top-10 results table, show previous session count,
    collect user ratings, and save them.

    Parameters
    ----------
    results : DataFrame returned by get_recommendations()
    history : loaded history dict (for session count display)

    Returns
    -------
    results : same DataFrame (unchanged, for downstream use)
    """
    n_sessions = len(history.get("sessions", []))

    print("\n" + "╔" + "═" * 58 + "╗")
    print("║{:^58}║".format("🎬  TOP 10 RECOMMENDATIONS"))
    if n_sessions > 0:
        print("║{:^58}║".format(f"(Session #{n_sessions + 1}  •  "
                                 f"{n_sessions} previous session(s) loaded)"))
    print("╠" + "═" * 3 + "╦" + "═" * 26 + "╦" + "═" * 13 + "╦" + "═" * 13 + "╣")
    print("║ # ║{:<26}║{:^13}║{:^13}║".format(
        " Movie", " Genre", " Match %"))
    print("╠" + "═" * 3 + "╬" + "═" * 26 + "╬" + "═" * 13 + "╬" + "═" * 13 + "╣")

    for i, row in results.iterrows():
        rank   = i + 1
        title  = row["title"][:24]
        genre  = row["genre"][:11]
        pct    = f"{row['match_pct']:.1f}%"
        imdb   = f"⭐{row['rating']}"

        print(f"║{rank:^3}║ {title:<25}║{genre:^13}║{pct:^13}║")

    print("╚" + "═" * 3 + "╩" + "═" * 26 + "╩" + "═" * 13 + "╩" + "═" * 13 + "╝")

    # ── Collect user ratings ──────────────────────────────────────────────────
    print("\n📝 Rate these recommendations (1–5 stars, or press Enter to skip):")

    for i, row in results.iterrows():
        while True:
            try:
                raw = input(f"   {i+1:2}. {row['title'][:30]:<30} → ").strip()
                if raw == "":
                    break                                  # skip this movie
                user_rating = int(raw)
                if 1 <= user_rating <= 5:
                    save_rating(row["title"], user_rating)
                    print(f"       ✓ Saved {'★' * user_rating}")
                    break
                else:
                    print("       ⚠ Please enter a number between 1 and 5.")
            except ValueError:
                print("       ⚠ Invalid input — enter a number 1–5 or press Enter.")
            except KeyboardInterrupt:
                print("\n   (Rating skipped)")
                break

    return results


# =============================================================================
# FUNCTION 8 — plot_results()
# =============================================================================
def plot_results(results: pd.DataFrame, df_all: pd.DataFrame):
    """
    Generate and save two visualisation charts:

    Chart 1 — Horizontal Bar Chart (recommendation scores)
        Displays each of the top-10 recommended movies as a horizontal bar
        with its match percentage. Bars are coloured by genre.

    Chart 2 — Genre Distribution (full 50-movie dataset)
        A horizontal bar chart showing how many movies each genre has,
        giving users a sense of the dataset breadth.

    Parameters
    ----------
    results : top-10 recommendations DataFrame
    df_all  : full 50-movie DataFrame (for genre distribution)

    Saves
    -----
    recommendation_scores.png
    genre_distribution.png
    """
    # ── Shared palette ────────────────────────────────────────────────────────
    genre_colors = {
        "Action"   : "#E74C3C",
        "Sci-Fi"   : "#3498DB",
        "Comedy"   : "#F39C12",
        "Drama"    : "#9B59B6",
        "Romance"  : "#E91E8C",
        "Horror"   : "#1ABC9C",
        "Adventure": "#27AE60",
        "Thriller" : "#D35400",
        "Animation": "#2980B9",
    }
    default_color = "#7F8C8D"

    plt.rcParams.update({
        "figure.dpi"    : 130,
        "font.size"     : 10,
        "axes.titlesize": 13,
        "axes.spines.top"   : False,
        "axes.spines.right" : False,
    })

    # ── CHART 1: Recommendation Scores ───────────────────────────────────────
    try:
        fig, ax = plt.subplots(figsize=(10, 6))

        # Reverse so best match is at the top
        plot_df  = results.iloc[::-1].reset_index(drop=True)
        colors   = [genre_colors.get(g, default_color) for g in plot_df["genre"]]
        bars     = ax.barh(
            plot_df["title"],
            plot_df["match_pct"],
            color=colors,
            edgecolor="white",
            linewidth=0.6,
            height=0.65
        )

        # Annotate each bar with its match percentage
        for bar, pct in zip(bars, plot_df["match_pct"]):
            ax.text(
                bar.get_width() + 0.5,
                bar.get_y() + bar.get_height() / 2,
                f"{pct:.1f}%",
                va="center",
                fontsize=9,
                color="#2C3E50"
            )

        # Legend patches
        seen_genres = plot_df["genre"].unique()
        legend_patches = [
            mpatches.Patch(
                color=genre_colors.get(g, default_color),
                label=g
            )
            for g in seen_genres
        ]
        ax.legend(
            handles=legend_patches,
            loc="lower right",
            fontsize=8,
            framealpha=0.7
        )

        ax.set_title("🎬 Top 10 Movie Recommendations — Match Scores", pad=14)
        ax.set_xlabel("Similarity Match (%)")
        ax.set_xlim(0, min(115, max(plot_df["match_pct"]) + 15))
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(SCORES_PNG)
        plt.close(fig)
        print(f"  ✓ {SCORES_PNG} saved")

    except Exception as e:
        print(f"  [WARNING] Scores chart failed: {e}")

    # ── CHART 2: Genre Distribution ───────────────────────────────────────────
    try:
        genre_counts = (
            df_all["genre"]
            .value_counts()
            .sort_values()
        )

        fig, ax = plt.subplots(figsize=(9, 5))
        bar_colors = [genre_colors.get(g, default_color) for g in genre_counts.index]

        bars = ax.barh(
            genre_counts.index,
            genre_counts.values,
            color=bar_colors,
            edgecolor="white",
            linewidth=0.6,
            height=0.6
        )

        for bar, count in zip(bars, genre_counts.values):
            ax.text(
                bar.get_width() + 0.1,
                bar.get_y() + bar.get_height() / 2,
                str(count),
                va="center",
                fontsize=9,
                color="#2C3E50"
            )

        ax.set_title("📊 Movie Dataset — Genre Distribution (50 Movies)", pad=14)
        ax.set_xlabel("Number of Movies")
        ax.set_xlim(0, genre_counts.max() + 2)
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(GENRE_PNG)
        plt.close(fig)
        print(f"  ✓ {GENRE_PNG} saved")

    except Exception as e:
        print(f"  [WARNING] Genre chart failed: {e}")


# =============================================================================
# FUNCTION 9 — export_recommendations()
# =============================================================================
def export_recommendations(results: pd.DataFrame):
    """
    Save the current top-10 recommendations to a CSV file.

    Exported columns:
        rank, title, genre, imdb_rating, match_pct, final_score, timestamp

    Parameters
    ----------
    results : top-10 recommendations DataFrame
    """
    try:
        export_df = results[["title", "genre", "rating",
                              "match_pct", "final_score"]].copy()
        export_df.insert(0, "rank", range(1, len(export_df) + 1))
        export_df.rename(columns={"rating": "imdb_rating"}, inplace=True)
        export_df["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        export_df.to_csv(EXPORT_CSV, index=False)
        print(f"  ✓ Recommendations exported → {EXPORT_CSV}")
    except Exception as e:
        print(f"  [WARNING] CSV export failed: {e}")


# =============================================================================
# FUNCTION 10 — display_all_movies()
# =============================================================================
def display_all_movies(df: pd.DataFrame):
    """
    Print a formatted table of all 50 movies in the dataset.

    Parameters
    ----------
    df : movie DataFrame (raw, before preprocessing)
    """
    print("\n" + "─" * 65)
    print(f"  📽  Available Movies  ({len(df)} total)")
    print("─" * 65)
    print(f"  {'#':>3}  {'Title':<32} {'Genre':<12} {'Rating':>6}")
    print("─" * 65)

    # Group by genre for easier reading
    for genre in sorted(df["genre"].unique()):
        genre_movies = df[df["genre"] == genre]
        for _, row in genre_movies.iterrows():
            idx = df[df["title"] == row["title"]].index[0] + 1
            print(f"  {idx:>3}. {row['title']:<32} {row['genre']:<12} "
                  f"⭐ {row['rating']}")

    print("─" * 65)

    # Show available genres for reference
    genres_list = sorted(df["genre"].unique())
    print(f"\n  Available Genres: {', '.join(genres_list)}")


# =============================================================================
# FUNCTION 11 — get_user_input()
# =============================================================================
def get_user_input(valid_genres: list) -> tuple[list, str]:
    """
    Interactively prompt the user for preferred genres and optional keywords.

    Handles:
    - Case-insensitive genre matching
    - Multiple genres (space or comma separated)
    - Invalid genre names (warns and retries)
    - Empty keyword input (valid — keywords are optional)

    Parameters
    ----------
    valid_genres : list of genre strings in the dataset

    Returns
    -------
    selected_genres : list of validated genre strings
    keywords        : optional extra keyword string
    """
    valid_lower = {g.lower(): g for g in valid_genres}  # map lowercase → canonical

    while True:
        print("\n" + "─" * 65)
        raw_genres = input(
            "  🎭 Enter preferred genre(s) "
            "[e.g.  Action   or   Sci-Fi Action   or   Drama Romance]:\n"
            "  → "
        ).strip()

        if not raw_genres:
            print("  ⚠ Please enter at least one genre.")
            continue

        # Accept comma or space as separator
        tokens = [t.strip() for t in raw_genres.replace(",", " ").split() if t.strip()]

        selected = []
        invalid  = []
        for token in tokens:
            if token.lower() in valid_lower:
                canonical = valid_lower[token.lower()]
                if canonical not in selected:
                    selected.append(canonical)
            else:
                invalid.append(token)

        if invalid:
            print(f"  ⚠ Unrecognised genre(s): {', '.join(invalid)}")
            print(f"    Valid genres: {', '.join(sorted(valid_genres))}")
            if not selected:
                continue      # no valid genres at all — retry

        if selected:
            break

    # ── Optional keywords ─────────────────────────────────────────────────────
    keywords = input(
        "\n  🔍 Optional keywords "
        "(e.g.  space robot future  — or press Enter to skip):\n"
        "  → "
    ).strip()

    return selected, keywords


# =============================================================================
# FUNCTION 12 — main()
# =============================================================================
def main():
    """
    Orchestrates the full recommendation engine loop:

      1.  Print welcome banner
      2.  Build and preprocess 50-movie dataset
      3.  Fit TF-IDF model and compute similarity matrix
      4.  Load persisted user ratings and session history
      5.  Display all available movies
      6.  [LOOP]
            a. Get user genre(s) + optional keywords
            b. Compute top-10 recommendations (hybrid scoring)
            c. Display table and collect user ratings
            d. Save history, export CSV, generate charts
            e. Ask to continue
      7.  Goodbye message
    """
    # ── Banner ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("{}".format(
        "  🎬  AI MOVIE RECOMMENDATION SYSTEM".center(65)))
    print("{}".format(
        "  Content-Based Filtering  •  Cosine Similarity  •  TF-IDF".center(65)))
    print("=" * 65)

    # ── Step 1: Build dataset ─────────────────────────────────────────────────
    print("\n  ⚙  Initialising system…")
    try:
        df_raw  = create_dataset()
        df      = preprocess_data(df_raw.copy())
        print(f"  ✓ Dataset loaded: {len(df)} movies across "
              f"{df['genre'].nunique()} genres")
    except Exception as e:
        print(f"  [FATAL] Dataset creation failed: {e}")
        sys.exit(1)

    # ── Step 2: Build TF-IDF and similarity matrix ────────────────────────────
    try:
        tfidf_matrix, vectorizer, sim_matrix = build_similarity_matrix(df)
        print(f"  ✓ TF-IDF matrix built:  "
              f"{tfidf_matrix.shape[0]} movies × "
              f"{tfidf_matrix.shape[1]} vocabulary terms")
    except Exception as e:
        print(f"  [FATAL] Vectorisation failed: {e}")
        sys.exit(1)

    # ── Step 3: Load history and ratings ──────────────────────────────────────
    history    = load_user_history()
    ratings_df = load_ratings()

    n_hist    = len(history.get("sessions", []))
    n_ratings = len(ratings_df)

    if n_hist > 0 or n_ratings > 0:
        print(f"  ✓ Loaded {n_hist} previous session(s) and "
              f"{n_ratings} saved rating(s)")
    else:
        print("  ✓ No previous history found — starting fresh")

    valid_genres = sorted(df["genre"].unique().tolist())

    # ── Step 4: Show all movies ───────────────────────────────────────────────
    display_all_movies(df_raw)

    # ── Main recommendation loop ──────────────────────────────────────────────
    while True:
        try:
            # ── Get user preferences ──────────────────────────────────────────
            genres, keywords = get_user_input(valid_genres)

            query_str = " ".join(genres) + (" " + keywords if keywords else "")
            print(f"\n  🔍 Finding recommendations for: "
                  f"genres=[{', '.join(genres)}]"
                  + (f"  keywords='{keywords}'" if keywords else ""))

            # ── Reload ratings (may have grown from previous loop) ────────────
            ratings_df = load_ratings()

            # ── Compute recommendations ───────────────────────────────────────
            results = get_recommendations(
                df           = df,
                vectorizer   = vectorizer,
                tfidf_matrix = tfidf_matrix,
                sim_matrix   = sim_matrix,
                genres       = genres,
                keywords     = keywords,
                ratings_df   = ratings_df,
                top_n        = 10
            )

            if results.empty:
                print("  ⚠ No recommendations found. Try different genres or keywords.")
                continue

            # ── Display + collect ratings ─────────────────────────────────────
            results = display_recommendations(results, history)

            # ── Save session history ──────────────────────────────────────────
            save_user_history(history, query_str, results["title"].tolist())
            # Reload history so next iteration has the updated count
            history = load_user_history()

            # ── Export CSV ────────────────────────────────────────────────────
            print("\n  📁 Saving outputs…")
            export_recommendations(results)

            # ── Generate charts ───────────────────────────────────────────────
            plot_results(results, df_raw)

            # ── Summary line ──────────────────────────────────────────────────
            top_title = results.iloc[0]["title"]
            top_pct   = results.iloc[0]["match_pct"]
            print(f"\n  🏆 Best match: '{top_title}' at {top_pct:.1f}% similarity")
            print(f"  📄 Session saved → {HISTORY_JSON}")
            print(f"  ⭐ Ratings file → {RATINGS_CSV}")

        except KeyboardInterrupt:
            print("\n\n  (Interrupted — returning to menu…)")

        # ── Ask to continue ───────────────────────────────────────────────────
        print("\n" + "─" * 65)
        again = input("  🔄 Get another recommendation? (yes / no): ").strip().lower()
        if again not in ("yes", "y", "1", "sure", "ok"):
            break

    # ── Goodbye ───────────────────────────────────────────────────────────────
    total_ratings = len(load_ratings())
    total_sessions = len(load_user_history().get("sessions", []))
    print("\n" + "=" * 65)
    print("  👋  Thanks for using the AI Recommendation System!")
    print(f"      Total sessions  : {total_sessions}")
    print(f"      Total ratings   : {total_ratings}")
    print(f"      Ratings file    : {RATINGS_CSV}")
    print(f"      History file    : {HISTORY_JSON}")
    print(f"      Last export     : {EXPORT_CSV}")
    print("=" * 65 + "\n")


# =============================================================================
# ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    main()
