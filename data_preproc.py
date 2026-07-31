import pandas as pd

df = pd.read_csv("met_gala_reddit_raw.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

print("Original shape:", df.shape)
print(df["type"].value_counts(dropna=False))
print("Raw date range:", df["timestamp"].min(), "to", df["timestamp"].max())

# -----------------------------
# 1. Basic validity filtering
# -----------------------------
df_clean = df.dropna(subset=["type", "post_id", "text", "timestamp"]).copy()
df_clean["text"] = df_clean["text"].astype(str).str.strip()

# Keep posts even if comment_id is null; comments must have comment_id
df_clean = df_clean[
    (df_clean["type"] == "post") |
    ((df_clean["type"] == "comment") & (df_clean["comment_id"].notna()))
].copy()

# Remove deleted/removed/bot-like rows
df_clean = df_clean[
    ~df_clean["text"].str.lower().isin(["[deleted]", "[removed]"])
].copy()

df_clean = df_clean[
    ~df_clean["text"].str.lower().str.contains("i am a bot|automatically", regex=True, na=False)
].copy()

# Remove duplicates
posts = df_clean[df_clean["type"] == "post"].drop_duplicates(subset=["post_id"]).copy()
comments = df_clean[df_clean["type"] == "comment"].drop_duplicates(subset=["comment_id"]).copy()
df_clean = pd.concat([posts, comments], ignore_index=True)

# -----------------------------
# 2. Time window
# -----------------------------
start_date = pd.Timestamp("2025-04-15")
end_date = pd.Timestamp("2025-06-15")

df_clean = df_clean[
    (df_clean["timestamp"] >= start_date) &
    (df_clean["timestamp"] <= end_date)
].copy()

# -----------------------------
# 3. Keep only relevant POSTS
# -----------------------------
post_keywords = r"met gala|metgala"

relevant_posts = df_clean[
    (df_clean["type"] == "post") &
    (df_clean["text"].str.lower().str.contains(post_keywords, regex=True, na=False))
].copy()

relevant_post_ids = set(relevant_posts["post_id"].unique())

# -----------------------------
# 4. Keep ALL comments under those relevant posts
# -----------------------------
relevant_comments = df_clean[
    (df_clean["type"] == "comment") &
    (df_clean["post_id"].isin(relevant_post_ids))
].copy()

df_final = pd.concat([relevant_posts, relevant_comments], ignore_index=True)

# -----------------------------
# 5. Add simple features
# -----------------------------
df_final["length"] = df_final["text"].astype(str).apply(len)

# top-level comment = parent is the post itself
df_final["is_top_level"] = False
mask_comments = df_final["type"] == "comment"
df_final.loc[mask_comments, "is_top_level"] = (
    df_final.loc[mask_comments, "parent_id"].astype(str).str.startswith("t3_")
)

df_final.to_csv("met_gala_2025_reddit_cleaned.csv", index=False)

print("\nFinal cleaned shape:", df_final.shape)
print(df_final["type"].value_counts())
print("Cleaned date range:", df_final["timestamp"].min(), "to", df_final["timestamp"].max())
print("Unique posts:", df_final["post_id"].nunique())
print("Unique comments:", df_final[df_final["type"]=="comment"]["comment_id"].nunique())
print("Unique authors:", df_final["author"].nunique())
print(df_final.head(10))