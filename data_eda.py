import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Load cleaned data
# -----------------------------
df = pd.read_csv("met_gala_2025_reddit_cleaned.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

posts_df = df[df["type"] == "post"].copy()
comments_df = df[df["type"] == "comment"].copy()

print("Dataset shape:", df.shape)
print("\nType counts:")
print(df["type"].value_counts())

print("\nDate range:")
print(df["timestamp"].min(), "to", df["timestamp"].max())

print("\nUnique posts:", posts_df["post_id"].nunique())
print("Unique comments:", comments_df["comment_id"].nunique())
print("Unique authors:", df["author"].nunique())

# -----------------------------
# 1. Basic text length analysis
# -----------------------------
print("\nOverall text length summary:")
print(df["length"].describe())

print("\nComment length summary:")
print(comments_df["length"].describe())

print("\nPost length summary:")
print(posts_df["length"].describe())

plt.figure(figsize=(8,5))
comments_df["length"].hist(bins=30)
plt.title("Comment Length Distribution")
plt.xlabel("Comment length")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("eda_comment_length_distribution.png")
plt.show()

# -----------------------------
# 2. Score / engagement analysis
# -----------------------------
print("\nComment score summary:")
print(comments_df["score"].describe())

print("\nPost score summary:")
print(posts_df["score"].describe())

plt.figure(figsize=(8,5))
comments_df["score"].hist(bins=30)
plt.title("Comment Score Distribution")
plt.xlabel("Comment score")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("eda_comment_score_distribution.png")
plt.show()

# -----------------------------
# 3. Comments per post
# -----------------------------
comments_per_post = comments_df.groupby("post_id").size().sort_values(ascending=False)

print("\nComments per post summary:")
print(comments_per_post.describe())

print("\nTop 10 posts by number of comments:")
print(comments_per_post.head(10))

plt.figure(figsize=(8,5))
comments_per_post.hist(bins=15)
plt.title("Comments per Post Distribution")
plt.xlabel("Number of comments")
plt.ylabel("Number of posts")
plt.tight_layout()
plt.savefig("eda_comments_per_post_distribution.png")
plt.show()

# -----------------------------
# 4. Top-level vs nested replies
# -----------------------------
print("\nTop-level vs nested replies:")
print(comments_df["is_top_level"].value_counts())

top_level_pct = comments_df["is_top_level"].mean() * 100
print(f"\nPercentage of top-level comments: {top_level_pct:.2f}%")

# -----------------------------
# 5. Activity over time
# -----------------------------
df["date"] = df["timestamp"].dt.date
daily_activity = df.groupby(["date", "type"]).size().unstack(fill_value=0)

print("\nDaily activity:")
print(daily_activity)

daily_activity.plot(figsize=(10,5), marker="o")
plt.title("Daily Reddit Activity Over Time")
plt.xlabel("Date")
plt.ylabel("Number of actions")
plt.tight_layout()
plt.savefig("eda_daily_activity.png")
plt.show()

# -----------------------------
# 6. Author activity
# -----------------------------
author_activity = comments_df.groupby("author").size().sort_values(ascending=False)

print("\nAuthor activity summary (comments per author):")
print(author_activity.describe())

print("\nTop 10 most active commenters:")
print(author_activity.head(10))

plt.figure(figsize=(8,5))
author_activity.hist(bins=20)
plt.title("Comments per Author Distribution")
plt.xlabel("Comments per author")
plt.ylabel("Number of authors")
plt.tight_layout()
plt.savefig("eda_comments_per_author_distribution.png")
plt.show()

# -----------------------------
# 7. Parent type summary
# -----------------------------
comments_df["parent_type"] = comments_df["parent_id"].astype(str).str[:2]

print("\nParent type counts:")
print(comments_df["parent_type"].value_counts())
# t3 = reply to post
# t1 = reply to another comment