import json
from pathlib import Path

import pandas as pd


INPUT_PATH = Path("met_gala_2025_reddit_cleaned.csv")
OUTPUT_DIR = Path("derived_features")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def safe_float(value):
    if pd.isna(value):
        return None
    return float(value)


def safe_int(value):
    if pd.isna(value):
        return None
    return int(value)


def main():
    ensure_dir(OUTPUT_DIR)

    # -----------------------------
    # 1. Load data
    # -----------------------------
    df = pd.read_csv(INPUT_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    posts_df = df[df["type"] == "post"].copy()
    comments_df = df[df["type"] == "comment"].copy()

    # Basic safety
    comments_df = comments_df.dropna(subset=["comment_id", "post_id", "timestamp"])
    posts_df = posts_df.dropna(subset=["post_id", "timestamp"])

    # -----------------------------
    # 2. Author activity
    # -----------------------------
    author_activity = (
        comments_df.groupby("author")
        .size()
        .reset_index(name="comment_count")
        .sort_values("comment_count", ascending=False)
    )

    total_commenting_authors = len(author_activity)

    one_comment_authors = (author_activity["comment_count"] == 1).sum()
    two_to_three_comment_authors = (
        (author_activity["comment_count"] >= 2) &
        (author_activity["comment_count"] <= 3)
    ).sum()
    four_plus_comment_authors = (author_activity["comment_count"] >= 4).sum()

    author_activity.to_csv(OUTPUT_DIR / "real_author_activity.csv", index=False)

    # -----------------------------
    # 3. Reply structure
    # -----------------------------
    if "is_top_level" in comments_df.columns:
        top_level_count = int(comments_df["is_top_level"].sum())
        nested_count = int((~comments_df["is_top_level"]).sum())
    else:
        # Fallback: infer from parent_id prefix
        top_level_count = int(comments_df["parent_id"].astype(str).str.startswith("t3_").sum())
        nested_count = int(comments_df["parent_id"].astype(str).str.startswith("t1_").sum())

    reply_structure_df = pd.DataFrame({
        "reply_type": ["top_level", "nested"],
        "count": [top_level_count, nested_count],
        "proportion": [
            top_level_count / len(comments_df) if len(comments_df) else 0.0,
            nested_count / len(comments_df) if len(comments_df) else 0.0,
        ]
    })
    reply_structure_df.to_csv(OUTPUT_DIR / "real_reply_structure.csv", index=False)

    # -----------------------------
    # 4. Cascades: comments per root post
    # For current Reddit data, root post = post_id
    # -----------------------------
    cascade_sizes = (
        comments_df.groupby("post_id")
        .size()
        .reset_index(name="comment_count")
        .sort_values("comment_count", ascending=False)
    )
    cascade_sizes.to_csv(OUTPUT_DIR / "real_cascade_sizes.csv", index=False)

    # -----------------------------
    # 5. Comment length distribution
    # -----------------------------
    if "length" not in comments_df.columns:
        comments_df["length"] = comments_df["text"].astype(str).str.len()

    comment_lengths = comments_df[["comment_id", "length"]].copy()
    comment_lengths.to_csv(OUTPUT_DIR / "real_comment_lengths.csv", index=False)

    # -----------------------------
    # 6. Daily activity
    # -----------------------------
    df["date"] = df["timestamp"].dt.date
    daily_activity = (
        df.groupby(["date", "type"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
        .rename_axis(None, axis=1)
    )

    if "post" not in daily_activity.columns:
        daily_activity["post"] = 0
    if "comment" not in daily_activity.columns:
        daily_activity["comment"] = 0

    daily_activity = daily_activity[["date", "post", "comment"]]
    daily_activity.to_csv(OUTPUT_DIR / "real_daily_activity.csv", index=False)

    # -----------------------------
    # 7. Optional: reply delay distribution
    # child comment timestamp - parent comment timestamp
    # only for comment-to-comment replies
    # -----------------------------
    comment_lookup = comments_df[["comment_id", "timestamp"]].copy()
    comment_lookup["comment_key"] = "t1_" + comment_lookup["comment_id"].astype(str)
    comment_lookup = comment_lookup.rename(columns={"timestamp": "parent_timestamp"})

    nested_replies = comments_df[comments_df["parent_id"].astype(str).str.startswith("t1_")].copy()
    nested_replies = nested_replies.merge(
        comment_lookup[["comment_key", "parent_timestamp"]],
        left_on="parent_id",
        right_on="comment_key",
        how="left"
    )
    nested_replies["reply_delay_minutes"] = (
        (nested_replies["timestamp"] - nested_replies["parent_timestamp"])
        .dt.total_seconds() / 60.0
    )

    reply_delays = nested_replies[["comment_id", "parent_id", "reply_delay_minutes"]].copy()
    reply_delays.to_csv(OUTPUT_DIR / "real_reply_delays.csv", index=False)

    # -----------------------------
    # 8. JSON summary
    # -----------------------------
    author_stats = author_activity["comment_count"].describe()
    cascade_stats = cascade_sizes["comment_count"].describe() if len(cascade_sizes) else pd.Series(dtype=float)
    length_stats = comments_df["length"].describe()
    reply_delay_stats = reply_delays["reply_delay_minutes"].dropna().describe()

    summary = {
        "dataset": {
            "total_rows": safe_int(len(df)),
            "posts": safe_int(len(posts_df)),
            "comments": safe_int(len(comments_df)),
            "unique_authors_all": safe_int(df["author"].nunique(dropna=True)),
            "unique_commenting_authors": safe_int(total_commenting_authors),
            "date_min": str(df["timestamp"].min()),
            "date_max": str(df["timestamp"].max()),
        },
        "author_activity": {
            "mean_comments_per_commenting_author": safe_float(author_stats.get("mean")),
            "median_comments_per_commenting_author": safe_float(author_stats.get("50%")),
            "max_comments_by_one_author": safe_float(author_stats.get("max")),
            "pct_authors_with_1_comment": safe_float(one_comment_authors / total_commenting_authors if total_commenting_authors else 0.0),
            "pct_authors_with_2_to_3_comments": safe_float(two_to_three_comment_authors / total_commenting_authors if total_commenting_authors else 0.0),
            "pct_authors_with_4plus_comments": safe_float(four_plus_comment_authors / total_commenting_authors if total_commenting_authors else 0.0),
        },
        "reply_structure": {
            "top_level_count": safe_int(top_level_count),
            "nested_count": safe_int(nested_count),
            "top_level_proportion": safe_float(top_level_count / len(comments_df) if len(comments_df) else 0.0),
            "nested_proportion": safe_float(nested_count / len(comments_df) if len(comments_df) else 0.0),
        },
        "cascade_sizes": {
            "num_root_posts_with_comments": safe_int(len(cascade_sizes)),
            "mean_comments_per_post": safe_float(cascade_stats.get("mean")),
            "median_comments_per_post": safe_float(cascade_stats.get("50%")),
            "max_comments_per_post": safe_float(cascade_stats.get("max")),
        },
        "comment_lengths": {
            "mean_length": safe_float(length_stats.get("mean")),
            "median_length": safe_float(length_stats.get("50%")),
            "p75_length": safe_float(length_stats.get("75%")),
            "max_length": safe_float(length_stats.get("max")),
        },
        "reply_delays_minutes_nested_only": {
            "count": safe_float(reply_delay_stats.get("count")) if len(reply_delay_stats) else 0.0,
            "mean": safe_float(reply_delay_stats.get("mean")) if len(reply_delay_stats) else None,
            "median": safe_float(reply_delay_stats.get("50%")) if len(reply_delay_stats) else None,
            "p75": safe_float(reply_delay_stats.get("75%")) if len(reply_delay_stats) else None,
            "max": safe_float(reply_delay_stats.get("max")) if len(reply_delay_stats) else None,
        }
    }

    with open(OUTPUT_DIR / "real_feature_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # -----------------------------
    # 9. Console summary
    # -----------------------------
    print("Saved outputs to:", OUTPUT_DIR.resolve())
    print("\nDataset summary")
    print(json.dumps(summary["dataset"], indent=2))

    print("\nAuthor activity summary")
    print(json.dumps(summary["author_activity"], indent=2))

    print("\nReply structure summary")
    print(json.dumps(summary["reply_structure"], indent=2))

    print("\nCascade summary")
    print(json.dumps(summary["cascade_sizes"], indent=2))

    print("\nComment length summary")
    print(json.dumps(summary["comment_lengths"], indent=2))

    print("\nReply delay summary")
    print(json.dumps(summary["reply_delays_minutes_nested_only"], indent=2))


if __name__ == "__main__":
    main()