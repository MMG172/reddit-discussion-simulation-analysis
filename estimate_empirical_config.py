import json
from pathlib import Path
import pandas as pd 


SUMMARY_PATH = Path("derived_features/real_feature_summary.json")
AUTHOR_ACTIVITY_PATH = Path("derived_features/real_author_activity.csv")
OUTPUT_PATH = Path("derived_features/empirical_config_suggestions.json")

NUM_AGENTS_BASELINE = 30


def largest_remainder_allocation(proportions: dict, total: int) -> dict:
    raw = {k: proportions[k] * total for k in proportions}
    floored = {k: int(raw[k]) for k in raw}
    remainder = total - sum(floored.values())

    fractional_parts = sorted(
        [(k, raw[k] - floored[k]) for k in raw],
        key=lambda x: x[1],
        reverse=True
    )

    for i in range(remainder):
        floored[fractional_parts[i][0]] += 1

    return floored


def main():
    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        summary = json.load(f)

    author_df = pd.read_csv(AUTHOR_ACTIVITY_PATH)

    # -----------------------------
    # 1. Activity group proportions from real author activity
    # -----------------------------
    low_df = author_df[author_df["comment_count"] == 1]
    med_df = author_df[(author_df["comment_count"] >= 2) & (author_df["comment_count"] <= 3)]
    high_df = author_df[author_df["comment_count"] >= 4]

    total_authors = len(author_df)

    group_proportions = {
        "low": len(low_df) / total_authors if total_authors else 0.0,
        "medium": len(med_df) / total_authors if total_authors else 0.0,
        "high": len(high_df) / total_authors if total_authors else 0.0,
    }

    group_counts_for_30 = largest_remainder_allocation(group_proportions, NUM_AGENTS_BASELINE)

    group_mean_comment_counts = {
        "low": float(low_df["comment_count"].mean()) if len(low_df) else None,
        "medium": float(med_df["comment_count"].mean()) if len(med_df) else None,
        "high": float(high_df["comment_count"].mean()) if len(high_df) else None,
    }

    # -----------------------------
    # 2. Reply target probabilities directly from data
    # -----------------------------
    reply_target_probs = {
        "reply_to_post": summary["reply_structure"]["top_level_proportion"],
        "reply_to_comment": summary["reply_structure"]["nested_proportion"]
    }

    # -----------------------------
    # 3. Timestep interpretation from reply delay
    # -----------------------------
    median_reply_delay_min = summary["reply_delays_minutes_nested_only"]["median"]

    if median_reply_delay_min is None:
        suggested_timestep_minutes = 60
    else:
        # round to nearest sensible unit
        if median_reply_delay_min < 30:
            suggested_timestep_minutes = 30
        elif median_reply_delay_min < 90:
            suggested_timestep_minutes = 60
        else:
            suggested_timestep_minutes = 120

    # -----------------------------
    # 4. Observed post/reply mix among observed actions
    # Ignore is not observable from Reddit logs
    # -----------------------------
    posts = summary["dataset"]["posts"]
    comments = summary["dataset"]["comments"]
    total_observed_actions = posts + comments

    observed_action_mix = {
        "post_given_observed_action": posts / total_observed_actions if total_observed_actions else 0.0,
        "reply_given_observed_action": comments / total_observed_actions if total_observed_actions else 0.0
    }

    # Keep ignore as heuristic for now
    ignore_prob_heuristic = 0.05
    suggested_action_probs_if_active = {
        "post": observed_action_mix["post_given_observed_action"] * (1 - ignore_prob_heuristic),
        "reply": observed_action_mix["reply_given_observed_action"] * (1 - ignore_prob_heuristic),
        "ignore": ignore_prob_heuristic
    }

    # -----------------------------
    # 5. Text-length guidance
    # -----------------------------
    suggested_text_targets = {
        "comment_typical_median": summary["comment_lengths"]["median_length"],
        "comment_typical_upper": summary["comment_lengths"]["p75_length"],
        "comment_max_observed": summary["comment_lengths"]["max_length"]
    }

    # -----------------------------
    # 6. Suggested config summary
    # -----------------------------
    empirical_config = {
        "notes": {
            "purpose": "Data-derived suggestions for the next simulation iteration",
            "empirical_components": [
                "activity-group proportions",
                "reply target probabilities",
                "timestep interpretation",
                "observed post/reply mix"
            ],
            "still_heuristic": [
                "absolute activation probabilities",
                "ignore probability",
                "visibility weights",
                "total number of agents"
            ]
        },
        "dataset_summary": summary["dataset"],
        "suggested_activity_groups_for_30_agents": {
            "counts": group_counts_for_30,
            "proportions": group_proportions,
            "mean_comment_count_by_group": group_mean_comment_counts
        },
        "suggested_reply_target_probs": reply_target_probs,
        "suggested_timestep_minutes": suggested_timestep_minutes,
        "median_nested_reply_delay_minutes": median_reply_delay_min,
        "observed_action_mix": observed_action_mix,
        "suggested_action_probs_if_active": suggested_action_probs_if_active,
        "suggested_text_targets": suggested_text_targets
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(empirical_config, f, indent=2)

    print("Saved:", OUTPUT_PATH.resolve())
    print(json.dumps(empirical_config, indent=2))


if __name__ == "__main__":
    main()