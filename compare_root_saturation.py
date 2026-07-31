import random
import pandas as pd
from pathlib import Path
from scipy.stats import ks_2samp

# -----------------------------
# Fixed current best baseline
# -----------------------------
NUM_AGENTS = 30
NUM_TIMESTEPS = 72
INITIAL_SEED_POSTS = 10

ACTIVITY_GROUPS = {
    "high": {"count": 5, "act_prob": 0.35},
    "medium": {"count": 8, "act_prob": 0.18},
    "low": {"count": 17, "act_prob": 0.06}
}

ACTION_PROBS_IF_ACTIVE = {
    "post": 0.04038031319910515,
    "reply": 0.9096196868008949,
    "ignore": 0.05
}

REPLY_TARGET_PROBS = {
    "reply_to_post": 0.4602803738317757,
    "reply_to_comment": 0.5397196261682243
}

RANKING_WEIGHTS = {
    "recency": 0.45,
    "engagement": 0.30,
    "persona_match": 0.25
}

TOP_K = 5

SATURATION_CONFIGS = {
    "delta_0.00": 0.00,
    "delta_0.03": 0.03,
    "delta_0.06": 0.06,
    "delta_0.10": 0.10
}

PERSONAS = {
    "fashion_enthusiast": {
        "tone": "positive, style-focused, expressive",
        "interests": ["outfits", "design", "fashion theme", "red carpet looks"],
        "reply_style": "enthusiastic and descriptive"
    },
    "critic_snarker": {
        "tone": "sarcastic, critical, blunt",
        "interests": ["worst looks", "theme misses", "celebrity behavior"],
        "reply_style": "sharp and judgmental"
    },
    "celebrity_fan": {
        "tone": "excited, reactive, celebrity-focused",
        "interests": ["famous names", "drama", "appearances", "pop culture"],
        "reply_style": "emotional and fandom-driven"
    },
    "casual_observer": {
        "tone": "short, neutral, lightly opinionated",
        "interests": ["general reactions", "simple likes/dislikes"],
        "reply_style": "brief and conversational"
    }
}

OUTPUT_DIR = Path("root_saturation_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# -----------------------------
# Load data
# -----------------------------
real_df = pd.read_csv("met_gala_2025_reddit_cleaned.csv")
real_df["timestamp"] = pd.to_datetime(real_df["timestamp"], errors="coerce")
real_posts = real_df[real_df["type"] == "post"].copy()

real_cascade_df = pd.read_csv("derived_features/real_cascade_sizes.csv")
real_cascades = real_cascade_df["comment_count"].tolist()


# -----------------------------
# Helpers
# -----------------------------
def build_agents(seed=42):
    random.seed(seed)

    activity_assignment = []
    for group_name, group_info in ACTIVITY_GROUPS.items():
        activity_assignment.extend([group_name] * group_info["count"])
    random.shuffle(activity_assignment)

    persona_names = list(PERSONAS.keys())
    base_count = NUM_AGENTS // len(persona_names)
    remainder = NUM_AGENTS % len(persona_names)

    persona_assignment = []
    for i, persona_name in enumerate(persona_names):
        count = base_count + (1 if i < remainder else 0)
        persona_assignment.extend([persona_name] * count)
    random.shuffle(persona_assignment)

    agents = []
    for i in range(NUM_AGENTS):
        persona_name = persona_assignment[i]
        activity_group = activity_assignment[i]

        agents.append({
            "agent_id": f"agent_{i+1}",
            "persona": persona_name,
            "tone": PERSONAS[persona_name]["tone"],
            "interests": " | ".join(PERSONAS[persona_name]["interests"]),
            "reply_style": PERSONAS[persona_name]["reply_style"],
            "activity_group": activity_group,
            "act_prob": ACTIVITY_GROUPS[activity_group]["act_prob"],
            "post_prob_if_active": ACTION_PROBS_IF_ACTIVE["post"],
            "reply_prob_if_active": ACTION_PROBS_IF_ACTIVE["reply"],
            "ignore_prob_if_active": ACTION_PROBS_IF_ACTIVE["ignore"]
        })

    return pd.DataFrame(agents)


def choose_action(agent_row):
    if random.random() > agent_row["act_prob"]:
        return "ignore"

    probs = {
        "post": agent_row["post_prob_if_active"],
        "reply": agent_row["reply_prob_if_active"],
        "ignore": agent_row["ignore_prob_if_active"]
    }

    r = random.random()
    cumulative = 0
    for action, p in probs.items():
        cumulative += p
        if r <= cumulative:
            return action

    return "ignore"


def persona_match_score(text, persona):
    text = str(text).lower()
    keyword_map = {
        "fashion_enthusiast": ["fashion", "look", "outfit", "dress", "theme", "style"],
        "critic_snarker": ["worst", "bad", "ugly", "boring", "missed", "terrible"],
        "celebrity_fan": ["celebrity", "star", "icon", "famous", "rihanna", "zendaya"],
        "casual_observer": ["funny", "wow", "okay", "interesting", "lol"]
    }
    keywords = keyword_map.get(persona, [])
    return sum(1 for kw in keywords if kw in text)


def compute_root_comment_counts(sim_df):
    sim_comments = sim_df[sim_df["type"] == "comment"].copy()
    if sim_comments.empty:
        return {}
    root_counts = sim_comments.groupby("root_post_sim_id").size().to_dict()
    return root_counts


def rank_candidates(candidates_df, agent_persona, current_timestep, sim_df, delta):
    if candidates_df.empty:
        return candidates_df

    ranked = candidates_df.copy()

    ranked["recency_score"] = ranked["sim_timestep"].apply(
        lambda x: 1 / (1 + max(current_timestep - x, 0))
    )

    if ranked["score"].max() > 0:
        ranked["engagement_score"] = ranked["score"] / ranked["score"].max()
    else:
        ranked["engagement_score"] = 0

    ranked["persona_match_score"] = ranked["text"].apply(
        lambda x: persona_match_score(x, agent_persona)
    )

    if ranked["persona_match_score"].max() > 0:
        ranked["persona_match_score"] = (
            ranked["persona_match_score"] / ranked["persona_match_score"].max()
        )

    ranked["base_visibility_score"] = (
        RANKING_WEIGHTS["recency"] * ranked["recency_score"] +
        RANKING_WEIGHTS["engagement"] * ranked["engagement_score"] +
        RANKING_WEIGHTS["persona_match"] * ranked["persona_match_score"]
    )

    # Root saturation penalty
    root_counts = compute_root_comment_counts(sim_df)

    def get_root_size(row):
        root_id = row["root_post_sim_id"]
        if pd.isna(root_id):
            return 0
        return root_counts.get(root_id, 0)

    ranked["root_comment_count"] = ranked.apply(get_root_size, axis=1)
    ranked["visibility_score"] = ranked["base_visibility_score"] / (
        1 + delta * ranked["root_comment_count"]
    )

    return ranked.sort_values("visibility_score", ascending=False)


def generate_placeholder_post(agent_row):
    templates = {
        "fashion_enthusiast": "This look really fits the Met Gala theme. The styling details are so good.",
        "critic_snarker": "This is exactly the kind of Met Gala look people will overhype for no reason.",
        "celebrity_fan": "I only care that my favorite celebrity showed up and looked incredible.",
        "casual_observer": "Some of these Met Gala outfits are interesting, but I am not fully convinced."
    }
    return templates.get(agent_row["persona"], "Met Gala thoughts.")


def generate_placeholder_reply(agent_row, parent_text):
    templates = {
        "fashion_enthusiast": "I actually like this take. The outfit details make more sense the longer you look at it.",
        "critic_snarker": "No, this still does not work for me. It feels messy and overpraised.",
        "celebrity_fan": "I get what you mean, but I am still obsessed with the celebrity energy here.",
        "casual_observer": "Fair point. I can see both sides on this one."
    }
    return templates.get(agent_row["persona"], "Interesting point.")


def run_simulation(config_name, delta, seed=42):
    random.seed(seed)
    agents_df = build_agents(seed=seed)

    simulation_rows = []

    seed_posts = real_posts.sample(
        n=min(INITIAL_SEED_POSTS, len(real_posts)),
        random_state=seed
    ).copy()

    for i, (_, row) in enumerate(seed_posts.iterrows(), start=1):
        simulation_rows.append({
            "sim_id": f"seed_post_{i}",
            "type": "post",
            "agent_id": None,
            "persona": "seed_content",
            "text": row["text"],
            "parent_sim_id": None,
            "root_post_sim_id": f"seed_post_{i}",
            "score": max(1, int(row["score"])),
            "sim_timestep": 0,
            "is_top_level": False
        })

    sim_df = pd.DataFrame(simulation_rows)
    sim_counter = len(sim_df)

    for t in range(1, NUM_TIMESTEPS + 1):
        for _, agent in agents_df.iterrows():
            action = choose_action(agent)

            if action == "ignore":
                continue

            if action == "post" and t <= 12:
                sim_counter += 1
                new_post_id = f"sim_{sim_counter}"

                sim_df = pd.concat([
                    sim_df,
                    pd.DataFrame([{
                        "sim_id": new_post_id,
                        "type": "post",
                        "agent_id": agent["agent_id"],
                        "persona": agent["persona"],
                        "text": generate_placeholder_post(agent),
                        "parent_sim_id": None,
                        "root_post_sim_id": new_post_id,
                        "score": 1,
                        "sim_timestep": t,
                        "is_top_level": False
                    }])
                ], ignore_index=True)

            elif action == "reply":
                target_type = (
                    "post"
                    if random.random() < REPLY_TARGET_PROBS["reply_to_post"]
                    else "comment"
                )

                candidates = sim_df[sim_df["type"] == target_type].copy()
                if candidates.empty:
                    continue

                ranked_candidates = rank_candidates(
                    candidates,
                    agent["persona"],
                    t,
                    sim_df,
                    delta
                )

                top_k_df = ranked_candidates.head(min(TOP_K, len(ranked_candidates)))
                target = top_k_df.sample(1, random_state=random.randint(1, 100000)).iloc[0]

                sim_counter += 1
                new_comment_id = f"sim_{sim_counter}"
                is_top_level = True if target["type"] == "post" else False

                sim_df = pd.concat([
                    sim_df,
                    pd.DataFrame([{
                        "sim_id": new_comment_id,
                        "type": "comment",
                        "agent_id": agent["agent_id"],
                        "persona": agent["persona"],
                        "text": generate_placeholder_reply(agent, target["text"]),
                        "parent_sim_id": target["sim_id"],
                        "root_post_sim_id": target["root_post_sim_id"] if pd.notna(target["root_post_sim_id"]) else target["sim_id"],
                        "score": 1,
                        "sim_timestep": t,
                        "is_top_level": is_top_level
                    }])
                ], ignore_index=True)

    sim_df.to_csv(OUTPUT_DIR / f"{config_name}_simulation_output.csv", index=False)

    sim_comments = sim_df[sim_df["type"] == "comment"].copy()
    sim_posts = sim_df[sim_df["type"] == "post"].copy()

    top_level = int(sim_comments["is_top_level"].sum()) if len(sim_comments) else 0
    nested = int((~sim_comments["is_top_level"]).sum()) if len(sim_comments) else 0

    sim_cascades = sim_comments.groupby("root_post_sim_id").size().tolist() if len(sim_comments) else []
    ks_stat, p_value = ks_2samp(real_cascades, sim_cascades) if sim_cascades else (None, None)

    summary = {
        "config_name": config_name,
        "delta": delta,
        "posts": int(len(sim_posts)),
        "comments": int(len(sim_comments)),
        "top_level_replies": top_level,
        "nested_replies": nested,
        "sim_num_roots": len(sim_cascades),
        "mean_comments_per_root_post": float(pd.Series(sim_cascades).mean()) if sim_cascades else 0.0,
        "median_comments_per_root_post": float(pd.Series(sim_cascades).median()) if sim_cascades else 0.0,
        "max_comments_per_root_post": float(max(sim_cascades)) if sim_cascades else 0.0,
        "ks_statistic": ks_stat,
        "p_value": p_value
    }

    return summary


def main():
    all_summaries = []

    for config_name, delta in SATURATION_CONFIGS.items():
        print(f"Running saturation config: {config_name}")
        summary = run_simulation(config_name, delta, seed=42)
        all_summaries.append(summary)

    summary_df = pd.DataFrame(all_summaries)
    summary_df.to_csv(OUTPUT_DIR / "root_saturation_summary.csv", index=False)

    print("\n=== Root Saturation Summary ===")
    print(summary_df)


if __name__ == "__main__":
    main()