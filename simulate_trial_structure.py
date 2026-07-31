import random
import pandas as pd
from sim_config import SIM_CONFIG
from personas import PERSONAS
from llm_reply_generator import generate_llm_reply

random.seed(42)

# -----------------------------
# Load initialized agents
# -----------------------------
agents_df = pd.read_csv("initialized_agents.csv")

# Load cleaned Reddit data for seed posts
real_df = pd.read_csv("met_gala_2025_reddit_cleaned.csv")
real_df["timestamp"] = pd.to_datetime(real_df["timestamp"], errors="coerce")

real_posts = real_df[real_df["type"] == "post"].copy()

# -----------------------------
# Helper functions
# -----------------------------
def choose_action(agent_row):
    """Decide if agent acts this timestep, and if so what action."""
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
    """Very simple keyword-based persona matching for ranking."""
    text = str(text).lower()

    keyword_map = {
        "fashion_enthusiast": ["fashion", "look", "outfit", "dress", "theme", "style"],
        "critic_snarker": ["worst", "bad", "ugly", "boring", "missed", "terrible"],
        "celebrity_fan": ["celebrity", "star", "icon", "famous", "rihanna", "zendaya"],
        "casual_observer": ["funny", "wow", "okay", "interesting", "lol"]
    }

    keywords = keyword_map.get(persona, [])
    score = sum(1 for kw in keywords if kw in text)
    return score


def rank_candidates(candidates_df, agent_persona, current_timestep):
    """Simple visibility/ranking score."""
    if candidates_df.empty:
        return candidates_df

    ranked = candidates_df.copy()

    # recency: newer timestep is better
    ranked["recency_score"] = ranked["sim_timestep"].apply(
        lambda x: 1 / (1 + max(current_timestep - x, 0))
    )

    # engagement: simple normalized score
    if ranked["score"].max() > 0:
        ranked["engagement_score"] = ranked["score"] / ranked["score"].max()
    else:
        ranked["engagement_score"] = 0

    # persona match: simple keyword match
    ranked["persona_match_score"] = ranked["text"].apply(
        lambda x: persona_match_score(x, agent_persona)
    )

    if ranked["persona_match_score"].max() > 0:
        ranked["persona_match_score"] = (
            ranked["persona_match_score"] / ranked["persona_match_score"].max()
        )

    weights = SIM_CONFIG["ranking_weights"]

    ranked["visibility_score"] = (
        weights["recency"] * ranked["recency_score"] +
        weights["engagement"] * ranked["engagement_score"] +
        weights["persona_match"] * ranked["persona_match_score"]
    )

    ranked = ranked.sort_values("visibility_score", ascending=False)
    return ranked


def generate_placeholder_post(agent_row):
    persona = agent_row["persona"]

    templates = {
        "fashion_enthusiast": "This look really fits the Met Gala theme. The styling details are so good.",
        "critic_snarker": "This is exactly the kind of Met Gala look people will overhype for no reason.",
        "celebrity_fan": "I only care that my favorite celebrity showed up and looked incredible.",
        "casual_observer": "Some of these Met Gala outfits are interesting, but I am not fully convinced."
    }

    return templates.get(persona, "Met Gala thoughts.")



    

# -----------------------------
# Initialize simulation state
# -----------------------------
simulation_rows = []

# Use sampled real posts as initial visible seed posts
seed_posts = real_posts.sample(
    n=min(SIM_CONFIG["initial_seed_posts"], len(real_posts)),
    random_state=42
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

reply_generation_logs = []
MAX_LLM_REPLIES = 20
llm_reply_count = 0
# -----------------------------
# Run timesteps
# -----------------------------
sim_counter = len(sim_df)

for t in range(1, SIM_CONFIG["num_timesteps"] + 1):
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
            target_probs = SIM_CONFIG["reply_target_probs"]
            target_type = "post" if random.random() < target_probs["reply_to_post"] else "comment"

            candidates = sim_df[sim_df["type"] == target_type].copy()

            if candidates.empty:
                continue
        

            ranked_candidates = rank_candidates(candidates, agent["persona"], t)

            # take top few visible items, then randomly choose among them
            top_k = ranked_candidates.head(min(5, len(ranked_candidates)))
            target = top_k.sample(1).iloc[0]

            sim_counter += 1
            new_comment_id = f"sim_{sim_counter}"

            is_top_level = True if target["type"] == "post" else False
            # Use LLM only for a limited number of replies in this first trial
            if llm_reply_count < MAX_LLM_REPLIES:
                final_reply_text, used_fallback, raw_text = generate_llm_reply(agent, target["text"])
                llm_attempted = True
                llm_reply_count += 1
            else:
                final_reply_text = "Interesting point."
                used_fallback = False
                raw_text = ""
                llm_attempted = False
            
            reply_generation_logs.append({
        "sim_id": new_comment_id,
        "timestep": t,
        "agent_id": agent["agent_id"],
        "persona": agent["persona"],
        "target_type": target["type"],
        "parent_sim_id": target["sim_id"],
        "parent_text": target["text"],
        "generated_reply_final": final_reply_text,
        "llm_attempted": llm_attempted,
        "used_fallback": used_fallback,
        "raw_model_output": raw_text
    })
            sim_df = pd.concat([
        sim_df,
        pd.DataFrame([{
            "sim_id": new_comment_id,
            "type": "comment",
            "agent_id": agent["agent_id"],
            "persona": agent["persona"],
            "text": final_reply_text,
            "parent_sim_id": target["sim_id"],
            "root_post_sim_id": target["root_post_sim_id"] if pd.notna(target["root_post_sim_id"]) else target["sim_id"],
            "score": 1,
            "sim_timestep": t,
            "is_top_level": is_top_level
        }])
    ], ignore_index=True)


# -----------------------------
# Save output
# -----------------------------
sim_df.to_csv("simulation_trial_structure.csv", index=False)
reply_log_df = pd.DataFrame(reply_generation_logs)
reply_log_df.to_csv("reply_generation_log.csv", index=False)
print(reply_log_df["llm_attempted"].value_counts())
print(reply_log_df["used_fallback"].value_counts())

# -----------------------------
# Basic summaries
# -----------------------------
print("Simulation output shape:", sim_df.shape)
print("\nType counts:")
print(sim_df["type"].value_counts())

print("\nPersona counts:")
print(sim_df["persona"].value_counts())

sim_comments = sim_df[sim_df["type"] == "comment"].copy()
sim_posts = sim_df[sim_df["type"] == "post"].copy()

print("\nTop-level vs nested replies:")
if not sim_comments.empty:
    print(sim_comments["is_top_level"].value_counts())

comments_per_root_post = sim_comments.groupby("root_post_sim_id").size()

print("\nComments per root post summary:")
if not comments_per_root_post.empty:
    print(comments_per_root_post.describe())

print("\nLLM-generated replies attempted:", llm_reply_count)
print("Reply generation log saved to reply_generation_log.csv")


print("\nSaved to simulation_trial_structure.csv")