SIM_CONFIG = {
    "num_agents": 30,
    "num_persona_types": 4,
    "num_timesteps": 72,   # e.g. 72 hourly steps = 3 days
    "initial_seed_posts": 8,

    # activity mix based on heavy inequality in author participation
    "activity_groups": {
        "high": {"count": 5, "act_prob": 0.35},
        "medium": {"count": 8, "act_prob": 0.18},
        "low": {"count": 17, "act_prob": 0.06}
    },

    # based on your observed reply structure
    "reply_target_probs": {
        "reply_to_post": 0.46,
        "reply_to_comment": 0.54
    },

    # keep first trial simple
    "action_probs_if_active": {
        "post": 0.05,
        "reply": 0.85,
        "ignore": 0.10
    },

    # simple ranking / visibility
    "ranking_weights": {
        "recency": 0.35,
        "engagement": 0.45,
        "persona_match": 0.20
    },

    # text generation guidance for first trial
    "comment_length_target": {
        "typical_min": 20,
        "typical_max": 200,
        "rare_long_comment": True
    }
}