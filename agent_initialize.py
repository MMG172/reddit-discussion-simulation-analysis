import random
import pandas as pd

# import from wherever you saved them
# Example:
# from simulation_config import SIM_CONFIG
# from personas import PERSONAS

from sim_config import SIM_CONFIG
from personas import PERSONAS


def build_agent_list(sim_config, personas, seed=42):
    random.seed(seed)

    num_agents = sim_config["num_agents"]
    activity_groups = sim_config["activity_groups"]
    action_probs = sim_config["action_probs_if_active"]

    # -------------------------
    # 1. Validate activity counts
    # -------------------------
    total_activity_agents = sum(group["count"] for group in activity_groups.values())
    if total_activity_agents != num_agents:
        raise ValueError(
            f"Activity group counts sum to {total_activity_agents}, "
            f"but num_agents is {num_agents}"
        )

    # -------------------------
    # 2. Build activity assignment list
    # -------------------------
    activity_assignment = []
    for group_name, group_info in activity_groups.items():
        activity_assignment.extend([group_name] * group_info["count"])

    random.shuffle(activity_assignment)

    # -------------------------
    # 3. Build persona assignment list
    #    roughly balanced across persona types
    # -------------------------
    persona_names = list(personas.keys())
    num_personas = len(persona_names)

    base_count = num_agents // num_personas
    remainder = num_agents % num_personas

    persona_assignment = []
    for i, persona_name in enumerate(persona_names):
        count = base_count + (1 if i < remainder else 0)
        persona_assignment.extend([persona_name] * count)

    random.shuffle(persona_assignment)

    # -------------------------
    # 4. Create agents
    # -------------------------
    agents = []

    for i in range(num_agents):
        persona_name = persona_assignment[i]
        activity_group = activity_assignment[i]

        persona_info = personas[persona_name]
        activity_info = activity_groups[activity_group]

        agent = {
            "agent_id": f"agent_{i+1}",
            "persona": persona_name,
            "tone": persona_info["tone"],
            "interests": " | ".join(persona_info["interests"]),
            "reply_style": persona_info["reply_style"],
            "activity_group": activity_group,
            "act_prob": activity_info["act_prob"],
            "post_prob_if_active": action_probs["post"],
            "reply_prob_if_active": action_probs["reply"],
            "ignore_prob_if_active": action_probs["ignore"]
        }

        agents.append(agent)

    return pd.DataFrame(agents)


# -------------------------
# Build and inspect agents
# -------------------------
agents_df = build_agent_list(SIM_CONFIG, PERSONAS, seed=42)

print("Agents shape:", agents_df.shape)
print("\nPersona counts:")
print(agents_df["persona"].value_counts())

print("\nActivity group counts:")
print(agents_df["activity_group"].value_counts())

print("\nSample agents:")
print(agents_df.head(10))

agents_df.to_csv("initialized_agents.csv", index=False)
print("\nSaved to initialized_agents.csv")