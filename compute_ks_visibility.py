import pandas as pd
from pathlib import Path
from scipy.stats import ks_2samp

REAL_PATH = Path("derived_features/real_cascade_sizes.csv")
SIM_DIR = Path("visibility_comparison_outputs")

SIM_FILES = {
    "control": SIM_DIR / "control_simulation_output.csv",
    "softer_engagement": SIM_DIR / "softer_engagement_simulation_output.csv",
    "wide_attention": SIM_DIR / "wide_attention_simulation_output.csv"
}

def load_real_cascades():
    real_df = pd.read_csv(REAL_PATH)
    return real_df["comment_count"].tolist()

def load_sim_cascades(path):
    sim_df = pd.read_csv(path)
    sim_comments = sim_df[sim_df["type"] == "comment"].copy()
    cascades = sim_comments.groupby("root_post_sim_id").size().tolist()
    return cascades

def main():
    real_cascades = load_real_cascades()
    results = []

    for name, path in SIM_FILES.items():
        sim_cascades = load_sim_cascades(path)
        ks_stat, p_value = ks_2samp(real_cascades, sim_cascades)

        results.append({
            "config_name": name,
            "ks_statistic": ks_stat,
            "p_value": p_value,
            "real_num_roots": len(real_cascades),
            "sim_num_roots": len(sim_cascades),
            "real_mean": sum(real_cascades) / len(real_cascades),
            "sim_mean": sum(sim_cascades) / len(sim_cascades),
            "real_median": pd.Series(real_cascades).median(),
            "sim_median": pd.Series(sim_cascades).median(),
            "real_max": max(real_cascades),
            "sim_max": max(sim_cascades)
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv(SIM_DIR / "visibility_ks_results.csv", index=False)

    print(results_df)

if __name__ == "__main__":
    main()