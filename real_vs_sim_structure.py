import matplotlib.pyplot as plt
import numpy as np

categories = ["Posts", "Comments", "Top-level\nreplies", "Nested\nreplies"]
real = [19, 428, 197, 231]
sim = [14, 192, 98, 94]

x = np.arange(len(categories))
width = 0.35

plt.figure(figsize=(8,5))
plt.bar(x - width/2, real, width, label="Real Reddit")
plt.bar(x + width/2, sim, width, label="Simulated trial")

plt.xticks(x, categories)
plt.ylabel("Count")
plt.title("Real vs Simulated Discussion Structure")
plt.legend()
plt.tight_layout()
plt.savefig("real_vs_sim_structure.png")
plt.show()