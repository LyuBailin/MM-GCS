"""
Generate P@5 Comparison Chart for MM-GCS RAG Module
Replaces the T-stage ROC curve (Figure 4) with a retrieval-focused metric
"""

import os
import warnings
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Output directory
out_dir = os.path.dirname(os.path.abspath(__file__))

# Data from Table 2 (Baseline Comparison)
configs = [
    "Vector-\nOnly",
    "Semantic-\nOnly",
    "Texture-\nOnly",
    "Morph-\nOnly",
    "Physical-\nOnly",
    "MM-GCS\nDefault",
    "MM-GCS\nConservative",
    "MM-GCS\nVec+Tex",
    "MM-GCS\nBalanced"
]

p5_scores = [
    0.140,  # Vector-Only RAG
    0.090,  # Semantic-Only RAG
    0.105,  # Texture-Only RAG
    0.090,  # Morphology-Only RAG
    0.105,  # Physical-Only RAG
    0.120,  # MM-GCS Multimodal (Default)
    0.135,  # MM-GCS Multimodal (Conservative)
    0.125,  # MM-GCS Multimodal (Vector+Texture)
    0.125   # MM-GCS Multimodal (Balanced)
]

# Color scheme: single-modality in blue, MM-GCS multi-modal in orange
colors = ["#4A7EC4"] * 5 + ["#C49A3A"] * 4

def draw_p5_comparison(save_path):
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.set_title("P@5 (Precision at 5) Comparison Across Retrieval Configurations",
                 fontweight="bold", pad=12)

    x = np.arange(len(configs))
    bars = ax.bar(x, p5_scores, color=colors, edgecolor="black", linewidth=0.7, width=0.6)

    # Add value labels on top of each bar
    for bar, val in zip(bars, p5_scores):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.003,
                f"{val:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(configs, fontsize=9)
    ax.set_ylabel("P@5 (Precision at 5)", fontsize=11)
    ax.set_xlabel("Retrieval Configuration", fontsize=11)
    ax.set_ylim(0, 0.18)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # Horizontal line at best P@5
    best_p5 = max(p5_scores)
    ax.axhline(y=best_p5, color="#D62728", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.text(len(configs) - 0.5, best_p5 + 0.005, f"Best: {best_p5:.3f}",
             ha="right", va="bottom", fontsize=8, color="#D62728")

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#4A7EC4", edgecolor="black", label="Single-Modality Baselines"),
        Patch(facecolor="#C49A3A", edgecolor="black", label="MM-GCS Multi-Modal")
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=9,
              framealpha=0.95, edgecolor="black")

    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=300)
    print(f"[OK] fig__p5_comparison -> {save_path}")
    plt.close()

if __name__ == "__main__":
    save_path = os.path.join(out_dir, "fig__p5_comparison.png")
    draw_p5_comparison(save_path)
