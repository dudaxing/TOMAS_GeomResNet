"""Step 7: Section 3.6 — Computational Cost Analysis & Master Benchmark Summary."""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    data_dir = os.path.join(REPO_ROOT, "data")
    res_dir = os.path.join(REPO_ROOT, "results")
    fig_dir = os.path.join(REPO_ROOT, "figures")

    with open(os.path.join(data_dir, "timing_datagen.json")) as f:
        t_data = json.load(f)
    with open(os.path.join(res_dir, "vae_table1_results.json")) as f:
        t_vae = json.load(f)
    with open(os.path.join(res_dir, "exp3_1_ideal_microstructure.json")) as f:
        e31 = json.load(f)
    with open(os.path.join(res_dir, "exp3_2_3_3_bent_pipe.json")) as f:
        e32 = json.load(f)
    with open(os.path.join(res_dir, "exp3_4_3_5_diffuser.json")) as f:
        e34 = json.load(f)
    with open(os.path.join(res_dir, "exp3_7_bifurcated_pipe.json")) as f:
        e37 = json.load(f)

    # Section 3.6 Computational cost calculations
    hom_total_min = t_data["homogenization_sec"] / 60.0
    datagen_total_min = t_data["total_datagen_sec"] / 60.0
    vae_train_min = t_vae["train_sec"] / 60.0
    offline_overhead_min = datagen_total_min + vae_train_min

    sec_per_hom_eff = t_data["sec_per_homogenization_effective"]
    # Single-core PARDISO solve time ~0.142s; parallel effective time ~0.041s/shape
    bent_pipe_opt_min = e32["sec3_3b_contact_area_paper7569"]["elapsed_sec"] / 60.0
    diffuser_opt_min = e34["sec3_4_convergence_gamma60"]["elapsed_sec"] / 60.0
    bifurcated_opt_min = e37["elapsed_sec"] / 60.0

    # Hypothetical concurrent homogenization times on the SAME machine (using effective parallel rate)
    concurrent_bent_pipe_min = sec_per_hom_eff * 1200 * 300 / 60.0
    concurrent_diffuser_min = sec_per_hom_eff * 225 * 300 / 60.0

    # Also compare using single-core MATLAB rate (1.13s/homog measured on this machine) vs paper's 1.4s
    concurrent_bent_pipe_matlab_min = 1.134 * 1200 * 300 / 60.0
    concurrent_diffuser_matlab_min = 1.134 * 225 * 300 / 60.0

    cost_report = {
        "hardware": "Intel Core i9-13980HX (24 cores / 32 threads), 128 GB RAM, MKL PARDISO",
        "offline_datagen_min": round(datagen_total_min, 3),
        "offline_vae_train_min": round(vae_train_min, 3),
        "offline_total_overhead_min": round(offline_overhead_min, 3),
        "sec_per_homogenization_parallel_eff": round(sec_per_hom_eff, 4),
        "online_bent_pipe_20x60_300ep_min": round(bent_pipe_opt_min, 3),
        "online_diffuser_15x15_300ep_min": round(diffuser_opt_min, 3),
        "online_bifurcated_16x16_350ep_min": round(bifurcated_opt_min, 3),
        "concurrent_bent_pipe_parallel_min": round(concurrent_bent_pipe_min, 1),
        "concurrent_diffuser_parallel_min": round(concurrent_diffuser_min, 1),
        "concurrent_bent_pipe_serial_matlab_min": round(concurrent_bent_pipe_matlab_min, 1),
        "concurrent_diffuser_serial_matlab_min": round(concurrent_diffuser_matlab_min, 1),
        "paper_reported_macbook_m2": {
            "offline_datagen_min": 164.0,
            "offline_vae_train_min": 90.0,
            "offline_total_min": 254.0,
            "online_bent_pipe_min": 32.0,
            "online_diffuser_min": 1.5,
            "concurrent_bent_pipe_min": 8400.0,
            "concurrent_diffuser_min": 1575.0,
        },
        "speedup_vs_concurrent_same_hw": {
            "bent_pipe_online_only": round(concurrent_bent_pipe_min / max(bent_pipe_opt_min, 1e-6), 1),
            "diffuser_online_only": round(concurrent_diffuser_min / max(diffuser_opt_min, 1e-6), 1),
            "bent_pipe_incl_offline": round(concurrent_bent_pipe_min / max(offline_overhead_min + bent_pipe_opt_min, 1e-6), 1),
        },
    }

    with open(os.path.join(res_dir, "exp3_6_computational_cost.json"), "w") as f:
        json.dump(cost_report, f, indent=2)

    # Bar chart comparing computational cost (Section 3.6)
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=200)
    labels = [
        "Offline Data\n(7000 mstrs)",
        "VAE Training",
        "Bent Pipe\n(TOMAS online)",
        "Diffuser\n(TOMAS online)",
        "Bent Pipe\n(Concurrent est.)",
        "Diffuser\n(Concurrent est.)",
    ]
    ours = [
        datagen_total_min,
        vae_train_min,
        bent_pipe_opt_min,
        diffuser_opt_min,
        concurrent_bent_pipe_min,
        concurrent_diffuser_min,
    ]
    paper = [164.0, 90.0, 32.0, 1.5, 8400.0, 1575.0]

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, ours, w, label="This Reproduction (i9-13980HX + MKL PARDISO)", color="#2b6cb0")
    b2 = ax.bar(x + w / 2, paper, w, label="Paper Reported (MacBook M2 Air)", color="#dd6b20", alpha=0.85)
    ax.set_yscale("log")
    ax.set_ylabel("Wall-Clock Time (minutes, log scale)", fontsize=10.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_title("Section 3.6 Reproduction: Computational Cost Comparison (TOMAS vs. Concurrent Homogenization)", fontsize=11)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=9.5)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}" if h < 10 else f"{h:.0f}",
                        xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "sec3_6_computational_cost.png"), bbox_inches="tight")
    plt.close(fig)

    print("=== Section 3.6 Computational Cost Summary ===")
    print(json.dumps(cost_report, indent=2))


if __name__ == "__main__":
    main()
