# ============================================================
# TASK 15 - K-MEANS CLUSTERING
# Reproducible Customer Segmentation Pipeline
# ============================================================

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score
from ydata_profiling import ProfileReport

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

DATA_PATH = os.path.join("data", "Mall_Customers.csv")
OUTPUT_DIR = "outputs"
MODEL_DIR = "models"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# K values to evaluate
K_RANGE = range(2, 11)

# Seeds for stability testing
STABILITY_SEEDS = [42, 100, 200, 300, 500]

# Features used for clustering
FEATURES = [
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)"
]


# ============================================================
# HELPER FUNCTION - BUSINESS SEGMENT NAMING
# ============================================================

def assign_segment_names(profile):
    """
    Assign business-oriented names to clusters based on
    their relative income and spending characteristics.
    """

    profile = profile.copy()

    income_col = "Annual Income (k$)"
    spending_col = "Spending Score (1-100)"

    income_mean = profile[income_col].mean()
    spending_mean = profile[spending_col].mean()

    income_std = profile[income_col].std()
    spending_std = profile[spending_col].std()

    # Avoid division by zero
    if income_std == 0:
        income_std = 1

    if spending_std == 0:
        spending_std = 1

    profile["income_z"] = (
        profile[income_col] - income_mean
    ) / income_std

    profile["spending_z"] = (
        profile[spending_col] - spending_mean
    ) / spending_std

    names = {}

    for cluster_id, row in profile.iterrows():

        income_score = row["income_z"]
        spending_score = row["spending_z"]

        # High income + high spending
        if income_score >= 0.5 and spending_score >= 0.5:
            name = "Premium High-Value Customers"

        # High income + low spending
        elif income_score >= 0.5 and spending_score <= -0.5:
            name = "High-Income Low-Spending Customers"

        # Low income + high spending
        elif income_score <= -0.5 and spending_score >= 0.5:
            name = "Budget High-Spending Customers"

        # Low income + low spending
        elif income_score <= -0.5 and spending_score <= -0.5:
            name = "Low-Value Low-Spending Customers"

        # Moderate income + moderate spending
        else:
            name = "Balanced Mainstream Customers"

        names[cluster_id] = name

    # If duplicate names occur, make them unique
    used_names = {}
    final_names = {}

    for cluster_id, name in names.items():

        if name not in used_names:
            used_names[name] = 1
            final_names[cluster_id] = name

        else:
            used_names[name] += 1
            final_names[cluster_id] = (
                f"{name} - Group {used_names[name]}"
            )

    return final_names


# ============================================================
# HELPER FUNCTION - BUSINESS RECOMMENDATIONS
# ============================================================

def assign_recommendation(segment_name):

    recommendations = {

        "Premium High-Value Customers":
            "Focus on loyalty programs, premium products, personalized offers, and exclusive rewards.",

        "High-Income Low-Spending Customers":
            "Use personalized recommendations, premium product education, and targeted incentives to increase spending.",

        "Budget High-Spending Customers":
            "Promote affordable bundles, relevant offers, and loyalty incentives while protecting their strong engagement.",

        "Low-Value Low-Spending Customers":
            "Use low-cost engagement campaigns, entry-level offers, and targeted discounts to improve activity.",

        "Balanced Mainstream Customers":
            "Maintain engagement through personalized promotions, cross-selling, and regular loyalty campaigns."
    }

    return recommendations.get(
        segment_name,
        "Use targeted marketing based on the cluster's defining characteristics."
    )


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)
    print("TASK 15 - K-MEANS CLUSTERING")
    print("Reproducible Customer Segmentation Pipeline")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. LOAD DATA
    # --------------------------------------------------------

    print("\n[1/10] Loading dataset...")

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found at: {DATA_PATH}\n"
            "Please place Mall_Customers.csv inside the data folder."
        )

    df = pd.read_csv(DATA_PATH)

    print(f"Dataset loaded successfully.")
    print(f"Rows    : {df.shape[0]}")
    print(f"Columns : {df.shape[1]}")

    # --------------------------------------------------------
    # 2. DATA VALIDATION
    # --------------------------------------------------------

    print("\n[2/10] Validating dataset...")

    required_columns = [
        "CustomerID",
        "Gender",
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    print("\nMissing values:")
    print(df[required_columns].isnull().sum())

    duplicate_count = df.duplicated().sum()

    print(f"\nDuplicate rows: {duplicate_count}")

    if duplicate_count > 0:
        print("Removing duplicate rows...")
        df = df.drop_duplicates().reset_index(drop=True)

    # Convert clustering features to numeric
    for column in FEATURES:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    if df[FEATURES].isnull().any().any():

        print("\nMissing numeric values detected.")

        df = df.dropna(
            subset=FEATURES
        ).reset_index(drop=True)

        print(
            f"Rows after removing missing values: {len(df)}"
        )

    print("\nData validation completed successfully.")

    # --------------------------------------------------------
    # 3. SELECT FEATURES
    # --------------------------------------------------------

    print("\n[3/10] Selecting clustering features...")

    X = df[FEATURES].copy()

    print("\nFeatures used for K-Means:")

    for feature in FEATURES:
        print(f"  - {feature}")

    print(
        "\nCustomerID and Gender are NOT used as clustering "
        "features because the selected K-Means distance space "
        "uses the numerical behavioral/demographic variables."
    )

    # --------------------------------------------------------
    # 4. SCALE FEATURES
    # --------------------------------------------------------

    print("\n[4/10] Scaling features using StandardScaler...")

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    X_scaled_df = pd.DataFrame(
        X_scaled,
        columns=FEATURES
    )

    print("Feature scaling completed.")

    # --------------------------------------------------------
    # 5. EVALUATE DIFFERENT K VALUES
    # --------------------------------------------------------

    print("\n[5/10] Evaluating different cluster counts...")

    metrics = []

    for k in K_RANGE:

        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=10
        )

        labels = model.fit_predict(X_scaled)

        inertia = model.inertia_

        silhouette = silhouette_score(
            X_scaled,
            labels
        )

        metrics.append({
            "k": k,
            "inertia": inertia,
            "silhouette_score": silhouette
        })

        print(
            f"K={k:2d} | "
            f"Inertia={inertia:10.2f} | "
            f"Silhouette={silhouette:.4f}"
        )

    metrics_df = pd.DataFrame(metrics)

    metrics_path = os.path.join(
        OUTPUT_DIR,
        "cluster_metrics.csv"
    )

    metrics_df.to_csv(
        metrics_path,
        index=False
    )

    # --------------------------------------------------------
    # 6. SELECT BEST K
    # --------------------------------------------------------

    print("\n[6/10] Selecting optimal K...")

    # Primary selection based on highest silhouette score.
    best_row = metrics_df.loc[
        metrics_df["silhouette_score"].idxmax()
    ]

    best_k = int(best_row["k"])

    best_silhouette = float(
        best_row["silhouette_score"]
    )

    print(
        f"\nSelected K = {best_k}"
    )

    print(
        f"Best Silhouette Score = "
        f"{best_silhouette:.4f}"
    )

    print(
        "\nK selection is based primarily on the highest "
        "silhouette score while inertia is reviewed for "
        "the overall elbow/trend."
    )

    # --------------------------------------------------------
    # VISUALIZATION - INERTIA AND SILHOUETTE
    # --------------------------------------------------------

    fig, ax1 = plt.subplots(
        figsize=(10, 6)
    )

    sns.lineplot(
        data=metrics_df,
        x="k",
        y="inertia",
        marker="o",
        ax=ax1,
        label="Inertia"
    )

    ax1.set_xlabel("Number of Clusters (K)")
    ax1.set_ylabel("Inertia")
    ax1.set_title(
        "K-Means Evaluation: Inertia and Silhouette Score"
    )

    ax2 = ax1.twinx()

    sns.lineplot(
        data=metrics_df,
        x="k",
        y="silhouette_score",
        marker="o",
        ax=ax2,
        label="Silhouette Score"
    )

    ax2.set_ylabel("Silhouette Score")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "inertia_silhouette.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # 7. TRAIN FINAL K-MEANS
    # --------------------------------------------------------

    print("\n[7/10] Training final K-Means model...")

    final_model = KMeans(
        n_clusters=best_k,
        random_state=RANDOM_STATE,
        n_init=10
    )

    cluster_labels = final_model.fit_predict(
        X_scaled
    )

    df["cluster"] = cluster_labels

    final_silhouette = silhouette_score(
        X_scaled,
        cluster_labels
    )

    print(
        f"Final model trained successfully."
    )

    print(
        f"Final Silhouette Score: "
        f"{final_silhouette:.4f}"
    )

    # Save model + scaler + feature list
    model_path = os.path.join(
        MODEL_DIR,
        "kmeans_model.pkl"
    )

    model_package = {
        "model": final_model,
        "scaler": scaler,
        "features": FEATURES,
        "best_k": best_k,
        "random_state": RANDOM_STATE
    }

    joblib.dump(
        model_package,
        model_path
    )

    print(
        f"Model saved to: {model_path}"
    )

    # --------------------------------------------------------
    # 8. CLUSTER PROFILING
    # --------------------------------------------------------

    print("\n[8/10] Profiling clusters...")

    cluster_profile = (
        df.groupby("cluster")[FEATURES]
        .mean()
        .round(2)
    )

    cluster_sizes = (
        df["cluster"]
        .value_counts()
        .sort_index()
    )

    cluster_profile["Customer_Count"] = (
        cluster_sizes
    )

    cluster_profile["Percentage"] = (
        cluster_profile["Customer_Count"]
        / len(df)
        * 100
    ).round(2)

    # Assign business names
    segment_names = assign_segment_names(
        cluster_profile
    )

    cluster_profile["Segment_Name"] = (
        cluster_profile.index.map(
            segment_names
        )
    )

    # Assign recommendations
    cluster_profile["Recommended_Action"] = (
        cluster_profile["Segment_Name"]
        .map(assign_recommendation)
    )

    # Reorder columns
    cluster_profile = cluster_profile[
        [
            "Segment_Name",
            "Customer_Count",
            "Percentage",
            "Age",
            "Annual Income (k$)",
            "Spending Score (1-100)",
            "Recommended_Action"
        ]
    ]

    profile_path = os.path.join(
        OUTPUT_DIR,
        "cluster_profile.csv"
    )

    cluster_profile.to_csv(
        profile_path
    )

    print("\nCluster Profile:")
    print(
        cluster_profile.to_string()
    )

    # Add segment names to original data
    df["segment_name"] = (
        df["cluster"].map(segment_names)
    )

    # --------------------------------------------------------
    # 9. SAVE CLUSTERING RESULTS
    # --------------------------------------------------------

    print("\n[9/10] Saving clustering results...")

    results_columns = [
        "CustomerID",
        "Gender",
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)",
        "cluster",
        "segment_name"
    ]

    results_df = df[results_columns].copy()

    results_path = os.path.join(
        OUTPUT_DIR,
        "clustering_results.csv"
    )

    results_df.to_csv(
        results_path,
        index=False
    )

    # --------------------------------------------------------
    # CLUSTER DISTRIBUTION VISUALIZATION
    # --------------------------------------------------------

    plt.figure(
        figsize=(10, 6)
    )

    sns.countplot(
        data=df,
        x="segment_name",
        order=(
            df["segment_name"]
            .value_counts()
            .index
        )
    )

    plt.title(
        "Customer Distribution by Business Segment"
    )

    plt.xlabel("Business Segment")
    plt.ylabel("Number of Customers")

    plt.xticks(
        rotation=25,
        ha="right"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "cluster_distribution.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # SEABORN FEATURE DISTRIBUTIONS
    # --------------------------------------------------------

    plot_df = df.copy()

    melted_df = plot_df.melt(
        id_vars=[
            "cluster",
            "segment_name"
        ],
        value_vars=FEATURES,
        var_name="Feature",
        value_name="Value"
    )

    plt.figure(
        figsize=(12, 7)
    )

    sns.boxplot(
        data=melted_df,
        x="Feature",
        y="Value",
        hue="segment_name"
    )

    plt.title(
        "Feature Distributions Across Customer Segments"
    )

    plt.xlabel("Feature")
    plt.ylabel("Value")

    plt.xticks(
        rotation=20
    )

    plt.legend(
        bbox_to_anchor=(1.05, 1),
        loc="upper left"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "cluster_distributions.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # 2D CLUSTER VISUALIZATION
    # --------------------------------------------------------

    plt.figure(
        figsize=(10, 7)
    )

    sns.scatterplot(
        data=df,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        hue="segment_name",
        style="segment_name",
        s=100
    )

    # Convert K-Means centers back to original scale
    centers_original = scaler.inverse_transform(
        final_model.cluster_centers_
    )

    centers_df = pd.DataFrame(
        centers_original,
        columns=FEATURES
    )

    sns.scatterplot(
        data=centers_df,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        marker="X",
        s=250,
        color="black",
        label="Cluster Centers"
    )

    plt.title(
        "Customer Segments: Annual Income vs Spending Score"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "cluster_scatter.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # 10. STABILITY ACROSS SEEDS
    # --------------------------------------------------------

    print("\n[10/10] Checking cluster stability across seeds...")

    stability_results = []

    reference_model = KMeans(
        n_clusters=best_k,
        random_state=RANDOM_STATE,
        n_init=10
    )

    reference_labels = reference_model.fit_predict(
        X_scaled
    )

    reference_silhouette = silhouette_score(
        X_scaled,
        reference_labels
    )

    for seed in STABILITY_SEEDS:

        model = KMeans(
            n_clusters=best_k,
            random_state=seed,
            n_init=10
        )

        labels = model.fit_predict(
            X_scaled
        )

        silhouette = silhouette_score(
            X_scaled,
            labels
        )

        ari = adjusted_rand_score(
            reference_labels,
            labels
        )

        stability_results.append({
            "seed": seed,
            "k": best_k,
            "silhouette_score": round(
                silhouette,
                4
            ),
            "adjusted_rand_index": round(
                ari,
                4
            )
        })

    stability_df = pd.DataFrame(
        stability_results
    )

    stability_path = os.path.join(
        OUTPUT_DIR,
        "cluster_stability.csv"
    )

    stability_df.to_csv(
        stability_path,
        index=False
    )

    print("\nStability Results:")
    print(
        stability_df.to_string(
            index=False
        )
    )

    mean_silhouette = (
        stability_df["silhouette_score"]
        .mean()
    )

    mean_ari = (
        stability_df["adjusted_rand_index"]
        .mean()
    )

    min_ari = (
        stability_df["adjusted_rand_index"]
        .min()
    )

    print(
        f"\nMean Silhouette Score Across Seeds: "
        f"{mean_silhouette:.4f}"
    )

    print(
        f"Mean Adjusted Rand Index: "
        f"{mean_ari:.4f}"
    )

    print(
        f"Minimum Adjusted Rand Index: "
        f"{min_ari:.4f}"
    )

    # --------------------------------------------------------
    # YDATA PROFILING REPORT
    # --------------------------------------------------------

    print("\nGenerating cluster profiling report...")

    profiling_columns = [
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)",
        "cluster",
        "segment_name"
    ]

    profiling_df = df[
        profiling_columns
    ].copy()

    try:

        profile_report = ProfileReport(
            profiling_df,
            title="Task 15 - K-Means Cluster Profiling",
            explorative=True,
            minimal=True
        )

        profile_path = os.path.join(
            OUTPUT_DIR,
            "cluster_profile_report.html"
        )

        profile_report.to_file(
            profile_path
        )

        print(
            f"Profiling report saved to: "
            f"{profile_path}"
        )

    except Exception as e:

        print(
            "\nWarning: ydata-profiling report could not "
            f"be generated: {e}"
        )

    # --------------------------------------------------------
    # SAVE SUMMARY
    # --------------------------------------------------------

    summary_path = os.path.join(
        OUTPUT_DIR,
        "metrics.txt"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "TASK 15 - K-MEANS CLUSTERING RESULTS\n"
        )

        file.write(
            "=" * 60 + "\n\n"
        )

        file.write(
            f"Dataset Rows: {len(df)}\n"
        )

        file.write(
            f"Features Used: {', '.join(FEATURES)}\n"
        )

        file.write(
            f"Selected K: {best_k}\n"
        )

        file.write(
            f"Final Silhouette Score: "
            f"{final_silhouette:.4f}\n"
        )

        file.write(
            f"Mean Stability Silhouette: "
            f"{mean_silhouette:.4f}\n"
        )

        file.write(
            f"Mean Adjusted Rand Index: "
            f"{mean_ari:.4f}\n"
        )

        file.write(
            f"Minimum Adjusted Rand Index: "
            f"{min_ari:.4f}\n\n"
        )

        file.write(
            "CLUSTER PROFILES\n"
        )

        file.write(
            "-" * 60 + "\n"
        )

        file.write(
            cluster_profile.to_string()
        )

        file.write(
            "\n\nRECOMMENDATIONS\n"
        )

        for cluster_id, row in cluster_profile.iterrows():

            file.write(
                f"\nCluster {cluster_id}: "
                f"{row['Segment_Name']}\n"
            )

            file.write(
                f"Action: "
                f"{row['Recommended_Action']}\n"
            )

    # --------------------------------------------------------
    # FINAL OUTPUT SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("TASK 15 EXECUTION COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print("\nSelected K:")
    print(best_k)

    print("\nFinal Silhouette Score:")
    print(f"{final_silhouette:.4f}")

    print("\nGenerated Files:")

    generated_files = [
        metrics_path,
        profile_path,
        results_path,
        stability_path,
        model_path,
        summary_path,
        os.path.join(
            OUTPUT_DIR,
            "inertia_silhouette.png"
        ),
        os.path.join(
            OUTPUT_DIR,
            "cluster_distribution.png"
        ),
        os.path.join(
            OUTPUT_DIR,
            "cluster_distributions.png"
        ),
        os.path.join(
            OUTPUT_DIR,
            "cluster_scatter.png"
        )
    ]

    for file_path in generated_files:

        if os.path.exists(file_path):
            print(f"  ✓ {file_path}")

    print(
        "\nThe K-Means clustering pipeline completed "
        "with reproducible results."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()