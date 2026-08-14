Reproducible Unsupervised Customer Segmentation Pipeline

This project implements a reproducible K-Means clustering pipeline to
discover natural customer segments from demographic and behavioral data.
The pipeline evaluates cluster quality, profiles clusters, checks
stability across random seeds, and translates mathematical clusters into
actionable business segments.

1. Objective

Apply K-Means clustering to customer data.

Scale numerical features before clustering.

Evaluate K values using inertia and silhouette score.

Select the best cluster count.

Profile cluster characteristics.

Assign business-oriented segment names.

Recommend an action for every segment.

Verify stability across multiple random seeds.

Generate visualizations and a profiling report.

Save the trained model and results.

2. Dataset

The project uses the Mall Customers dataset containing 200 customers and
5 columns.

Column                   Description

CustomerID               Unique customer identifier
Gender                   Customer gender
Age                      Customer age
Annual Income (k$)      Annual income in thousands of dollars
Spending Score (1-100)   Customer spending score

Dataset checks: - Rows: 200 - Columns: 5 - Missing values: 0 - Duplicate
rows: 0

3. Features Used for Clustering

The following numerical features are used:

Age

Annual Income (k$)

Spending Score (1-100)

CustomerID is an identifier and is not used for clustering. Gender is
categorical and is not used in the selected numerical K-Means feature
space.

4. Methodology

The pipeline performs:

Load the dataset.

Validate required columns.

Check missing values and duplicates.

Select numerical clustering features.

Standardize features using StandardScaler.

Evaluate K from 2 to 10.

Calculate inertia and silhouette scores.

Select the best K.

Train the final K-Means model.

Profile clusters.

Assign business segment names.

Generate business recommendations.

Test stability across multiple seeds.

Generate Seaborn visualizations.

Generate a YData profiling report.

Save model and results.

5. Feature Scaling

K-Means is distance-based. StandardScaler is used so that features with
different numerical ranges do not disproportionately influence the
clustering.

Raw Features
    |
    v
StandardScaler
    |
    v
Scaled Features
    |
    v
K-Means

6. K Selection

K values from 2 through 10 were evaluated.

 K   Inertia   Silhouette Score

 2    389.39             0.3355
 3    295.21             0.3578
 4    205.23             0.4040
 5    168.25             0.4166
 6    133.87             0.4284
 7    117.01             0.4172
 8    103.87             0.4082
 9     93.09             0.4177
10     82.39             0.4066

The selected value is K = 6, because it achieved the highest
silhouette score of 0.4284, while the inertia trend was also
reviewed.

7. Final Model

KMeans(
    n_clusters=6,
    random_state=42,
    n_init=10
)

Final silhouette score: 0.4284

8. Cluster Profiles

 Cluster Segment           Customers         \%        Age     Income   Spending
                                                                (k\$) 

       0 Mature                   45      22.5%      56.33      54.27      49.07
         Mainstream                                                   
         Customers                                                    

       1 Young                    39      19.5%      26.79      57.10      48.13
         Mainstream                                                   
         Customers                                                    

       2 High-Income              33      16.5%      41.94      88.94      16.97
         Low-Spending                                                 
         Customers                                                    

       3 Premium                  39      19.5%      32.69      86.54      82.13
         High-Value                                                   
         Customers                                                    

       4 Budget                   23      11.5%      25.00      25.26      77.61
         High-Spending                                                
         Customers                                                    

       5 Low-Value                21      10.5%      45.52      26.29      19.38
         Low-Spending                                                 
         Customers                                                    

9. Business Segments and Actions

Cluster 0 - Mature Mainstream Customers

Average age is 56.33, with moderate income and spending. Recommended
action: focus on retention, loyalty benefits, personalized
recommendations, and products relevant to mature customers.

Cluster 1 - Young Mainstream Customers

Average age is 26.79, with moderate income and spending. Recommended
action: focus on digital engagement, personalized promotions,
cross-selling, and products relevant to younger customers.

Cluster 2 - High-Income Low-Spending Customers

Average income is 88.94k but spending score is only 16.97. Recommended
action: use personalized recommendations, premium product education, and
targeted incentives to increase spending.

Cluster 3 - Premium High-Value Customers

Average income is 86.54k and spending score is 82.13. Recommended
action: focus on loyalty programs, premium products, personalized
offers, exclusive rewards, and retention.

Cluster 4 - Budget High-Spending Customers

Average income is 25.26k but spending score is 77.61. Recommended
action: promote affordable bundles, relevant offers, and loyalty
incentives while maintaining engagement.

Cluster 5 - Low-Value Low-Spending Customers

Average income is 26.29k and spending score is 19.38. Recommended
action: use low-cost engagement campaigns, entry-level offers, targeted
discounts, and reactivation strategies.

10. Stability Across Seeds

Seeds tested: 42, 100, 200, 300, 500.

Seed   K   Silhouette   Adjusted Rand Index

  42   6       0.4284                1.0000
 100   6       0.4274                0.9893
 200   6       0.4269                0.9876
 300   6       0.4274                0.9893
 500   6       0.4274                0.9893

Mean Silhouette Score: 0.4275

Mean Adjusted Rand Index: 0.9911

Minimum Adjusted Rand Index: 0.9876

The high ARI values indicate that the clustering solution is highly
stable across different random initializations.

11. Visualizations and Profiling

Generated visualizations:

outputs/inertia_silhouette.png

outputs/cluster_distribution.png

outputs/cluster_distributions.png

outputs/cluster_scatter.png

Profiling report:

outputs/cluster_profile_report.html

12. Generated Outputs

outputs/
├── cluster_metrics.csv
├── cluster_profile.csv
├── cluster_profile_report.html
├── clustering_results.csv
├── cluster_stability.csv
├── cluster_distribution.png
├── cluster_distributions.png
├── cluster_scatter.png
├── inertia_silhouette.png
└── metrics.txt

models/
└── kmeans_model.pkl

13. Project Structure

Task15_KMeans_Clustering/
├── data/
│   └── Mall_Customers.csv
├── models/
│   └── kmeans_model.pkl
├── outputs/
│   ├── cluster_metrics.csv
│   ├── cluster_profile.csv
│   ├── cluster_profile_report.html
│   ├── clustering_results.csv
│   ├── cluster_stability.csv
│   ├── cluster_distribution.png
│   ├── cluster_distributions.png
│   ├── cluster_scatter.png
│   ├── inertia_silhouette.png
│   └── metrics.txt
├── main.py
├── requirements.txt
├── README.md
└── .gitignore

14. Technologies Used

Python

Pandas

NumPy

Scikit-learn

Seaborn

Matplotlib

Joblib

YData Profiling

15. Installation

Create and activate a virtual environment:

python -m venv venv

Windows PowerShell:

.\venv\Scripts\activate

Install dependencies:

pip install pandas numpy scikit-learn seaborn matplotlib joblib ydata-profiling

16. Run the Project

Place the dataset at:

data/Mall_Customers.csv

Run:

python main.py

The pipeline automatically performs data validation, scaling, K
evaluation, final clustering, profiling, stability testing,
visualization generation, model saving, and output generation.

17. Reproducibility

Primary random state: 42

Stability seeds:

42, 100, 200, 300, 500

Final K-Means uses random_state=42 and n_init=10.

18. Key Findings

The analysis identified six distinct customer segments.

Best K: 6

Final Silhouette Score: 0.4284

Mean Stability Silhouette: 0.4275

Mean Adjusted Rand Index: 0.9911

Minimum Adjusted Rand Index: 0.9876

The segments reveal meaningful differences in age, annual income, and
spending behavior. These differences can support targeted marketing,
personalization, loyalty programs, customer retention, and promotional
strategies.

19. Business Impact

The segmentation can support:

Personalized marketing

Targeted promotions

Customer retention

Premium loyalty programs

Low-spending customer reactivation

Cross-selling

Product recommendations

Customer engagement

Segment-specific campaigns

20. Limitations

K-Means works best when clusters are reasonably compact and separable.
It can be sensitive to outliers and the selected features.

This project uses only:

Age

Annual Income (k$)

Spending Score (1-100)

Additional transaction history, purchase frequency, recency, and
product-category features could provide richer production-level
segmentation.

21. Definition of Done

K-Means clustering implemented

Fixed random seed used

Data scaled before clustering

Multiple K values evaluated

Inertia calculated

Silhouette score calculated

Optimal K selected

Final clustering model trained

Cluster characteristics profiled

Business-oriented segment names created

Recommended action provided for each segment

Cluster stability checked across seeds

Seaborn visualizations generated

YData profiling report generated

Model saved with Joblib

Clustering results saved

Metrics saved

Reproducible execution demonstrated

22. Conclusion

This project successfully implements a reproducible K-Means clustering
pipeline for customer segmentation.

The analysis selected six clusters based primarily on the highest
silhouette score while also reviewing the inertia trend. The final model
achieved a silhouette score of 0.4284.

Stability testing across five random seed initializations produced a
mean Adjusted Rand Index of 0.9911, indicating highly consistent cluster
assignments.

The mathematical clusters were translated into business-oriented
customer segments with specific recommendations, making the results
useful for targeted marketing, retention, personalization, and
promotional strategies.

Author

Jiya Singh

Task 15 - Phase 1 Industry Immersion
Altrodav Technologies Pvt. Ltd.