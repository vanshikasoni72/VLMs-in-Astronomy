# Embedding-based anomaly score vs. real GZ2 volunteer labels

Sample size: 61578 galaxies.

Method: Local Outlier Factor (n_neighbors=20) on raw model embeddings.

Higher LOF score = more of an outlier in that model's embedding space.

Each row below is a Spearman correlation between a model's LOF score and one real GZ2 vote-fraction column, across the full sample (not filtered to that category) to avoid range-restriction bias.

| model | label | what it means | Spearman r | p-value |
|---|---|---|---|---|
| zoobot | Class6.1 | any odd feature | 0.216 | 0.0000 |
| zoobot | Class8.1 | Ring | -0.005 | 0.2169 |
| zoobot | Class8.2 | Lens_or_Arc | 0.089 | 0.0000 |
| zoobot | Class8.3 | Disturbed | 0.068 | 0.0000 |
| zoobot | Class8.4 | Irregular | 0.051 | 0.0000 |
| zoobot | Class8.5 | Other | 0.227 | 0.0000 |
| zoobot | Class8.6 | Merger | 0.205 | 0.0000 |
| zoobot | Class8.7 | Dust_Lane | 0.051 | 0.0000 |
| clip | Class6.1 | any odd feature | 0.242 | 0.0000 |
| clip | Class8.1 | Ring | -0.013 | 0.0012 |
| clip | Class8.2 | Lens_or_Arc | 0.046 | 0.0000 |
| clip | Class8.3 | Disturbed | 0.120 | 0.0000 |
| clip | Class8.4 | Irregular | 0.094 | 0.0000 |
| clip | Class8.5 | Other | 0.212 | 0.0000 |
| clip | Class8.6 | Merger | 0.166 | 0.0000 |
| clip | Class8.7 | Dust_Lane | 0.056 | 0.0000 |
| dinov2 | Class6.1 | any odd feature | 0.150 | 0.0000 |
| dinov2 | Class8.1 | Ring | -0.006 | 0.1663 |
| dinov2 | Class8.2 | Lens_or_Arc | 0.052 | 0.0000 |
| dinov2 | Class8.3 | Disturbed | 0.055 | 0.0000 |
| dinov2 | Class8.4 | Irregular | 0.030 | 0.0000 |
| dinov2 | Class8.5 | Other | 0.140 | 0.0000 |
| dinov2 | Class8.6 | Merger | 0.113 | 0.0000 |
| dinov2 | Class8.7 | Dust_Lane | 0.052 | 0.0000 |

**Note:** Lens_or_Arc (Class8.2) has only 34 galaxies above a 0.3 vote fraction in this sample — treat any correlation for that category as exploratory, not reliable.

## Interpretation

An earlier 2000-image sample suggested a simple story: Zoobot (astronomy-specific) beats CLIP and DINOv2 (general-purpose) across the board. At full scale (this run), that doesn't hold uniformly:

- **Zoobot leads** on Merger, Other, and Lens_or_Arc.
- **CLIP leads** on Disturbed and Irregular, and edges out Zoobot slightly on the pooled "any odd feature" measure (0.242 vs 0.216).
- **DINOv2 is consistently weakest**, but not dramatically so.
- **Ring and Dust_Lane are not well captured by any of the three models** — all three show near-zero correlation, suggesting these categories need a different signal (e.g. fine-grained structure or color) than any of these embeddings currently emphasize.

This directly answers RQ1 (does the specialist-vs-general gap depend on anomaly type?): yes, and the direction of the gap can reverse depending on category — domain-specific training doesn't uniformly help, it helps for some kinds of anomalies and not others. That's a more actionable finding than "specialist wins" since it points to which categories need further work (Ring, Dust_Lane) versus which are already reasonably well served by existing embeddings (Merger).
