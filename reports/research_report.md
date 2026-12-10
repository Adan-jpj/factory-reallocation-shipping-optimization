# Research Report: Factory Reallocation & Shipping Optimization

## Abstract
This project analyzes 10,194 order-line records for Nassau Candy Distributor. It audits the supplied data, derives observed shipping lead time, evaluates three regression algorithms, clusters product-region routes, and builds an exploratory factory scenario simulator. The analysis preserves source dates and distinguishes observed performance from counterfactual assumptions.

## 1. Business problem
The project brief describes static factory assignments and seeks decision support for shipping lead time, factory reassignment, efficiency and profitability. The supplied data supports historical order/product/profit analysis and a lead-time target derived from the date fields. It does not contain direct factory origin, shipping expense, capacity, inventory or customer coordinates.

## 2. Data and preparation
- Records: 10,194
- Source columns: 18
- Date interpretation: DD-MM-YYYY, as confirmed for the supplied file.
- Order dates: 2024-01-02 to 2025-12-31.
- Ship dates: 2026-06-30 to 2030-06-28.
- Missing source cells: 0.
- Duplicate complete rows: 0.
- Unmapped products: 0.
- Lead-time range: 904–1642 days; mean 1320.84; median 1274.

### Critical date-pattern finding
All 10,194 records have lead times above 30 days. The observed lead times fall into narrow bands: {'904-915 days': 2051, '1269-1277 days': 4764, '1634-1642 days': 3379}. No correction was applied because the user confirmed the dates are exactly as supplied. The results should therefore be interpreted as modelling the provided records, not as verified normal delivery durations.

### Year-wise lead time
|   order_year |   count |    mean |   median |   min |   max |
|-------------:|--------:|--------:|---------:|------:|------:|
|         2024 |    4181 | 1094.02 |     1269 |   904 |  1277 |
|         2025 |    6013 | 1478.56 |     1637 |  1269 |  1642 |

## 3. Factory assignment
The source order table has no origin-factory column. Current factory was inferred from the product-to-factory mapping supplied in the project brief. Record counts by inferred factory:
| origin_factory    |   order_rows |
|:------------------|-------------:|
| Lot's O' Nuts     |         5692 |
| Wicked Choccy's   |         4152 |
| Secret Factory    |          217 |
| The Other Factory |          100 |
| Sugar Shack       |           33 |

Each product maps to one current factory in the supplied mapping. This creates product/factory confounding and prevents the historical dataset from identifying the causal effect of changing a product's factory.

## 4. Modelling methodology
Target: `lead_time_days = Ship Date - Order Date`.
Features: product name, inferred current factory, destination region and ship mode.
Models: Linear Regression, Random Forest Regressor and Gradient Boosting Regressor.
Evaluation: 80/20 random holdout and chronological holdout (train on earlier order years, test on the latest year). MAE, RMSE and R² are reported in `model_evaluation.csv`.

### Model results
| validation                  | model             |   MAE_days |   RMSE_days |     R2 |
|:----------------------------|:------------------|-----------:|------------:|-------:|
| random_holdout              | Linear Regression |    215.28  |     266.67  | -0.006 |
| random_holdout              | Random Forest     |    214.906 |     266.865 | -0.007 |
| random_holdout              | Gradient Boosting |    215.399 |     266.721 | -0.006 |
| train_before_2025_test_2025 | Linear Regression |    384.569 |     425.678 | -4.498 |
| train_before_2025_test_2025 | Random Forest     |    384.886 |     426.676 | -4.524 |
| train_before_2025_test_2025 | Gradient Boosting |    336.883 |     383.125 | -3.454 |

Selected candidate by validation MAE: **Gradient Boosting** (train_before_2025_test_2025). This is a candidate for demonstration, not a claim that the model is operationally reliable. Negative R² or a large temporal error indicates that the model does not generalize well.

## 5. Route clustering
Routes are grouped by product, region, ship mode and inferred current factory. K-means clustering uses average lead time, lead-time standard deviation and record count. Results are saved to `data/processed/route_clusters.csv`. Clusters are descriptive groupings, not proof of congestion causes.

## 6. Scenario simulation and recommendation logic
The simulator generates candidate predictions for each product/factory/region/ship-mode combination. Alternative factory assignments are unobserved counterfactuals because the historical mapping assigns each product to only one factory. These outputs are labelled exploratory and must not be treated as causal predictions or implementation-ready recommendations.

## 7. Profit and KPI interpretation
Total sales: 141,783.63. Total recorded gross profit: 93,442.80. Overall gross-profit-to-sales ratio: 65.91%.
The dataset has no shipping expense or cost-to-serve field; therefore actual shipping savings, net profit impact, and profit change after reassignment are not estimable. Historical gross profit and margin are shown as context only.

KPI definitions used:
- Lead-time reduction: may be computed only as a difference between model scenario estimates; exploratory, not validated.
- Profit impact stability: not estimable as a reassignment effect; historical gross-profit variation can be displayed separately.
- Scenario confidence: qualitative/heuristic warning based on data support and validation; not a calibrated probability.
- Recommendation coverage: share of products for which a scenario row can be generated; this does not mean recommendations are validated.

## 8. Limitations and next data needed
To validate factory reallocation, collect: actual factory ID per shipment; repeated product-factory assignments across factories; customer coordinates or verified destination geocodes; actual carrier/service and transit timestamps; shipping cost; factory capacity, production time, inventory, labor and service constraints; and a reliable measure of on-time delivery.

## 9. Conclusion
The project provides a reproducible analytics workflow and an interactive decision-support prototype. The current data supports descriptive analysis and an initial lead-time modelling exercise, but it is insufficient to make causal factory-reallocation claims or calculate real logistics savings. The dashboard deliberately exposes these limitations to prevent misleading operational decisions.
