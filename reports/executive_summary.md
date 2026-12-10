# Executive Summary
## Factory Reallocation & Shipping Optimization — Nassau Candy Distributor

### Purpose
Provide a data-driven prototype to examine historical shipping lead times, compare model approaches, group route performance and explore factory-assignment scenarios.

### Dataset snapshot
- 10,194 order-line records and 8,549 unique orders.
- Order dates: 2024-01-02 to 2025-12-31.
- Total sales: 141,783.63.
- Recorded gross profit: 93,442.80.

### Main finding
The supplied dates produce lead times of 904 to 1642 days (median 1274). The values form three narrow bands and all exceed 30 days. Dates were retained exactly as provided. These patterns require business validation before the lead-time metric can be interpreted as ordinary transit time.

### Model and decision support
Three regression models are compared using random and chronological validation. The model with the lowest selected validation MAE is Gradient Boosting, but the evaluation table and dashboard must be consulted before relying on it. The project does not claim validated future accuracy.

### Reallocation caution
Current factory assignments are inferred from the project brief. Each product is mapped to one factory, so the data cannot establish what would happen if a product were moved to another factory. Alternative-factory scores are exploratory scenario outputs only.

### Financial interpretation
Historical gross profit is available, but shipping cost, factory operating cost and capacity are not. Actual logistics savings or net profit impact cannot be calculated from this dataset.

### Recommended next steps for management
1. Validate the source date-generation and operational meaning of the ship dates.
2. Add actual factory ID and shipping-cost data to each shipment.
3. Record product-factory combinations across multiple factories before causal reassignment analysis.
4. Add factory capacity, inventory and customer-location data.
5. Pilot any future recommendation on a controlled subset and compare observed outcomes.

**Decision:** Use this dashboard for exploratory analysis and data-gap identification. Do not use its counterfactual factory scores as an instruction to reassign production or shipping.
