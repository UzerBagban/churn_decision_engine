# Feature Catalog

| Feature Name | Window | Formula / Definition | Mutable for Counterfactuals |
| --- | --- | --- | --- |
| `recency_days` | Point-in-time | Days since last value-added product event (`<= anchor_date`) | Yes (`[0, 90]`) |
| `frequency_30d` | 30d | Distinct active session days in `(anchor - 30d, anchor]` | Yes (`[0, 30]`) |
| `monetary_arr_usd` | Point-in-time | Current contracted Annual Recurring Revenue (USD) | No (Immutable) |
| `seat_utilization_pct` | 30d | `active_seats_30d / seats_purchased` | Yes (`[0.05, 1.0]`) |
| `feature_velocity_7d_vs_30d` | 7d vs 30d | `(events_7d / 7.0) / max(events_30d / 30.0, 1e-6)` | Yes (`[0.1, 3.0]`) |
| `adoption_breadth_pct` | 30d | `distinct_core_features_used_30d / total_core_features` | Yes (`[0.0, 1.0]`) |
| `support_tickets_30d` | 30d | Support tickets opened in `(anchor - 30d, anchor]` | Yes (`[0, 50]`) |
| `avg_ticket_sla_hours` | 30d | Mean first-response/resolution hours on recent tickets | Yes (`[0.5, 72.0]`) |
| `onboarding_completion_pct` | Cumulative | Completed onboarding milestones / total milestones | Yes (`[0.0, 1.0]`) |
| `tenure_days` | Point-in-time | Days since `accounts.created_at` | No (Immutable) |
| `plan_tier` | Point-in-time | Contract tier (`starter`, `growth`, `enterprise`) | No (Immutable) |
| `industry` | Point-in-time | Firmographic vertical | No (Immutable) |
