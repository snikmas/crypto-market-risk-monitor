# Release notes

## Portfolio release

This release turns the original local ML experiment into an immediately
reviewable product demonstration.

### Product

- Opens directly from a fresh clone using bundled sample data and saved models
- Labels the 2024 data clearly as a historical demo snapshot
- Adds plain-language risk definitions and contextual explanations
- Adds a downloadable CSV snapshot
- Surfaces model metrics and limitations inside the dashboard
- Improves missing-artifact and empty-data states

### Engineering

- Adds testable dashboard metadata/export helpers
- Adds regression coverage for freshness labels, explanations, and exports
- Constrains dependency versions and repairs the invalid scikit-learn specifier
- Publishes architecture, data-card, and model-card documentation
- Adds GitHub Actions and Streamlit theme configuration

### Scope boundary

The project remains a portfolio-grade historical risk monitor. It does not add
trading execution, financial recommendations, or claims of real-time operation.
