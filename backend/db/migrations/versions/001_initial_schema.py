"""initial schema - Revision ID: 001_initial"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "001_initial"
down_revision = None
branch_labels = None
depends_on = None

def upgrade():
    op.create_table("pricing_records",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("date", sa.DateTime(), nullable=False),
        sa.Column("model_name", sa.String(100)),
        sa.Column("variant", sa.String(50)),
        sa.Column("price", sa.Float(), nullable=False),
        sa.Column("discount_pct", sa.Float(), default=0.0),
        sa.Column("availability", sa.String(50)),
        sa.Column("rating", sa.Float()),
        sa.Column("seller", sa.String(100)),
        sa.Column("customer_reviews", sa.Integer()),
        sa.Column("warranty_period", sa.String(100)),
        sa.Column("price_type", sa.String(50)),
        sa.Column("units_sold", sa.Float()),
        sa.Column("competitor_price", sa.Float()),
        sa.Column("created_at", sa.DateTime(), server_default=sa.func.now()),
    )
    op.create_index("idx_pricing_date_seller", "pricing_records", ["date", "seller"])

    op.create_table("model_versions",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("version", sa.String(50), unique=True, nullable=False),
        sa.Column("model_type", sa.String(50)),
        sa.Column("mae", sa.Float()),
        sa.Column("rmse", sa.Float()),
        sa.Column("r2_score", sa.Float()),
        sa.Column("mape", sa.Float()),
        sa.Column("training_rows", sa.Integer()),
        sa.Column("hyperparams", JSONB()),
        sa.Column("is_active", sa.Boolean(), default=False),
        sa.Column("created_at", sa.DateTime(), server_default=sa.func.now()),
        sa.Column("trained_at", sa.DateTime()),
    )

    op.create_table("price_predictions",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("prediction_date", sa.DateTime(), server_default=sa.func.now()),
        sa.Column("input_price", sa.Float(), nullable=False),
        sa.Column("competitor_price", sa.Float()),
        sa.Column("strategy", sa.String(50)),
        sa.Column("predicted_demand", sa.Float()),
        sa.Column("suggested_price", sa.Float(), nullable=False),
        sa.Column("price_floor", sa.Float()),
        sa.Column("price_ceiling", sa.Float()),
        sa.Column("expected_revenue", sa.Float()),
        sa.Column("fairness_score", sa.Float()),
        sa.Column("volatility_score", sa.Float()),
        sa.Column("shap_values", JSONB()),
        sa.Column("model_version", sa.String(50)),
        sa.Column("session_id", sa.String(100)),
        sa.Column("created_at", sa.DateTime(), server_default=sa.func.now()),
    )
    op.create_index("idx_predictions_date", "price_predictions", ["prediction_date"])

    op.create_table("feedback_loop",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("prediction_id", sa.Integer()),
        sa.Column("actual_units_sold", sa.Float()),
        sa.Column("actual_revenue", sa.Float()),
        sa.Column("price_applied", sa.Float()),
        sa.Column("customer_satisfaction", sa.Float()),
        sa.Column("feedback_date", sa.DateTime(), server_default=sa.func.now()),
        sa.Column("notes", sa.Text()),
    )

    op.create_table("demand_forecasts",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("forecast_date", sa.DateTime(), server_default=sa.func.now()),
        sa.Column("horizon_days", sa.Integer()),
        sa.Column("forecasted_demand_q10", sa.Float()),
        sa.Column("forecasted_demand_q50", sa.Float()),
        sa.Column("forecasted_demand_q90", sa.Float()),
        sa.Column("input_features", JSONB()),
        sa.Column("model_version", sa.String(50)),
        sa.Column("created_at", sa.DateTime(), server_default=sa.func.now()),
    )

def downgrade():
    op.drop_table("demand_forecasts")
    op.drop_table("feedback_loop")
    op.drop_table("price_predictions")
    op.drop_table("model_versions")
    op.drop_table("pricing_records")
