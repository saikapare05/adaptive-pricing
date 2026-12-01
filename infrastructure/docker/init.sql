-- ══════════════════════════════════════════════════════════════════════════════
-- PostgreSQL Initialization Script
-- Adaptive Pricing System
-- ══════════════════════════════════════════════════════════════════════════════

-- Extensions
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "pg_stat_statements";

-- Grant schema privileges
GRANT ALL PRIVILEGES ON DATABASE adaptive_pricing TO pricing_user;
GRANT ALL ON SCHEMA public TO pricing_user;

-- Performance settings (applied at session level for init)
ALTER DATABASE adaptive_pricing SET timezone TO 'Asia/Kolkata';

-- Note: Tables are created by SQLAlchemy ORM on first startup
-- This script sets up the DB-level configuration only
