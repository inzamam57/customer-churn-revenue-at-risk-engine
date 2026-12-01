-- ============================================================================
-- Customer Churn & Revenue-at-Risk Prediction System
-- DDL & Schema Definitions (ANSI SQL & PostgreSQL Compatible)
-- ============================================================================

-- 1. Customers Core Dimension Table
CREATE TABLE IF NOT EXISTS customers (
    customer_id VARCHAR(36) PRIMARY KEY,
    signup_date DATE NOT NULL,
    contract_type VARCHAR(20) NOT NULL CHECK (contract_type IN ('Month-to-month', 'One year', 'Two year')),
    payment_method VARCHAR(30) NOT NULL CHECK (payment_method IN ('Electronic check', 'Mailed check', 'Bank transfer', 'Credit card')),
    paperless_billing VARCHAR(3) NOT NULL CHECK (paperless_billing IN ('Yes', 'No')),
    partner VARCHAR(3) NOT NULL CHECK (partner IN ('Yes', 'No')),
    dependents VARCHAR(3) NOT NULL CHECK (dependents IN ('Yes', 'No')),
    internet_service VARCHAR(20) NOT NULL CHECK (internet_service IN ('DSL', 'Fiber optic', 'No')),
    tech_support VARCHAR(25) NOT NULL CHECK (tech_support IN ('Yes', 'No', 'No internet service')),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_customers_signup ON customers(signup_date);
CREATE INDEX IF NOT EXISTS idx_customers_contract ON customers(contract_type);

-- 2. Monthly Invoices and Billing Transactions Fact Table
CREATE TABLE IF NOT EXISTS monthly_charges (
    billing_id VARCHAR(36) PRIMARY KEY,
    customer_id VARCHAR(36) NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    billing_date DATE NOT NULL,
    amount_billed NUMERIC(10, 2) NOT NULL CHECK (amount_billed >= 0),
    amount_paid NUMERIC(10, 2) NOT NULL DEFAULT 0.00,
    payment_status VARCHAR(20) NOT NULL CHECK (payment_status IN ('Paid', 'Late', 'Defaulted', 'Pending')),
    late_fee NUMERIC(8, 2) NOT NULL DEFAULT 0.00,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_billing_customer_date ON monthly_charges(customer_id, billing_date DESC);
CREATE INDEX IF NOT EXISTS idx_billing_status ON monthly_charges(payment_status);

-- 3. Customer Support Interactions Fact Table
CREATE TABLE IF NOT EXISTS support_tickets (
    ticket_id VARCHAR(36) PRIMARY KEY,
    customer_id VARCHAR(36) NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    created_at TIMESTAMP NOT NULL,
    category VARCHAR(30) NOT NULL CHECK (category IN ('Technical', 'Billing', 'Account', 'Cancellation Request', 'General')),
    priority VARCHAR(15) NOT NULL CHECK (priority IN ('Low', 'Medium', 'High', 'Critical')),
    resolution_hours NUMERIC(6, 1) DEFAULT NULL,
    status VARCHAR(20) NOT NULL CHECK (status IN ('Closed', 'Resolved', 'In Progress', 'Escalated'))
);

CREATE INDEX IF NOT EXISTS idx_tickets_customer_created ON support_tickets(customer_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_tickets_category ON support_tickets(category);

-- 4. Customer Churn Events Ground Truth Table
CREATE TABLE IF NOT EXISTS churn_events (
    churn_id VARCHAR(36) PRIMARY KEY,
    customer_id VARCHAR(36) UNIQUE NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    churn_date DATE DEFAULT NULL,
    churn_reason VARCHAR(100),
    is_churn INTEGER NOT NULL CHECK (is_churn IN (0, 1)),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_churn_customer ON churn_events(customer_id);
CREATE INDEX IF NOT EXISTS idx_churn_flag ON churn_events(is_churn);
