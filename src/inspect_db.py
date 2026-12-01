"""
Database inspection utility for PostgreSQL Churn & Revenue-at-Risk Engine.
Inspects tables, schema columns, row counts, and sample records in PostgreSQL warehouse.
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import pandas as pd
from src.db import test_connection, get_db_config, get_engine, print_connection_instructions

def inspect_postgresql():
    c = get_db_config()
    is_alive, err = test_connection()
    if not is_alive:
        print_connection_instructions(err)
        return
        
    print("\n=======================================================")
    print("POSTGRESQL OPERATIONAL WAREHOUSE")
    print(f"Target: postgresql://{c['user']}@{c['host']}:{c['port']}/{c['database']}")
    print("=======================================================")
    
    engine = get_engine()
    tables_query = """
        SELECT table_name 
        FROM information_schema.tables 
        WHERE table_schema = 'public' 
        ORDER BY table_name;
    """
    with engine.connect() as conn:
        tables_df = pd.read_sql_query(tables_query, conn)
        tables = tables_df["table_name"].tolist()
        
        if not tables:
            print("[INFO] Connected, but no tables found in 'public' schema yet. Run src/ingest.py to populate.")
            return
            
        for tbl in tables:
            count_df = pd.read_sql_query(f"SELECT COUNT(*) as count FROM {tbl};", conn)
            row_count = count_df["count"].iloc[0]
            
            cols_query = f"""
                SELECT column_name, data_type 
                FROM information_schema.columns 
                WHERE table_name = '{tbl}' 
                ORDER BY ordinal_position;
            """
            cols_df = pd.read_sql_query(cols_query, conn)
            cols_str = ", ".join([f"{r['column_name']} ({r['data_type']})" for _, r in cols_df.iterrows()])
            
            print(f"\n📁 Table: '{tbl}' ({row_count:,} rows)")
            print(f"   Schema: {cols_str}")
            
            sample_df = pd.read_sql_query(f"SELECT * FROM {tbl} LIMIT 3;", conn)
            print("   Sample preview:")
            print(sample_df.to_string(index=False))

if __name__ == "__main__":
    inspect_postgresql()
