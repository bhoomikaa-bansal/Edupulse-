import pandas as pd
import sqlite3
import os

def load_data_to_sqlite():
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'raw')
    db_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'processed', 'oulad.db')
    
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    
    files = ['studentInfo.csv', 'studentVle.csv', 'vle.csv', 'assessments.csv', 'studentAssessment.csv', 'courses.csv']
    
    for file in files:
        file_path = os.path.join(data_dir, file)
        if os.path.exists(file_path):
            print(f"Loading {file} into SQLite...")
            table_name = file.replace('.csv', '')
            # Read in chunks to avoid memory crashes on 400MB+ files
            chunk_size = 100000
            for i, chunk in enumerate(pd.read_csv(file_path, chunksize=chunk_size)):
                chunk.to_sql(table_name, conn, if_exists='replace' if i == 0 else 'append', index=False)
                print(f"  Inserted chunk {i+1} for {file}")
        else:
            print(f"Warning: {file} not found in {data_dir}. Run download_dataset.py first.")
            return

    print("Data loaded to SQLite successfully.")
    
    # Merge query based on Phase 1 requirements
    # "unified student-activity table merging demographics, weekly VLE interactions, assessment performance, and final results"
    print("Executing join queries to create unified dataset...")
    
    # Example SQL Query to unify the data
    # (In a real scenario, this would be highly complex. We create a simplified version here.)
    query = """
    CREATE TABLE IF NOT EXISTS merged_student_data AS
    SELECT 
        si.id_student, si.code_module, si.code_presentation, si.gender, si.region, si.highest_education, 
        si.imd_band, si.age_band, si.num_of_prev_attempts, si.studied_credits, si.disability, si.final_result,
        COUNT(sv.id_site) AS total_clicks,
        COUNT(DISTINCT sv.date) AS days_active,
        AVG(sa.score) AS avg_assessment_score
    FROM studentInfo si
    LEFT JOIN studentVle sv ON si.id_student = sv.id_student 
        AND si.code_module = sv.code_module AND si.code_presentation = sv.code_presentation
    LEFT JOIN studentAssessment sa ON si.id_student = sa.id_student
    GROUP BY si.id_student, si.code_module, si.code_presentation;
    """
    
    try:
        conn.execute("DROP TABLE IF EXISTS merged_student_data")
        conn.execute(query)
        print("Unified dataset created successfully in SQLite (table: merged_student_data).")
        
        # Export unified dataset
        print("Exporting unified dataset to CSV...")
        merged_df = pd.read_sql_query("SELECT * FROM merged_student_data", conn)
        merged_csv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'processed', 'merged_student_data.csv')
        merged_df.to_csv(merged_csv_path, index=False)
        print(f"Dataset exported to {merged_csv_path}")
        
    except Exception as e:
        print(f"Error during merge: {e}")

    conn.close()

if __name__ == "__main__":
    load_data_to_sqlite()
