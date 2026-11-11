"""
view_dataset.py - Dataset Inspection and Exploration Script for LawLingo.

This script allows actual viewing and detailed inspection of individual case records
from the merged Indian Supreme Court Judgments metadata (2023-2025).

Tasks performed:
1. Load data/processed/metadata_2023_2025.parquet using pandas.
2. Print total rows, total columns, and all column names.
3. Display first 20 complete records in a readable table format.
4. Display important columns separately.
5. Show 10 random records using a fixed random_state (42).
6. Show 10 records for each year (2023, 2024, 2025).
7. Print one complete sample record formatted as JSON.
8. Print actual value examples for each important field.
9. Export 100 sample records to data/reports/sample_metadata_100.csv.
10. Generate an HTML visualization table at data/reports/dataset_preview.html.
11. Export all 2,535 records with important columns to data/reports/legal_cases_metadata.csv.
12. Print 'DATA VIEWING COMPLETE' along with generated file locations.
"""

import os
import json
import pandas as pd


def main():
    # ---------------------------------------------------------
    # Step 1: Define file paths and load the merged dataset
    # ---------------------------------------------------------
    # Get the project root directory (two levels up from src/data/)
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    
    input_parquet_path = os.path.join(project_root, "data", "processed", "metadata_2023_2025.parquet")
    reports_dir = os.path.join(project_root, "data", "reports")
    os.makedirs(reports_dir, exist_ok=True)

    print("=" * 80)
    print("LawLingo: Detailed Dataset Viewing & Inspection")
    print("=" * 80)
    print(f"Loading dataset from: {input_parquet_path}\n")

    # Load parquet metadata into a pandas DataFrame
    df = pd.read_parquet(input_parquet_path)

    # Configure pandas display options so text is not cut off in terminal output
    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', 100)
    pd.set_option('display.width', 1000)
    pd.set_option('display.max_colwidth', None)

    # List of key legal columns requested for targeted viewing
    important_columns = [
        "case_id", "title", "petitioner", "respondent", "judge",
        "citation", "decision_date", "court", "disposal_nature", "year", "path"
    ]

    # ---------------------------------------------------------
    # Step 2: Print total rows, total columns, and column names
    # ---------------------------------------------------------
    total_rows, total_cols = df.shape
    print(f"--- 1. DATASET SHAPE & COLUMNS ---")
    print(f"Total Rows: {total_rows}")
    print(f"Total Columns: {total_cols}\n")
    print("All Column Names:")
    for idx, col_name in enumerate(df.columns, 1):
        print(f"  {idx:2d}. {col_name}")
    print("-" * 80 + "\n")

    # ---------------------------------------------------------
    # Step 3: Display the first 20 complete records
    # ---------------------------------------------------------
    print("--- 2. FIRST 20 COMPLETE RECORDS ---")
    print(df.head(20).to_string())
    print("-" * 80 + "\n")

    # ---------------------------------------------------------
    # Step 4: Display important columns for the first 20 records
    # ---------------------------------------------------------
    print("--- 3. FIRST 20 RECORDS (IMPORTANT COLUMNS ONLY) ---")
    print(df[important_columns].head(20).to_string())
    print("-" * 80 + "\n")

    # ---------------------------------------------------------
    # Step 5: Show 10 random records using a fixed random_state
    # ---------------------------------------------------------
    print("--- 4. 10 RANDOM RECORDS (REPRODUCIBLE, random_state=42) ---")
    random_sample_df = df[important_columns].sample(n=10, random_state=42)
    print(random_sample_df.to_string())
    print("-" * 80 + "\n")

    # ---------------------------------------------------------
    # Step 6: Show 10 records from each year (2023, 2024, 2025)
    # ---------------------------------------------------------
    print("--- 5. 10 SAMPLE RECORDS FOR EACH YEAR ---")
    for yr in [2023, 2024, 2025]:
        print(f"\n>>> YEAR {yr} (10 Sample Records):")
        year_sample = df[df["year"] == yr][important_columns].head(10)
        print(year_sample.to_string())
    print("-" * 80 + "\n")

    # ---------------------------------------------------------
    # Step 7: Print one complete sample record as a dictionary/JSON
    # ---------------------------------------------------------
    print("--- 6. COMPLETE SAMPLE RECORD (JSON FORMAT) ---")
    sample_record_dict = df.iloc[0].to_dict()
    # Convert any non-serializable objects (like timestamps or numpy types) to string
    clean_sample_dict = {
        k: (str(v) if pd.notna(v) else None) for k, v in sample_record_dict.items()
    }
    print(json.dumps(clean_sample_dict, indent=2, ensure_ascii=False))
    print("-" * 80 + "\n")

    # ---------------------------------------------------------
    # Step 8: Print actual value examples for each important field
    # ---------------------------------------------------------
    print("--- 7. ACTUAL VALUE EXAMPLES FOR IMPORTANT FIELDS ---")
    for col in important_columns:
        # Find non-null and non-empty example values
        non_empty_series = df[col].dropna()
        non_empty_series = non_empty_series[non_empty_series.astype(str).str.strip() != ""]
        examples = non_empty_series.head(3).tolist()
        print(f"\nField: '{col}'")
        for i, val in enumerate(examples, 1):
            print(f"  Example {i}: {val}")
    print("-" * 80 + "\n")

    # ---------------------------------------------------------
    # Step 9 & 10: Create a human-readable CSV with 100 sample records
    # ---------------------------------------------------------
    sample_100_path = os.path.join(reports_dir, "sample_metadata_100.csv")
    sample_100_df = df.sample(n=100, random_state=42)[important_columns]
    sample_100_df.to_csv(sample_100_path, index=False)
    print(f"Created 100-record sample CSV: {sample_100_path}")

    # ---------------------------------------------------------
    # Step 11: Create an HTML dataset preview table
    # ---------------------------------------------------------
    html_preview_path = os.path.join(reports_dir, "dataset_preview.html")
    generate_html_table(df[important_columns].head(100), html_preview_path, total_rows)
    print(f"Created HTML dataset preview table: {html_preview_path}")

    # ---------------------------------------------------------
    # Step 12: Create a smaller CSV containing all 2,535 records with key columns
    # ---------------------------------------------------------
    legal_cases_csv_path = os.path.join(reports_dir, "legal_cases_metadata.csv")
    df[important_columns].to_csv(legal_cases_csv_path, index=False)
    print(f"Created full key metadata CSV (2,535 records): {legal_cases_csv_path}")

    # ---------------------------------------------------------
    # Step 15: Print final summary text as specified
    # ---------------------------------------------------------
    print("\n" + "=" * 80)
    print("DATA VIEWING COMPLETE")
    print("=" * 80)
    print("Created files:")
    print(f"- sample_metadata_100.csv: {sample_100_path}")
    print(f"- dataset_preview.html:   {html_preview_path}")
    print(f"- legal_cases_metadata.csv: {legal_cases_csv_path}")
    print("=" * 80)


def generate_html_table(df_subset, output_html_path, total_count):
    """
    Generate a styled, interactive-looking HTML file to inspect records cleanly in a browser.
    """
    rows_html = ""
    for idx, row in df_subset.iterrows():
        rows_html += "<tr>"
        rows_html += f"<td>{idx + 1}</td>"
        rows_html += f"<td><code>{row.get('case_id', '')}</code></td>"
        rows_html += f"<td class='title-cell'><strong>{row.get('title', '')}</strong></td>"
        rows_html += f"<td>{row.get('petitioner', '')}</td>"
        rows_html += f"<td>{row.get('respondent', '')}</td>"
        rows_html += f"<td>{row.get('judge', '')}</td>"
        rows_html += f"<td><span class='badge citation-badge'>{row.get('citation', '')}</span></td>"
        rows_html += f"<td>{row.get('decision_date', '')}</td>"
        rows_html += f"<td>{row.get('court', '')}</td>"
        rows_html += f"<td><span class='badge disposal-badge'>{row.get('disposal_nature', '')}</span></td>"
        rows_html += f"<td>{row.get('year', '')}</td>"
        rows_html += f"<td><small class='path-text'>{row.get('path', '')}</small></td>"
        rows_html += "</tr>\n"

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>LawLingo - Indian Supreme Court Dataset Preview</title>
    <style>
        :root {{
            --bg-color: #0f172a;
            --card-bg: #1e293b;
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
            --accent-blue: #38bdf8;
            --accent-green: #34d399;
            --accent-purple: #c084fc;
            --border-color: #334155;
            --table-hover: #26334d;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background-color: var(--bg-color);
            color: var(--text-main);
            margin: 0;
            padding: 24px;
        }}
        .header {{
            margin-bottom: 24px;
            padding: 20px;
            background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
            border: 1px solid var(--border-color);
            border-radius: 12px;
        }}
        h1 {{
            margin: 0 0 8px 0;
            font-size: 24px;
            color: var(--accent-blue);
        }}
        p {{
            margin: 0;
            color: var(--text-muted);
            font-size: 14px;
        }}
        .table-container {{
            overflow-x: auto;
            border: 1px solid var(--border-color);
            border-radius: 12px;
            background-color: var(--card-bg);
            box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5);
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 13px;
            text-align: left;
        }}
        th {{
            background-color: #0f172a;
            color: var(--accent-blue);
            padding: 14px 12px;
            font-weight: 600;
            border-bottom: 2px solid var(--border-color);
            white-space: nowrap;
            position: sticky;
            top: 0;
        }}
        td {{
            padding: 12px;
            border-bottom: 1px solid var(--border-color);
            vertical-align: top;
            color: #cbd5e1;
        }}
        tr:hover {{
            background-color: var(--table-hover);
        }}
        code {{
            background-color: #0f172a;
            color: var(--accent-green);
            padding: 3px 6px;
            border-radius: 4px;
            font-family: monospace;
            font-size: 12px;
        }}
        .badge {{
            display: inline-block;
            padding: 3px 8px;
            border-radius: 12px;
            font-size: 11px;
            font-weight: 600;
        }}
        .citation-badge {{
            background-color: rgba(56, 189, 248, 0.15);
            color: var(--accent-blue);
            border: 1px solid rgba(56, 189, 248, 0.3);
        }}
        .disposal-badge {{
            background-color: rgba(192, 132, 252, 0.15);
            color: var(--accent-purple);
            border: 1px solid rgba(192, 132, 252, 0.3);
        }}
        .title-cell {{
            max-width: 280px;
            word-wrap: break-word;
            color: #ffffff;
        }}
        .path-text {{
            color: #64748b;
            font-family: monospace;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>⚖️ LawLingo: Indian Supreme Court Case Dataset Preview</h1>
        <p>Displaying 100 sample metadata records out of <strong>{total_count:,}</strong> total Supreme Court judgments (2023–2025).</p>
    </div>
    <div class="table-container">
        <table>
            <thead>
                <tr>
                    <th>#</th>
                    <th>Case ID</th>
                    <th>Title</th>
                    <th>Petitioner</th>
                    <th>Respondent</th>
                    <th>Judge / Coram</th>
                    <th>Citation</th>
                    <th>Decision Date</th>
                    <th>Court</th>
                    <th>Disposal Nature</th>
                    <th>Year</th>
                    <th>S3 Object Path</th>
                </tr>
            </thead>
            <tbody>
                {rows_html}
            </tbody>
        </table>
    </div>
</body>
</html>
"""
    with open(output_html_path, "w", encoding="utf-8") as f:
        f.write(html_content)


if __name__ == "__main__":
    main()
