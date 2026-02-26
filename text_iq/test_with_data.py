import os
import sys
import glob
import time
import pandas as pd
import orjson
import re
import tempfile
from typing import Optional

# Ensure current directory is in python path for imports
sys.path.append(os.getcwd())

# Import the main function from extract.py
try:
    from extract_qa import main as qa_single
except ImportError:
    print("Error: Could not import 'extract.py'. Ensure it is in the same directory.")
    sys.exit(1)

# --- Configuration ---
# DATA_DIR = "MG QA data"
DATA_DIR = "~/.stu/downloads"
CRM_FILE = os.path.join(DATA_DIR, "Sap data CSI.csv") 
PARAMS_FILE = "QA_params.json"
OUTPUT_FILE = os.path.join(DATA_DIR, "Audit Data CSI_Generated.csv")

def get_call_id_from_filename(filename: str) -> Optional[str]:
    """
    Extracts the ID from filenames like 'Abhishek Call 25603425.wav'.
    Returns the digits found after 'Call'.
    """
    # Regex looks for 'Call' followed by whitespace and then digits
    match = re.search(r"Call\s+(\d+)", filename, re.IGNORECASE)
    if match:
        return match.group(1)
    return None

def find_crm_row(call_id: str, crm_df: pd.DataFrame) -> Optional[pd.Series]:
    """
    Finds the row in the CRM dataframe where 'Phone Call ID' matches the provided call_id.
    """
    if not call_id:
        return None
    
    target_col = 'Phone Call ID'
    
    # Check if column exists, if not, try to be helpful but strict about the ID part
    if target_col not in crm_df.columns:
        # Check for case-insensitive match
        cols = [c for c in crm_df.columns if c.lower() == 'phone call id']
        if cols:
            target_col = cols[0]
        else:
            raise ValueError(f"Column '{target_col}' not found in CSV. Available columns: {list(crm_df.columns)}")

    # Perform Match (converting both to string to be safe)
    # Strip whitespace and match exact string
    matches = crm_df[crm_df[target_col].astype(str).str.strip() == str(call_id).strip()]
    
    if not matches.empty:
        return matches.iloc[0]
    return None

def flatten_results(metadata: pd.Series, assessment_df: pd.DataFrame, params_df: pd.DataFrame) -> dict:
    """
    Merges metadata and assessment results into a single dictionary 
    for the output CSV.
    """
    row = metadata.to_dict()
    
    for _, param in params_df.iterrows():
        idx = param['index']
        p_name = param['name']
        
        # Default values
        evaluation = "Not Evaluated"
        reason = "N/A"
        
        if idx in assessment_df.index:
            evaluation = assessment_df.loc[idx, 'evaluation']
            reason = assessment_df.loc[idx, 'reason']
            
        # Map to columns
        row[p_name] = evaluation
        row[f"Remarks_{p_name}"] = reason
        
        # Derived Pass/Fail for the CSV
        weightage_col = f"Weightage_{p_name}"
        if "Excellent" in str(evaluation):
            row[weightage_col] = "Pass"
        elif "Coaching" in str(evaluation) or "Fail" in str(evaluation):
            row[weightage_col] = "Fail"
        else:
            row[weightage_col] = ""

    return row

def main():
    # 1. Load Data
    print(f"Loading CRM data from {CRM_FILE}...")
    if not os.path.exists(CRM_FILE):
        print(f"Error: {CRM_FILE} not found.")
        return

    try:
        crm_df = pd.read_csv(CRM_FILE)
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return
    
    print(f"Loading Parameters from {PARAMS_FILE}...")
    if not os.path.exists(PARAMS_FILE):
        print(f"Error: {PARAMS_FILE} not found.")
        return

    with open(PARAMS_FILE, 'rb') as f:
        params_data = orjson.loads(f.read())
    params_df = pd.DataFrame(params_data['data'])

    # 2. Find Audio Files
    audio_files = glob.glob(os.path.join(DATA_DIR, "*.wav"))
    print(f"Found {len(audio_files)} audio files in {DATA_DIR}.")

    all_results = []

    for audio_path in audio_files:
        filename = os.path.basename(audio_path)
        print(f"\n--- Processing: {filename} ---")
        
        # A. Extract ID
        call_id = get_call_id_from_filename(filename)
        if not call_id:
            print(f"  [WARN] Could not extract ID from {filename}. Skipping.")
            continue
            
        # B. Match Metadata
        try:
            crm_row = find_crm_row(call_id, crm_df)
        except ValueError as ve:
            print(f"  [ERROR] {ve}")
            return # Stop if column is missing completely

        if crm_row is None:
            print(f"  [WARN] No metadata found for Phone Call ID '{call_id}'. Skipping.")
            continue
            
        print(f"  Matched ID: {call_id} (Agent: {crm_row.get('Agent Name', 'Unknown')})")

        # C. Prepare Files
        transcript_path = os.path.join(os.path.dirname(audio_path), 'Transcript-' + os.path.basename(audio_path)[:-4] + '.json')
        
        if not os.path.exists(transcript_path):
            print(f"  [WARN] Transcript file {transcript_path} not found. Skipping.")
            continue
            
        # Create temp file for CRM json (extract.py expects a file path)
        # Using 'wb+' because orjson dumps bytes
        with tempfile.NamedTemporaryFile(mode='w+', delete=False, suffix='.txt') as temp_crm:
            temp_crm.write(re.sub(r' {2,}', ' : ', crm_row.to_string()))
            temp_crm_path = temp_crm.name

        # D. Run Assessment
        try:
            # Create Mock Args
            class Args:
                transcript_json = transcript_path
                audio_wav = audio_path
                crm_data = temp_crm_path
                parameters_json = PARAMS_FILE
                model = "gpt-5-mini" 
                # audio_model = "gpt-4o-mini-audio-preview"
                audio_model = "gemini-3-flash-preview"

            print("  Running LLM Assessment...")
            eval_df, is_pass = qa_single(Args)
            
            # E. Save Result
            flat_res = flatten_results(crm_row, eval_df, params_df)
            flat_res['Overall Result'] = 'Pass' if is_pass else 'Fail'
            all_results.append(flat_res)
            print(f"  Success. Result: {'Pass' if is_pass else 'Fail'}")

        except Exception as e:
            print(f"  [ERROR] Processing failed: {e}")
            import traceback
            traceback.print_exc()
        finally:
            if os.path.exists(temp_crm_path):
                os.remove(temp_crm_path)
            time.sleep(30)

    # 3. Write Output
    if all_results:
        final_df = pd.DataFrame(all_results)
        
        # Optional: Move 'Overall Result' to front
        cols = list(final_df.columns)
        if 'Overall Result' in cols:
            cols.insert(0, cols.pop(cols.index('Overall Result')))
        final_df = final_df[cols]
        
        final_df.to_csv(OUTPUT_FILE, index=False)
        print(f"\nProcessing complete. Generated report for {len(all_results)} calls.")
        print(f"Results saved to: {OUTPUT_FILE}")
    else:
        print("\nNo calls were successfully processed.")

if __name__ == "__main__":
    main()