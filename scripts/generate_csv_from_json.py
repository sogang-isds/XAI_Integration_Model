#!/usr/bin/env python3
"""
Script to generate CSV files from JSON data

This script reads JSON files and generates CSV files with audio file paths and metadata.
Output format: speaker_id, 002_path, 003_path, 004_path, 005_path, severity

Supports both 'complete' and 'all' type JSON files from various data versions.
"""

import json
import pandas as pd
import os
import sys
from pathlib import Path

# Add parent directory to path to import common
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import AUDIO_DATA_HOME


def load_json_data(json_file):
    """Load JSON data from file"""
    with open(json_file, 'r', encoding='utf-8') as f:
        return json.load(f)


def extract_csv_data(json_data, base_path):
    """Extract CSV data from JSON structure"""
    rows = []

    # Extract data by task
    by_task = json_data.get('by_task', {})

    for task_data in by_task.values():
        files = task_data.get('files', [])

        for file_info in files:
            speaker_id = file_info.get('speaker_id')
            severity = file_info.get('severity', 0)
            wav_path = file_info.get('wav', '')

            if not speaker_id or not wav_path:
                continue

            # Generate paths for tasks 002, 003, 004, 005
            row = {'speaker_id': speaker_id, 'severity': severity}

            # Extract base pattern for generating other task paths from JSON wav path
            # JSON wav path format: wav/SPEAKER_ID_SEVERITY/SPEAKER_TASK_SEVERITY.wav
            wav_dir = os.path.dirname(wav_path)
            wav_filename = os.path.basename(wav_path)

            # Parse filename to extract speaker and task info
            # Expected format: SPEAKER_TASK_SEVERITY.wav
            base_filename = wav_filename.replace('.wav', '')
            parts = base_filename.split('_')

            if len(parts) >= 3:
                speaker_part = parts[0]  # SPK017, SPK012, etc.
                severity_part = parts[2] # 1, 2, etc.

                # Generate paths for tasks 002, 003, 004, 005 and check if they exist
                valid_paths = {}
                for task_num in ['002', '003', '004', '005']:
                    task_filename = f"{speaker_part}_{task_num}_{severity_part}.wav"
                    task_path = os.path.join(base_path, wav_dir, task_filename)

                    # Check if file exists
                    if os.path.exists(task_path):
                        valid_paths[f'{task_num}_path'] = task_path
                    else:
                        valid_paths[f'{task_num}_path'] = None

                # Only add row if at least one task file exists
                if any(path is not None for path in valid_paths.values()):
                    row.update(valid_paths)
                    rows.append(row)
            else:
                # Fallback: check if original path exists
                full_wav_path = os.path.join(base_path, wav_path)
                if os.path.exists(full_wav_path):
                    for task_num in ['002', '003', '004', '005']:
                        row[f'{task_num}_path'] = full_wav_path
                    rows.append(row)

    return rows


def generate_csv(json_file, output_file, base_path):
    """Generate CSV file from JSON data"""
    print(f"Processing {json_file}...")

    # Load JSON data
    json_data = load_json_data(json_file)

    # Extract CSV data
    csv_data = extract_csv_data(json_data, base_path)

    if not csv_data:
        print(f"No data found in {json_file}")
        return

    # Create DataFrame
    df = pd.DataFrame(csv_data)

    # Reorder columns to match train_all.csv format
    columns = ['speaker_id', '002_path', '003_path', '004_path', '005_path', 'severity']
    df = df[columns]

    # Remove duplicates based on speaker_id
    df = df.drop_duplicates(subset=['speaker_id'])

    # Sort by speaker_id
    df = df.sort_values('speaker_id')

    # Count how many files exist per speaker
    existing_files_count = 0
    for _, row in df.iterrows():
        file_count = sum(1 for col in ['002_path', '003_path', '004_path', '005_path']
                        if pd.notna(row[col]) and row[col] is not None)
        existing_files_count += file_count

    # Save to CSV
    df.to_csv(output_file, index=False)
    print(f"Generated {output_file} with {len(df)} speakers and {existing_files_count} existing audio files")


def get_file_mappings(file_type="complete"):
    """Get file mappings based on type (complete or all)"""
    if file_type == "complete":
        return [
            ("data/v1.9.2/complete_files/train_complete_files_v1.9.2.json", "data/v1.9.2/train_complete.csv"),
            ("data/v1.9.2/complete_files/valid_complete_files_v1.9.2.json", "data/v1.9.2/valid_complete.csv"),
            ("data/v1.9.2/complete_files/test_complete_files_v1.9.2.json", "data/v1.9.2/test_complete.csv")
        ]
    elif file_type == "all":
        return [
            ("data/v1.9.2/all_files/train_all_files_v1.9.2.json", "data/v1.9.2/train_all.csv"),
            ("data/v1.9.2/all_files/valid_all_files_v1.9.2.json", "data/v1.9.2/valid_all.csv"),
            ("data/v1.9.2/all_files/test_all_files_v1.9.2.json", "data/v1.9.2/test_all.csv")
        ]
    else:
        raise ValueError("file_type must be 'complete' or 'all'")


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Generate CSV files from JSON data')
    parser.add_argument('--type', choices=['complete', 'all', 'both'], default='both',
                        help='Type of files to process: complete, all, or both (default: complete)')
    parser.add_argument('--debug', action='store_true',
                        help='Print debug information')

    args = parser.parse_args()

    base_path = AUDIO_DATA_HOME

    if args.debug:
        print(f"Debug: AUDIO_DATA_HOME = {AUDIO_DATA_HOME}")
        print(f"Debug: os.getenv('AUDIO_DATA_HOME') = {os.getenv('AUDIO_DATA_HOME')}")
        print(f"Debug: Current working directory = {os.getcwd()}")
        return

    # Process files based on type
    if args.type == 'both':
        file_types = ['complete', 'all']
    else:
        file_types = [args.type]

    for file_type in file_types:
        print(f"\nProcessing {file_type} files...")
        file_mappings = get_file_mappings(file_type)

        for json_file_path, csv_file_path in file_mappings:
            json_file = Path(json_file_path)
            output_file = Path(csv_file_path)

            if json_file.exists():
                generate_csv(json_file, output_file, base_path)
            else:
                print(f"File not found: {json_file}")


if __name__ == "__main__":
    main()