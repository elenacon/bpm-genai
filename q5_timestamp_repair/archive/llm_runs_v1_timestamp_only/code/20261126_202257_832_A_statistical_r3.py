import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import re

def repair(df: pd.DataFrame) -> pd.DataFrame:
    def parse_timestamp(ts):
        if pd.isna(ts) or ts == '':
            return None
        try:
            return datetime.fromisoformat(ts)
        except ValueError:
            return None

    def correct_timestamp(case_events):
        corrected_events = []
        for i, row in case_events.iterrows():
            ts = parse_timestamp(row['Timestamp'])
            if ts is None:
                # If timestamp is None, we need to interpolate
                if i == 0:
                    # First event, cannot interpolate, use a placeholder
                    corrected_events.append((row, None))
                else:
                    # Interpolate between previous and next valid timestamps
                    prev_ts = corrected_events[-1][1]
                    next_ts = None
                    for j in range(i + 1, len(case_events)):
                        next_row = case_events.iloc[j]
                        next_ts = parse_timestamp(next_row['Timestamp'])
                        if next_ts is not None:
                            break
                    if next_ts is not None:
                        # Interpolate
                        interpolated_ts = prev_ts + (next_ts - prev_ts) / 2
                        corrected_events.append((row, interpolated_ts))
                    else:
                        corrected_events.append((row, prev_ts))
            else:
                # Check for validity
                if i > 0 and ts <= corrected_events[-1][1]:
                    # If timestamp is earlier than the last corrected timestamp
                    ts = corrected_events[-1][1] + timedelta(seconds=1)
                corrected_events.append((row, ts))
        
        return corrected_events

    # Process each case
    df['Corrected_Timestamp'] = None
    df['is_corrected'] = False
    for case_id, case_events in df.groupby('CaseID'):
        corrected_events = correct_timestamp(case_events)
        for i, (row, corrected_ts) in enumerate(corrected_events):
            if corrected_ts is not None:
                df.at[row.name, 'Corrected_Timestamp'] = corrected_ts.isoformat()
                df.at[row.name, 'is_corrected'] = True

    # Finalize the Timestamp column
    df['Timestamp'] = df['Corrected_Timestamp'].fillna(df['Timestamp'])
    df['is_corrected'] = df['is_corrected'].astype(bool)
    df.drop(columns=['Corrected_Timestamp'], inplace=True)
    
    return df