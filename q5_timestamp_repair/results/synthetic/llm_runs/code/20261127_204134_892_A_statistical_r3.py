import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import re

def repair(df: pd.DataFrame) -> pd.DataFrame:
    # Function to parse timestamps and handle errors
    def parse_timestamp(ts):
        if pd.isna(ts) or ts == '':
            return None
        try:
            return datetime.fromisoformat(ts)
        except ValueError:
            return None

    # Parse timestamps and create a new column
    df['ParsedTimestamp'] = df['Timestamp'].apply(parse_timestamp)

    # Fill missing timestamps with the median duration between valid events
    for case_id, group in df.groupby('CaseID'):
        valid_timestamps = group['ParsedTimestamp'].dropna()
        if len(valid_timestamps) > 1:
            durations = (valid_timestamps.shift(-1) - valid_timestamps).dt.total_seconds()
            median_duration = durations.median()
            for i in range(len(group)):
                if pd.isna(group['ParsedTimestamp'].iloc[i]):
                    if i > 0:
                        group['ParsedTimestamp'].iloc[i] = group['ParsedTimestamp'].iloc[i - 1] + timedelta(seconds=median_duration)

    # Check for negative durations and correct them
    df['Corrected'] = False
    for case_id, group in df.groupby('CaseID'):
        for i in range(1, len(group)):
            if group['ParsedTimestamp'].iloc[i] < group['ParsedTimestamp'].iloc[i - 1]:
                # Swap timestamps
                group['ParsedTimestamp'].iloc[i], group['ParsedTimestamp'].iloc[i - 1] = group['ParsedTimestamp'].iloc[i - 1], group['ParsedTimestamp'].iloc[i]
                group['Corrected'].iloc[i] = True
                group['Corrected'].iloc[i - 1] = True

    # Ensure correct process order
    process_order = ['Register Claim', 'Verify Documents', 'Evaluate Claim', 'Approve Claim', 'Close Claim']
    for case_id, group in df.groupby('CaseID'):
        for i in range(len(group) - 1):
            current_activity_index = process_order.index(group['Activity'].iloc[i])
            next_activity_index = process_order.index(group['Activity'].iloc[i + 1])
            if current_activity_index > next_activity_index:
                # Swap timestamps
                group['ParsedTimestamp'].iloc[i], group['ParsedTimestamp'].iloc[i + 1] = group['ParsedTimestamp'].iloc[i + 1], group['ParsedTimestamp'].iloc[i]
                group['Corrected'].iloc[i] = True
                group['Corrected'].iloc[i + 1] = True

    # Format timestamps back to string and create the final DataFrame
    df['Timestamp'] = df['ParsedTimestamp'].dt.strftime('%Y-%m-%dT%H:%M:%S')
    df['is_corrected'] = df['Corrected']
    df.drop(columns=['ParsedTimestamp', 'Corrected'], inplace=True)

    return df