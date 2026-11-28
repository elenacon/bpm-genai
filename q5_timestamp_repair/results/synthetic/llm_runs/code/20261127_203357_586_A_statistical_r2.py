import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import re

def repair(df: pd.DataFrame) -> pd.DataFrame:
    # Function to parse and correct timestamps
    def parse_timestamp(ts):
        if pd.isna(ts) or ts == '':
            return None
        try:
            return datetime.fromisoformat(ts)
        except ValueError:
            return None

    # Parse timestamps and create a new column
    df['ParsedTimestamp'] = df['Timestamp'].apply(parse_timestamp)

    # Fill missing timestamps with the previous valid timestamp
    df['ParsedTimestamp'] = df.groupby('CaseID')['ParsedTimestamp'].ffill()

    # Identify and correct truncated timestamps
    for i in range(len(df)):
        if df['ParsedTimestamp'].iloc[i] is None:
            continue
        if df['ParsedTimestamp'].iloc[i].hour == 0 and df['ParsedTimestamp'].iloc[i].minute == 0:
            df['ParsedTimestamp'].iloc[i] = df['ParsedTimestamp'].iloc[i].replace(hour=12, minute=0, second=0)

    # Calculate durations and identify incorrect timestamps
    df['Duration'] = df.groupby('CaseID')['ParsedTimestamp'].diff().dt.total_seconds().fillna(0)
    df['ActivityOrder'] = df.groupby('CaseID')['Activity'].transform(lambda x: pd.Series(range(len(x))))

    # Correct timestamps based on the process order
    process_order = ['Register Claim', 'Verify Documents', 'Evaluate Claim', 'Approve Claim', 'Close Claim']
    for case_id, group in df.groupby('CaseID'):
        for j in range(1, len(group)):
            current_activity = group.iloc[j]['Activity']
            previous_activity = group.iloc[j - 1]['Activity']
            if process_order.index(current_activity) < process_order.index(previous_activity):
                # Swap timestamps
                df.loc[group.index[j], 'ParsedTimestamp'], df.loc[group.index[j - 1], 'ParsedTimestamp'] = (
                    df.loc[group.index[j - 1], 'ParsedTimestamp'],
                    df.loc[group.index[j], 'ParsedTimestamp']
                )
                df.loc[group.index[j], 'is_corrected'] = True
                df.loc[group.index[j - 1], 'is_corrected'] = True

    # Format timestamps and create the output DataFrame
    df['Timestamp'] = df['ParsedTimestamp'].dt.strftime('%Y-%m-%dT%H:%M:%S')
    df['is_corrected'] = df.get('is_corrected', False)

    # Drop the temporary columns
    df.drop(columns=['ParsedTimestamp', 'Duration', 'ActivityOrder'], inplace=True)

    return df