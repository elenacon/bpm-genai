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

    def correct_timestamps(case_df):
        case_df['ParsedTimestamp'] = case_df['Timestamp'].apply(parse_timestamp)
        case_df['ParsedTimestamp'] = case_df['ParsedTimestamp'].fillna(method='ffill')
        
        for i in range(1, len(case_df)):
            if case_df['ParsedTimestamp'].iloc[i] < case_df['ParsedTimestamp'].iloc[i - 1]:
                case_df['ParsedTimestamp'].iloc[i] = case_df['ParsedTimestamp'].iloc[i - 1] + timedelta(seconds=1)

        case_df['Duration'] = case_df['ParsedTimestamp'].diff().dt.total_seconds().fillna(0)
        valid_durations = case_df['Duration'][case_df['Duration'] > 0]
        
        if not valid_durations.empty:
            median_duration = valid_durations.median()
            iqr = valid_durations.quantile(0.75) - valid_durations.quantile(0.25)
            lower_bound = valid_durations.quantile(0.25) - 1.5 * iqr
            upper_bound = valid_durations.quantile(0.75) + 1.5 * iqr
            
            for i in range(1, len(case_df)):
                if case_df['Duration'].iloc[i] <= 0 or case_df['Duration'].iloc[i] > upper_bound:
                    case_df['ParsedTimestamp'].iloc[i] = case_df['ParsedTimestamp'].iloc[i - 1] + timedelta(seconds=median_duration)

        case_df['CorrectedTimestamp'] = case_df['ParsedTimestamp'].dt.strftime('%Y-%m-%dT%H:%M:%S')
        return case_df

    df['ParsedTimestamp'] = df['Timestamp'].apply(parse_timestamp)
    df['is_corrected'] = False

    for case_id, case_df in df.groupby('CaseID'):
        corrected_case_df = correct_timestamps(case_df)
        df.loc[case_df.index, 'ParsedTimestamp'] = corrected_case_df['ParsedTimestamp']
        df.loc[case_df.index, 'Timestamp'] = corrected_case_df['CorrectedTimestamp']
        df.loc[case_df.index, 'is_corrected'] = corrected_case_df['ParsedTimestamp'] != case_df['ParsedTimestamp']

    df['is_corrected'] = df['is_corrected'].astype(bool)

    return df