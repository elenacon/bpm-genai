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
        case_df['is_corrected'] = False
        
        # Fill missing timestamps with NaT
        case_df['ParsedTimestamp'] = case_df['ParsedTimestamp'].fillna(pd.NaT)
        
        # Calculate durations
        case_df['Duration'] = case_df['ParsedTimestamp'].diff().dt.total_seconds().fillna(0)
        
        # Identify valid timestamps
        valid_durations = case_df['Duration'][case_df['ParsedTimestamp'].notna()]
        
        if not valid_durations.empty:
            # Calculate IQR for valid durations
            q1 = valid_durations.quantile(0.25)
            q3 = valid_durations.quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            
            # Identify invalid timestamps
            invalid_mask = (case_df['ParsedTimestamp'].isna() | 
                            (case_df['Duration'] < 0) | 
                            (case_df['Duration'] < lower_bound) | 
                            (case_df['Duration'] > upper_bound))
            
            # Correct invalid timestamps
            for i in range(len(case_df)):
                if invalid_mask.iloc[i]:
                    if i > 0 and case_df['ParsedTimestamp'].iloc[i-1] is not pd.NaT:
                        # Use previous valid timestamp
                        case_df.at[case_df.index[i], 'ParsedTimestamp'] = case_df['ParsedTimestamp'].iloc[i-1] + timedelta(seconds=1)
                        case_df.at[case_df.index[i], 'is_corrected'] = True
                    elif i < len(case_df) - 1 and case_df['ParsedTimestamp'].iloc[i+1] is not pd.NaT:
                        # Use next valid timestamp
                        case_df.at[case_df.index[i], 'ParsedTimestamp'] = case_df['ParsedTimestamp'].iloc[i+1] - timedelta(seconds=1)
                        case_df.at[case_df.index[i], 'is_corrected'] = True
            
            # Recalculate durations after correction
            case_df['Duration'] = case_df['ParsedTimestamp'].diff().dt.total_seconds().fillna(0)
        
        return case_df

    # Apply correction to each case
    corrected_df = df.groupby('CaseID').apply(correct_timestamps).reset_index(drop=True)
    
    # Format the Timestamp and create the is_corrected column
    corrected_df['Timestamp'] = corrected_df['ParsedTimestamp'].dt.strftime('%Y-%m-%dT%H:%M:%S')
    corrected_df['is_corrected'] = corrected_df['is_corrected'].astype(bool)
    
    # Drop the temporary columns
    corrected_df.drop(columns=['ParsedTimestamp', 'Duration'], inplace=True)
    
    return corrected_df