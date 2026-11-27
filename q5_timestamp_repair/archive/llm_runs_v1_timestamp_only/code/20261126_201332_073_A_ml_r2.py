import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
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
    df['Parsed_Timestamp'] = df['Timestamp'].apply(parse_timestamp)

    # Identify incorrect timestamps
    df['is_corrected'] = False
    df['is_wrong'] = df['Parsed_Timestamp'].isna()
    
    # Check for negative durations and mark them as wrong
    for case_id in df['CaseID'].unique():
        case_events = df[df['CaseID'] == case_id].copy()
        for i in range(1, len(case_events)):
            if case_events.iloc[i]['Parsed_Timestamp'] < case_events.iloc[i - 1]['Parsed_Timestamp']:
                df.loc[case_events.index[i], 'is_wrong'] = True

    # Prepare data for training the model
    correct_events = df[~df['is_wrong']].copy()
    correct_events['Duration'] = correct_events['Parsed_Timestamp'].diff().dt.total_seconds().fillna(0)
    
    # Features for the model
    correct_events['Activity_Encoded'] = correct_events['Activity'].astype('category').cat.codes
    correct_events['User_Encoded'] = correct_events['User'].astype('category').cat.codes
    correct_events['Position'] = np.arange(len(correct_events))
    
    features = correct_events[['Activity_Encoded', 'User_Encoded', 'Cost', 'Position']]
    target = correct_events['Duration']
    
    # Train the regression model
    model = RandomForestRegressor(random_state=42)
    model.fit(features, target)

    # Correct the wrong timestamps
    for case_id in df['CaseID'].unique():
        case_events = df[df['CaseID'] == case_id].copy()
        case_events['Activity_Encoded'] = case_events['Activity'].astype('category').cat.codes
        case_events['User_Encoded'] = case_events['User'].astype('category').cat.codes
        case_events['Position'] = np.arange(len(case_events))
        
        for i in range(len(case_events)):
            if case_events.iloc[i]['is_wrong']:
                if i == 0:
                    # First event, cannot correct
                    continue
                # Predict duration based on previous event
                prev_event = case_events.iloc[i - 1]
                features_to_predict = np.array([[prev_event['Activity_Encoded'], 
                                                  prev_event['User_Encoded'], 
                                                  prev_event['Cost'], 
                                                  prev_event.name]])
                predicted_duration = model.predict(features_to_predict)[0]
                new_timestamp = prev_event['Parsed_Timestamp'] + timedelta(seconds=predicted_duration)
                df.loc[case_events.index[i], 'Parsed_Timestamp'] = new_timestamp
                df.loc[case_events.index[i], 'is_corrected'] = True

    # Format the corrected timestamps
    df['Timestamp'] = df['Parsed_Timestamp'].dt.strftime('%Y-%m-%dT%H:%M:%S')
    df.drop(columns=['Parsed_Timestamp', 'is_wrong'], inplace=True)

    return df