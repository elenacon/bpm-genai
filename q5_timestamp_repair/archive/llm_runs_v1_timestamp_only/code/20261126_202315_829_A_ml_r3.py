import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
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
    
    # Encode categorical features
    le_user = LabelEncoder()
    le_activity = LabelEncoder()
    correct_events['User_Encoded'] = le_user.fit_transform(correct_events['User'])
    correct_events['Activity_Encoded'] = le_activity.fit_transform(correct_events['Activity'])

    # Features for the model
    features = ['Cost', 'User_Encoded', 'Activity_Encoded']
    X = correct_events[features]
    y = correct_events['Duration']

    # Train the model
    model = RandomForestRegressor(random_state=42)
    model.fit(X, y)

    # Correct the wrong timestamps
    for i, row in df.iterrows():
        if row['is_wrong']:
            # Find the previous correct timestamp
            prev_event = df[(df['CaseID'] == row['CaseID']) & (~df['is_wrong']) & (df.index < i)]
            if not prev_event.empty:
                prev_timestamp = prev_event.iloc[-1]['Parsed_Timestamp']
                # Predict the duration
                features_to_predict = np.array([[row['Cost'], le_user.transform([row['User']])[0], le_activity.transform([row['Activity']])[0]]])
                predicted_duration = model.predict(features_to_predict)[0]
                new_timestamp = prev_timestamp + timedelta(seconds=predicted_duration)
                df.at[i, 'Parsed_Timestamp'] = new_timestamp
                df.at[i, 'is_corrected'] = True

    # Format the corrected timestamps
    df['Timestamp'] = df['Parsed_Timestamp'].dt.strftime('%Y-%m-%dT%H:%M:%S')
    df['is_corrected'] = df['is_corrected'].astype(bool)

    # Drop the helper columns
    df.drop(columns=['Parsed_Timestamp', 'is_wrong', 'User_Encoded', 'Activity_Encoded'], inplace=True)

    return df