import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.ensemble import RandomForestRegressor

def repair(df: pd.DataFrame) -> pd.DataFrame:
    # Function to parse timestamps and handle errors
    def parse_timestamp(ts):
        try:
            return datetime.fromisoformat(ts)
        except ValueError:
            return None

    # Parse timestamps and create a new column
    df['ParsedTimestamp'] = df['Timestamp'].apply(parse_timestamp)

    # Identify and correct missing or invalid timestamps
    for case_id, group in df.groupby('CaseID'):
        for i in range(1, len(group)):
            current_row = group.iloc[i]
            previous_row = group.iloc[i - 1]

            # Check for negative duration
            if current_row['ParsedTimestamp'] is None or previous_row['ParsedTimestamp'] is None:
                continue
            
            if current_row['ParsedTimestamp'] < previous_row['ParsedTimestamp']:
                # Swap timestamps
                df.at[current_row.name, 'ParsedTimestamp'], df.at[previous_row.name, 'ParsedTimestamp'] = (
                    previous_row['ParsedTimestamp'], current_row['ParsedTimestamp']
                )
                df.at[current_row.name, 'is_corrected'] = True
                df.at[previous_row.name, 'is_corrected'] = True

    # Prepare data for training the model
    valid_rows = df[df['ParsedTimestamp'].notnull()]
    valid_rows['Duration'] = valid_rows['ParsedTimestamp'].diff().dt.total_seconds().fillna(0)

    # Features for the model
    features = pd.get_dummies(valid_rows[['Activity', 'User', 'Cost']], drop_first=True)
    target = valid_rows['Duration']

    # Train the model
    model = RandomForestRegressor(random_state=42)
    model.fit(features, target)

    # Predict durations for invalid timestamps
    for case_id, group in df.groupby('CaseID'):
        for i in range(1, len(group)):
            current_row = group.iloc[i]
            previous_row = group.iloc[i - 1]

            if current_row['ParsedTimestamp'] is None:
                # Prepare features for prediction
                features_to_predict = pd.DataFrame({
                    'Activity': [current_row['Activity']],
                    'User': [current_row['User']],
                    'Cost': [current_row['Cost']],
                })
                features_to_predict = pd.get_dummies(features_to_predict, drop_first=True)
                predicted_duration = model.predict(features_to_predict)[0]

                # Correct the timestamp
                new_timestamp = previous_row['ParsedTimestamp'] + pd.Timedelta(seconds=predicted_duration)
                df.at[current_row.name, 'ParsedTimestamp'] = new_timestamp
                df.at[current_row.name, 'is_corrected'] = True

    # Format the timestamps and create the output DataFrame
    df['Timestamp'] = df['ParsedTimestamp'].dt.strftime('%Y-%m-%dT%H:%M:%S')
    df['is_corrected'] = df.get('is_corrected', False)

    # Drop the temporary column
    df.drop(columns=['ParsedTimestamp'], inplace=True)

    return df