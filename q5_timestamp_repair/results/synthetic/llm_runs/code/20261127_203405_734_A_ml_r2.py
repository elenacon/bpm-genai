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

            # Check for negative duration or invalid timestamps
            if current_row['ParsedTimestamp'] is None or previous_row['ParsedTimestamp'] is None:
                continue
            
            if current_row['ParsedTimestamp'] < previous_row['ParsedTimestamp']:
                # Swap timestamps
                df.loc[current_row.name, 'ParsedTimestamp'], df.loc[previous_row.name, 'ParsedTimestamp'] = (
                    previous_row['ParsedTimestamp'], current_row['ParsedTimestamp']
                )
                df.loc[current_row.name, 'is_corrected'] = True
                df.loc[previous_row.name, 'is_corrected'] = True

    # Prepare data for training the model
    valid_rows = df[df['ParsedTimestamp'].notnull()]
    valid_rows['Duration'] = valid_rows['ParsedTimestamp'].diff().dt.total_seconds().fillna(0)
    valid_rows['Position'] = valid_rows.groupby('CaseID').cumcount()

    # Features and target for the model
    features = valid_rows[['Activity', 'User', 'Cost', 'Position']]
    target = valid_rows['Duration']

    # Train the model
    model = RandomForestRegressor(random_state=42)
    model.fit(pd.get_dummies(features), target)

    # Predict durations for rows with invalid timestamps
    for case_id, group in df.groupby('CaseID'):
        for i in range(len(group)):
            current_row = group.iloc[i]
            if current_row['ParsedTimestamp'] is None:
                # Predict duration based on previous valid row
                if i > 0 and group.iloc[i - 1]['ParsedTimestamp'] is not None:
                    previous_row = group.iloc[i - 1]
                    features_to_predict = pd.DataFrame({
                        'Activity': [current_row['Activity']],
                        'User': [current_row['User']],
                        'Cost': [current_row['Cost']],
                        'Position': [i]
                    })
                    predicted_duration = model.predict(pd.get_dummies(features_to_predict))
                    new_timestamp = previous_row['ParsedTimestamp'] + pd.Timedelta(seconds=predicted_duration[0])
                    df.loc[current_row.name, 'ParsedTimestamp'] = new_timestamp
                    df.loc[current_row.name, 'is_corrected'] = True

    # Format the timestamps and create the output DataFrame
    df['Timestamp'] = df['ParsedTimestamp'].dt.strftime('%Y-%m-%dT%H:%M:%S')
    df['is_corrected'] = df.get('is_corrected', False)

    # Drop the temporary column
    df.drop(columns=['ParsedTimestamp'], inplace=True)

    return df