import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder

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

    # One-hot encode categorical features
    encoder = OneHotEncoder(sparse=False)
    encoded_features = encoder.fit_transform(features[['Activity', 'User']])
    feature_df = pd.DataFrame(encoded_features, columns=encoder.get_feature_names_out(['Activity', 'User']))
    feature_df['Cost'] = features['Cost'].values
    feature_df['Position'] = features['Position'].values

    # Train the regression model
    model = RandomForestRegressor(random_state=42)
    model.fit(feature_df, target)

    # Predict durations for rows with invalid timestamps
    for case_id, group in df.groupby('CaseID'):
        for i in range(len(group)):
            current_row = group.iloc[i]
            if current_row['ParsedTimestamp'] is None:
                # Predict duration based on previous valid row
                if i > 0:
                    previous_row = group.iloc[i - 1]
                    features_to_predict = pd.DataFrame({
                        'Activity': [current_row['Activity']],
                        'User': [current_row['User']],
                        'Cost': [current_row['Cost']],
                        'Position': [i]
                    })
                    encoded_predict = encoder.transform(features_to_predict[['Activity', 'User']])
                    predict_df = pd.DataFrame(encoded_predict, columns=encoder.get_feature_names_out(['Activity', 'User']))
                    predict_df['Cost'] = features_to_predict['Cost'].values
                    predict_df['Position'] = features_to_predict['Position'].values
                    predicted_duration = model.predict(predict_df)[0]
                    new_timestamp = previous_row['ParsedTimestamp'] + pd.Timedelta(seconds=predicted_duration)
                    df.loc[current_row.name, 'ParsedTimestamp'] = new_timestamp
                    df.loc[current_row.name, 'is_corrected'] = True

    # Format the timestamps and create the final output
    df['Timestamp'] = df['ParsedTimestamp'].dt.strftime('%Y-%m-%dT%H:%M:%S')
    df['is_corrected'] = df.get('is_corrected', False).fillna(False).astype(bool)

    # Drop the temporary column
    df.drop(columns=['ParsedTimestamp'], inplace=True)

    return df