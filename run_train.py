import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import joblib

# Load dataset
df = pd.read_csv('forest_fires_actual_cleaned.csv')

# Select numeric columns
num_cols = df.select_dtypes(include=['number']).columns.tolist()
target = 'area_log1p' if 'area_log1p' in num_cols else num_cols[-1]  # check this carefully
features = [c for c in num_cols if c != target]

X = df[features].fillna(0)
y = df[target].fillna(0)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestRegressor(
    n_estimators=300,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=3,
    random_state=42
)
model.fit(X_train, y_train)

# Save model
joblib.dump(model, 'forest_fire_rf.pkl')
print('✅ Training complete, model saved to forest_fire_rf.pkl')

# ---- Evaluation ----
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n📊 Model Evaluation Report:")
print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"R² Score (Accuracy): {r2:.4f}")
