readme_content = """# Customer Satisfaction Prediction App

A machine learning web application that predicts customer satisfaction based on support ticket data.

## Setup Instructions

1. Clone this repository
2. Install requirements: `pip install -r requirements.txt`
3. Run the app: `streamlit run app.py`
4. Open browser to: http://localhost:8501

## Files Included
- `app.py` - Main Streamlit application
- `best_model.pkl` - Trained Random Forest model
- `feature_names.pkl` - Feature names for the model
- `requirements.txt` - Python dependencies

## Model Performance
- Algorithm: Random Forest
- Accuracy: 21.12%
- Features: 14 engineered features

Enjoy predicting customer satisfaction! 😊
"""

with open('README.md', 'w') as f:
    f.write(readme_content)

print("README.md created!")