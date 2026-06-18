# CodeAlpha Heart Risk Prediction Model

This project is a machine learning pipeline and interactive dashboard for predicting cardiovascular disease (CVD) risk levels (e.g., LOW, INTERMEDIARY, HIGH). It uses clinical, demographic, and lifestyle metrics to train and evaluate various classifier models, select the best one, and expose it through a Streamlit-based web interface.

## Project Structure

- [heart_risk_model.py](file:///C:/Users/smoni/Desktop/codealpha/CodeAlpha_HeartRisk_Model/heart_risk_model.py): Contains the [HeartRiskPipeline](file:///C:/Users/smoni/Desktop/codealpha/CodeAlpha_HeartRisk_Model/heart_risk_model.py#L26) class that manages loading data, performing exploratory data analysis (EDA), preprocessing features, training multiple classifiers (Logistic Regression, Decision Tree, Random Forest, XGBoost), hyperparameter tuning, saving models, and making predictions.
- [frontend.py](file:///C:/Users/smoni/Desktop/codealpha/CodeAlpha_HeartRisk_Model/frontend.py): A Streamlit web dashboard where users can input patient details (clinical metrics, lifestyle factors, demographics) to receive risk level predictions, probabilities, and recommendations in real time.
- [requirements.txt](file:///C:/Users/smoni/Desktop/codealpha/CodeAlpha_HeartRisk_Model/requirements.txt): Lists the Python dependencies required for the project.
- [Newdata.csv](file:///C:/Users/smoni/Desktop/codealpha/CodeAlpha_HeartRisk_Model/Newdata.csv): Logs new predictions made via the Streamlit interface for further review or training.

## Installation

Install the required Python packages:

```bash
pip install -r requirements.txt
```

## How to Use

### 1. Train the Model

To train the machine learning pipeline and save the best-performing model, run:

```bash
python heart_risk_model.py
```

This script:
1. Loads the source CVD dataset.
2. Generates exploratory visualizations in the `outputs/` directory.
3. Preprocesses and scales the data.
4. Explores several algorithms (Logistic Regression, Decision Tree, Random Forest, and XGBoost) and performs Randomized Search hyperparameter tuning.
5. Saves the trained model to `models/heart_risk_model.joblib` and the label encoder to `models/label_encoder.joblib`.

### 2. Start the Streamlit Dashboard

Run the following command to start the interactive web application:

```bash
streamlit run frontend.py
```

The portal provides form fields to enter demographic details, vitals, clinical metrics (such as blood pressure and cholesterol), and lifestyle history. Submitting the form generates a CVD risk level along with clinical recommendations, and appends the patient records to `Newdata.csv`.
