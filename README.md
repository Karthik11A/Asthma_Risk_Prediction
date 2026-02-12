# Asthma Risk Prediction (SVM + Naive Bayes) — Python-only project

Structure:
- app/streamlit_app.py : Streamlit UI (login, input, prediction, history + graphs)
- data/asthma_disease_data.csv : sample dataset (26 features + label)
- models/ : where trained models and artifacts will be saved (feature_columns.joblib, scaler.joblib, label_encoder.joblib, svm_model.joblib, nb_model.joblib)
- src/preprocessing.py : preprocessing pipeline
- src/train.py : training script (trains SVM and Gaussian NB)
- src/utils.py : helper functions (predict, load models)
- requirements.txt : Python dependencies

How to use:
1. Install dependencies:
   pip install -r requirements.txt

2. If you have your dataset, place it at `data/asthma_disease_data.csv`.
   - The script expects a target column named `outcome` with values 'stable' or 'unstable'.
   - If no dataset is provided, a small synthetic dataset is included for demonstration.

3. Train models:
   python src/train.py --data data/asthma_disease_data.csv

   This will create joblib files in `models/`.

4. Run the UI:
   streamlit run app/streamlit_app.py

Default demo login:
- username: demo
- password: demo

Notes:
- The preprocessing selects the top 6 predictive features automatically. The Streamlit UI shows those main features for quick input.
- Daily monitoring: after login you can submit daily inputs and they will be saved to `data/user_history.csv` and plotted.

Enjoy!