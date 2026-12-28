<div align="center">

# 🏡 Jaipur House Price Prediction

### An end-to-end Machine Learning project to estimate residential property prices in Jaipur.

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine_Learning-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

**Explore the property • Enter its details • Get an instant estimated price**

</div>

---

## ✨ Project Overview

**Jaipur House Price Prediction** is an interactive Machine Learning application that estimates property prices using locality, property type, area, BHK, bathrooms, property age, and parking availability.

The project demonstrates the end-to-end ML workflow—from data preparation and model evaluation to saving a trained pipeline and deploying it through Streamlit.

> 📌 **Dataset note:** This project uses a synthetic educational dataset created for learning and demonstration. Predictions are not actual market valuations.

## 🖥️ Application Preview

### 🏠 Home Page
![Home page](screenshots/home-page.webp)

### 📊 Property Details & Prediction
![Property details and prediction result](screenshots/prediction-form-and-result.webp)
### 🏘️ Property Type Selection

![Property Type Selection](screenshots/property_type.png)
### 🧾 Prediction History
![Prediction history and footer](screenshots/prediction-history-and-footer.webp)

---

## 🚀 Features

- 🏘️ Multiple property types: Apartment, Independent House, and Villa.
- 📍 Six supported Jaipur localities.
- 🧹 Data preprocessing: missing-value imputation, categorical encoding, and feature scaling.
- 🤖 Model experimentation with Linear Regression and Random Forest Regressor.
- 🔗 Reusable Scikit-learn preprocessing and prediction pipeline.
- ⚡ Instant property price estimates.
- 📋 Session-based prediction history.
- 📥 Download prediction history as CSV.
- 🎨 Dark blue and purple interface with property images, icons, and animations.

## 🧰 Tech Stack

| Area | Tools |
|---|---|
| Programming | Python |
| Data manipulation | Pandas, NumPy |
| Visualization / EDA | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Models explored | Linear Regression, Random Forest Regressor |
| Web application | Streamlit |
| Model persistence | Joblib |

## 🔍 Machine Learning Workflow

1. Load and understand the dataset.
2. Perform exploratory data analysis (EDA).
3. Separate input features (`X`) and target (`y`).
4. Split data into training and testing sets.
5. Handle missing values.
6. Inspect and handle relevant outliers.
7. Encode categorical features.
8. Scale numerical features where required.
9. Train and compare regression models.
10. Evaluate using R², MAE, and RMSE.
11. Build and save the preprocessing-and-model pipeline.
12. Load the saved pipeline in Streamlit for interactive predictions.

## 📂 Project Structure

```text
Jaipur-House-Price-Prediction/
│
├── app.py
├── jaipur_house_price_model.pkl
├── Jaipur_House_Price_Prediction_500_Rows.csv
│
├── asset/
│   ├── apartment.png
│   ├── house.png
│   └── villa.png
│
├── screenshots/
│   ├── home-page.webp
│   ├── prediction-form-and-result.webp
│   └── prediction-history-and-footer.webp
│
└── README.md
```

*Adjust filenames or folders in this example if your actual repository structure is different.*

## ⚙️ Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
cd YOUR-REPOSITORY
```

### 2. Install dependencies

```bash
pip install streamlit pandas numpy scikit-learn joblib pillow
```

For EDA notebooks or scripts, also install:

```bash
pip install matplotlib seaborn
```

### 3. Run the application

```bash
python -m streamlit run app.py
```

Make sure `jaipur_house_price_model.pkl` and the `asset/` folder are in the locations expected by your application.

## 📈 Model Evaluation

The project uses regression evaluation metrics:

- **R² Score:** Measures how well the model explains variation in the target.
- **MAE:** Measures average absolute prediction error.
- **RMSE:** Penalizes larger prediction errors more heavily.

Add your verified test-set scores here if you want to publish them. Do not report training scores as test performance.

## 🎯 What I Learned

- Preparing tabular data for Machine Learning.
- Building preprocessing workflows with Scikit-learn.
- Comparing regression algorithms with appropriate metrics.
- Saving and reusing an ML pipeline with Joblib.
- Connecting a trained model to a Streamlit interface.
- Building an interactive application for model predictions.

## 🔮 Future Improvements

- Train and validate with reliable, real Jaipur property transaction data.
- Add stronger validation and model monitoring.
- Improve input validation and prediction explanations.
- Deploy the application to a cloud hosting platform.

## 👤 Author

**Yash Talreja**

If you find this project interesting, feel free to ⭐ the repository and share your feedback.

---

<div align="center">

**Built with 🧠 Machine Learning and ❤️ Python**

</div>
