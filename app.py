
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix
import io

st.set_page_config(page_title="Personal Loan Prediction Dashboard", layout="wide")

st.title("🏦 Universal Bank - Personal Loan Prediction Dashboard")

# Upload CSV file
uploaded_file = st.file_uploader("Upload Universal Bank Dataset (CSV format)", type=["csv"])
if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.success("✅ File Uploaded Successfully!")
    st.dataframe(data.head())

    # Clean column names
    data.columns = data.columns.str.replace(" ", "_")

    # Split features and target
    X = data.drop(columns=['Personal_Loan', 'ID'], errors='ignore')
    y = data['Personal_Loan']

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    # Sidebar options
    st.sidebar.header("Navigation")
    page = st.sidebar.radio("Choose a section:", ["📊 Insights Dashboard", "🤖 Model Comparison", "📂 Upload & Predict"])

    if page == "📊 Insights Dashboard":
        st.subheader("Customer Insights Dashboard")
        fig, axes = plt.subplots(3, 2, figsize=(12, 10))
        sns.histplot(data['Age'], kde=True, ax=axes[0,0]).set_title("Age Distribution")
        sns.boxplot(x=data['Personal_Loan'], y=data['Income'], ax=axes[0,1]).set_title("Income vs Loan")
        sns.countplot(x=data['Family'], hue=data['Personal_Loan'], ax=axes[1,0]).set_title("Family vs Loan")
        sns.countplot(x=data['Education'], hue=data['Personal_Loan'], ax=axes[1,1]).set_title("Education vs Loan")
        sns.boxplot(x=data['Personal_Loan'], y=data['CCAvg'], ax=axes[2,0]).set_title("CCAvg vs Loan")
        sns.countplot(x=data['Online'], hue=data['Personal_Loan'], ax=axes[2,1]).set_title("Online vs Loan")
        plt.tight_layout()
        st.pyplot(fig)

    elif page == "🤖 Model Comparison":
        st.subheader("Model Performance Comparison")
        models = {
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Random Forest": RandomForestClassifier(random_state=42),
            "Gradient Boosted Tree": GradientBoostingClassifier(random_state=42)
        }

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        results = []

        for name, model in models.items():
            model.fit(X_train, y_train)
            y_pred_train = model.predict(X_train)
            y_pred_test = model.predict(X_test)
            cv_acc = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy').mean()

            results.append({
                "Algorithm": name,
                "Train Accuracy": accuracy_score(y_train, y_pred_train),
                "Test Accuracy": accuracy_score(y_test, y_pred_test),
                "Precision": precision_score(y_test, y_pred_test),
                "Recall": recall_score(y_test, y_pred_test),
                "F1 Score": f1_score(y_test, y_pred_test),
                "AUC": roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
            })

        results_df = pd.DataFrame(results)
        st.dataframe(results_df)

        # ROC Curve Plot
        st.subheader("ROC Curve Comparison")
        fig, ax = plt.subplots(figsize=(7, 5))
        for name, model in models.items():
            y_pred_prob = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
            ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, y_pred_prob):.2f})")
        ax.plot([0, 1], [0, 1], 'k--')
        ax.legend()
        ax.set_title("ROC Curves for All Models")
        st.pyplot(fig)

        # Confusion Matrices
        st.subheader("Confusion Matrices")
        for name, model in models.items():
            st.write(f"### {name}")
            for dataset_name, (X_split, y_split) in [("Train", (X_train, y_train)), ("Test", (X_test, y_test))]:
                cm = confusion_matrix(y_split, model.predict(X_split))
                fig, ax = plt.subplots()
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
                ax.set_title(f"{name} - {dataset_name} Confusion Matrix")
                st.pyplot(fig)

        # Feature Importance
        st.subheader("Feature Importance for All Models")
        for name, model in models.items():
            if hasattr(model, "feature_importances_"):
                importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
                fig, ax = plt.subplots()
                sns.barplot(x=importance, y=importance.index, ax=ax)
                ax.set_title(f"Feature Importance - {name}")
                st.pyplot(fig)

    elif page == "📂 Upload & Predict":
        st.subheader("Upload New Dataset for Prediction")
        uploaded_new = st.file_uploader("Upload New Data (same structure as training data)", type=["csv"], key="new_data")
        if uploaded_new is not None:
            new_data = pd.read_csv(uploaded_new)
            new_data.columns = new_data.columns.str.replace(" ", "_")

            model = RandomForestClassifier(random_state=42)
            model.fit(X, y)
            new_data["Predicted_Personal_Loan"] = model.predict(new_data.drop(columns=['ID'], errors='ignore'))

            st.dataframe(new_data.head())
            csv = new_data.to_csv(index=False).encode('utf-8')
            st.download_button("Download Predictions CSV", csv, "predicted_loans.csv", "text/csv")
