import streamlit as st
import pandas as pd
from ui_layout import inject_custom_css, header_component
from preprocessing import clean_and_prepare_data
from ml_engine import train_and_evaluate

inject_custom_css()
header_component()

# Sidebar for Upload
st.sidebar.title("① Data Intake")
uploaded_file = st.sidebar.file_uploader("Upload Business Dataset (CSV)", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.subheader("📋 Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)
    
    target_col = st.sidebar.selectbox("Select Target Variable (Y)", df.columns)
    
    if st.sidebar.button("Run Predictive Pipeline"):
        st.divider()
        
        # 1. Preprocessing
        with st.spinner("Preprocessing data..."):
            X_train, X_test, y_train, y_test, scaler, feat_cols = clean_and_prepare_data(df, target_col)
            st.success("Data Preprocessing Complete: Cleaned, Encoded, and Scaled.")

        # 2. Training
        with st.spinner("Training KNN, SVM, and ANN models..."):
            results = train_and_evaluate(X_train, X_test, y_train, y_test)
            
        # 3. Results Display
        st.subheader("Model Performance Comparison")
        cols = st.columns(3)
        
        for i, name in enumerate(results.keys()):
            res = results[name]
            with cols[i]:
                st.markdown(f"""
                <div class="metric-card">
                    <div style="color:#6b7488; font-size:12px;">{name} ACCURACY</div>
                    <div class="metric-val">{res['accuracy']:.2%}</div>
                    <div style="font-size:11px; margin-top:5px;">F1-Score: {res['f1']:.3f}</div>
                </div>
                """, unsafe_allow_html=True)

        # 4. Leaderboard Table
        comparison_df = pd.DataFrame({
            "Model": results.keys(),
            "Accuracy": [r['accuracy'] for r in results.values()],
            "Precision": [r['precision'] for r in results.values()],
            "Recall": [r['recall'] for r in results.values()],
            "F1-Score": [r['f1'] for r in results.values()],
            "Time (s)": [r['time'] for r in results.values()]
        })
        st.table(comparison_df.set_index("Model"))
        # 5. Confusion Matrix Visualization
        st.subheader("Confusion Matrices")
        st.caption("How many predictions were right vs. wrong?")
        cm_cols = st.columns(3)
        
        for i, name in enumerate(results.keys()):
            with cm_cols[i]:
                cm = results[name]['cm']
                # Create a nice labeled dataframe for the matrix
                cm_df = pd.DataFrame(
                    cm, 
                    index=['Actual: No', 'Actual: Yes'],
                    columns=['Pred: No', 'Pred: Yes']
                )
                st.markdown(f"**{name}**")
                st.table(cm_df)
                
                # Insight text
                tn, fp, fn, tp = cm.ravel()
                st.markdown(f"""
                <div style="font-size:15px; color:#6b7488;">
                    ✅ Correct: {tn+tp}<br>
                    ❌ Errors: {fp+fn}
                </div>
                """, unsafe_allow_html=True)
else:
    st.info("Please upload a CSV file in the sidebar to begin the Business Intelligence process.")