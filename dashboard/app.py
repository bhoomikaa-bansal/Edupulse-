import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="EduPulse Dashboard", page_icon="🎓", layout="wide")

# Custom CSS for the warm pinkish/beige theme
st.markdown("""
    <style>
    .stApp {
        background-color: #fff8f0;
    }
    h1, h2, h3 {
        color: #8c5e58;
    }
    .metric-card {
        background-color: #fae1dd;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_data
def load_dummy_data():
    return pd.DataFrame({
        'Student ID': [101, 102, 103, 104, 105],
        'Module': ['AAA', 'BBB', 'AAA', 'CCC', 'BBB'],
        'Risk Score': [0.85, 0.45, 0.92, 0.15, 0.30],
        'Risk Level': ['High', 'Medium', 'High', 'Low', 'Low'],
        'Last Login': ['2 days ago', '5 days ago', '10 days ago', '1 day ago', '2 days ago'],
        'Assessments Missed': [2, 0, 3, 0, 0]
    })

df = load_dummy_data()

st.sidebar.title("🎓 EduPulse Navigation")
page = st.sidebar.radio("Go to", ["Overview", "Student Risk Table", "Student Profile View", "Model Performance", "Module Analytics"])

if page == "Overview":
    st.title("🎓 EduPulse Overview")
    st.markdown("Real-time monitoring of at-risk students based on LMS behavioral analytics.")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Students Monitored", "32,593")
    col2.metric("Flagged High-Risk (This Week)", "4.2%", "+1.1%")
    col3.metric("Average Engagement Score", "78/100", "-5")
    
    st.subheader("Dropout Risk Trend (Week 1-10)")
    chart_data = pd.DataFrame(np.random.randn(10, 2) * 5 + [50, 20], columns=['At Risk', 'Withdrawn'])
    st.line_chart(chart_data, color=["#d4a373", "#e5989b"])

elif page == "Student Risk Table":
    st.title("📋 Student Risk Table")
    st.dataframe(df.style.
                 map(
        lambda x: "background-color: #e5989b; color: white;" if x == 'High' else ("background-color: #ffb4a2; color: black;" if x == 'Medium' else "background-color: #e3d5ca; color: black;"), 
        subset=['Risk Level']
    ), use_container_width=True)

elif page == "Student Profile View":
    st.title("👤 Student Profile View")
    student_id = st.selectbox("Select Student", df['Student ID'])
    st.subheader(f"Analyzing Student: {student_id}")
    
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Weekly Engagement Chart (Clicks)**")
        st.area_chart(np.random.randn(8).cumsum() + 20, color="#d4a373")
    with col2:
        st.write("**Assessment Score Progression**")
        st.bar_chart(np.random.randint(40, 100, size=5), color="#e5989b")
    
    st.subheader("💡 Intervention Recommendation")
    st.info("This student's engagement trajectory is declining and they missed 2 recent assessments. **Recommended Action:** Schedule a check-in meeting immediately.")

elif page == "Model Performance":
    st.title("⚙️ Model Performance (XGBoost)")
    st.write("Evaluation metrics based on test dataset.")
    st.json({"ROC-AUC": 0.87, "Precision": 0.82, "Recall": 0.85, "F1-Score": 0.83})
    
    st.subheader("Week-by-week Predictive Accuracy")
    acc_data = pd.DataFrame({'Accuracy': [0.55, 0.62, 0.78, 0.84, 0.86, 0.87]}, index=['W1', 'W2', 'W3', 'W4', 'W5', 'W6'])
    st.line_chart(acc_data, color="#d4a373")

elif page == "Module Analytics":
    st.title("📊 Module Analytics")
    st.write("Compare at-risk rates across different course modules.")
    module_data = pd.DataFrame({'High Risk %': [12, 8, 15, 5]}, index=['AAA', 'BBB', 'CCC', 'DDD'])
    st.bar_chart(module_data, color="#e5989b")

