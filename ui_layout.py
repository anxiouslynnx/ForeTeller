import streamlit as st

def inject_custom_css():
    st.markdown("""
    <style>
        :root { --accent: #4f8ef7; --surface: #111318; --card: #161a22; --text: #e8eaf0; }
        .main { background-color: #0a0c10; color: var(--text); }
        .stButton>button { background: linear-gradient(135deg, #4f8ef7, #7c5ff5); color: white; border: none; border-radius: 8px; }
        .metric-card { background: var(--card); border: 1px solid #1e2330; padding: 20px; border-radius: 12px; text-align: center; }
        .metric-val { font-size: 24px; font-weight: 800; color: var(--accent); }
    </style>
    """, unsafe_allow_html=True)

def header_component():
    st.markdown("""
    <div style="display:flex; align-items:center; gap:10px; margin-bottom:20px;">
        <div style="width:12px; height:12px; border-radius:50%; background:cyan;"></div>
        <h1 style="margin:0; font-size:24px;">ForeTelling</h1>
        <span style="background:#1a2040; color:#4f8ef7; font-size:10px; padding:2px 8px; border-radius:10px;">ML PLATFORM v2.0</span>
    </div>
    """, unsafe_allow_html=True)