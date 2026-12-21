
import streamlit as st

st.set_page_config(
    page_title="AUTICARE",
    page_icon="💙",
    layout="wide"
)

st.title("💙 AUTICARE")
st.subheader("AI-Assisted Autism Screening and Personalized Support System")

st.info(
    "AUTICARE is an educational support prototype. "
    "It does not diagnose autism or replace professional evaluation."
)

st.markdown("---")

st.header("Welcome to AUTICARE")

st.write(
    "AUTICARE aims to provide age-specific screening questionnaires, "
    "personalized educational support suggestions, daily routine planning, "
    "and progress tracking."
)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 👶 Children")
    st.write("Age-specific questionnaire and support.")

with col2:
    st.markdown("### 🧑 Teenagers")
    st.write("Support for adolescent needs and preferences.")

with col3:
    st.markdown("### 🧑 Adults")
    st.write("Personalized guidance and daily support.")

st.markdown("---")
st.caption("AUTICARE | College Project")
