import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MultiLabelBinarizer

st.set_page_config(page_title="Campus Buddy Finder", page_icon="🎓")

st.title("🎓 Campus Buddy Finder")

# ------------------ Sample Data ------------------
data = [
    {"name": "Ravi", "skills": ["Python", "ML"], "interests": ["AI", "Hackathon"]},
    {"name": "Sneha", "skills": ["React", "UI"], "interests": ["Design", "Hackathon"]},
    {"name": "Kiran", "skills": ["Java", "Backend"], "interests": ["Coding", "AI"]},
    {"name": "Anjali", "skills": ["Python", "Data Science"], "interests": ["AI", "Research"]},
]

df = pd.DataFrame(data)

# ------------------ User Input ------------------
name = st.text_input("Enter your name")

skills = st.multiselect(
    "Select your skills",
    ["Python", "ML", "React", "UI", "Java", "Backend", "Data Science"]
)

interests = st.multiselect(
    "Select your interests",
    ["AI", "Hackathon", "Design", "Coding", "Research"]
)

# ------------------ Button ------------------
if st.button("Find My Buddy"):

    if not name or not skills or not interests:
        st.warning("⚠️ Please fill all fields")
    else:
        user = pd.DataFrame([{
            "name": name,
            "skills": skills,
            "interests": interests
        }])

        combined = pd.concat([df, user], ignore_index=True)

        # ------------------ Vectorization ------------------
        mlb = MultiLabelBinarizer()
        skill_matrix = mlb.fit_transform(combined['skills'])
        interest_matrix = mlb.fit_transform(combined['interests'])

        final_matrix = np.hstack((skill_matrix, interest_matrix))

        # ------------------ Similarity ------------------
        similarity = cosine_similarity(final_matrix)

        user_scores = similarity[-1][:-1]

        df['score'] = user_scores * 100
        top_matches = df.sort_values(by="score", ascending=False).head(3)

        # ------------------ Output ------------------
        st.subheader("🤝 Top Matches for You")

        for _, row in top_matches.iterrows():
            st.markdown(f"### 👤 {row['name']}")
            st.progress(int(row['score']))
            st.success(f"Match Score: {row['score']:.2f}%")