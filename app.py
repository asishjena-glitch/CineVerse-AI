import streamlit as st
import pickle
import plotly.express as px
import pandas as pd

  
movies = pickle.load(open("models/movie_list.pkl","rb"))
similarity = pickle.load(open("models/similarity.pkl","rb"))

st.set_page_config(page_title="Movie Recommendation",layout="wide")

st.title("🎬 Content-Based Movie Recommendation Engine")

selected_movie = st.selectbox(
    "Search Your Favorite Movie",
    movies['title'].values
)

def recommend(movie):
    index = movies[movies['title']==movie].index[0]

    distances = similarity[index]

    movie_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x:x[1]
    )[1:6]

    names=[]
    scores=[]

    for i in movie_list:
        names.append(movies.iloc[i[0]].title)
        scores.append(round(i[1]*100,2))

    return names,scores

if st.button("Recommend Movies"):

    names,scores = recommend(selected_movie)

    st.subheader("Top 5 Recommended Movies")

    for i in range(5):
        st.write(f"⭐ {names[i]} ({scores[i]}%)")

    chart = pd.DataFrame({
        "Movie":names,
        "Similarity":scores
    })

    fig = px.bar(
        chart,
        x="Similarity",
        y="Movie",
        orientation="h",
        title="Top 5 Similar Movies"
    )

    st.plotly_chart(fig,use_container_width=True)