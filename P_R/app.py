import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Product Recommendation System",
    page_icon="🛍",
    layout="wide"
)

st.title("🛍 Product Recommendation System")

# Load Dataset
df = pd.read_csv("products.csv")

# Combine features
df["Features"] = (
    df["Category"] + " " +
    df["Brand"] + " " +
    df["Rating"].astype(str)
)

# Vectorization
cv = CountVectorizer()
matrix = cv.fit_transform(df["Features"])

# Cosine Similarity
similarity = cosine_similarity(matrix)

# Sidebar
product = st.sidebar.selectbox(
    "Select a Product",
    df["Product_Name"]
)

# Display Selected Product
selected_index = df[df["Product_Name"] == product].index[0]

st.header("Selected Product")

col1, col2 = st.columns(2)

with col1:
    st.write("### Product Name")
    st.success(df.loc[selected_index, "Product_Name"])

    st.write("### Category")
    st.info(df.loc[selected_index, "Category"])

    st.write("### Brand")
    st.info(df.loc[selected_index, "Brand"])

with col2:
    st.metric("Price", f"₹{df.loc[selected_index, 'Price']}")
    st.metric("Rating", df.loc[selected_index, "Rating"])
    st.metric("Reviews", df.loc[selected_index, "Reviews"])

st.divider()

# Recommendation
scores = list(enumerate(similarity[selected_index]))
scores = sorted(scores, key=lambda x: x[1], reverse=True)

st.header("Recommended Products")

recommendations = []

for i in scores[1:6]:
    recommendations.append(df.iloc[i[0]])

rec_df = pd.DataFrame(recommendations)

st.dataframe(
    rec_df[
        [
            "Product_Name",
            "Category",
            "Brand",
            "Price",
            "Rating",
            "Reviews",
        ]
    ],
    use_container_width=True,
)

st.divider()

# Top Rated
st.subheader("⭐ Top Rated Products")

top = df.sort_values("Rating", ascending=False).head(5)

st.table(
    top[
        [
            "Product_Name",
            "Rating",
            "Price",
        ]
    ]
)

st.divider()

# Budget Products

st.subheader("💰 Budget Friendly Products")

budget = df[df["Price"] < 3000]

st.dataframe(
    budget[
        [
            "Product_Name",
            "Price",
            "Rating",
        ]
    ],
    use_container_width=True,
)

st.divider()

# Electronics

st.subheader("📱 Electronics")

electronics = df[df["Category"] == "Electronics"]

st.dataframe(
    electronics[
        [
            "Product_Name",
            "Brand",
            "Price",
            "Rating",
        ]
    ],
    use_container_width=True,
)