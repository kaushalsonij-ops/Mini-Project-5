import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st 
from sklearn.cluster import KMeans
#title
st.set_page_config(page_title="KMeans Clustering",layout="centered")
#page styling
st.title("KMeans Clustering Project")
st.write("Hello I am Kaushal")

#data load
df = pd.read_csv("Students.csv")
#data preview
with st.expander("📉Data Preview"): 
 st.dataframe(df)

x = df[["Study_Hours","Attendance"]]

k = st.slider("Enter ur clusters",min_value=2,max_value=10,value=3,step=1)

model = KMeans(n_clusters=k, random_state=42,n_init=10)

df["Cluster"] = model.fit_predict(x)

st.subheader("Clustered Data")

centers = pd.DataFrame(model.cluster_centers_,columns=["Study_Hours","Attendance"])
st.dataframe(df)

st.subheader("Cluster Centers")
st.dataframe(centers)

st.subheader("Student Clusters")
fig,ax = plt.subplots(figsize=(6,3))
scatter = ax.scatter(df["Study_Hours"],df["Attendance"],c=df["Cluster"],cmap="viridis")
ax.scatter(model.cluster_centers_[:,0],model.cluster_centers_[:,1],c="red",marker="*",s=50,label="Centroids")
ax.set_title("K-Means Clustering")
ax.set_xlabel("Study Hours")
ax.set_ylabel("Attendance") 
ax.grid(True)
ax.legend()
st.pyplot(fig)
