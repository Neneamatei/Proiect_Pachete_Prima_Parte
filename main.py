import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.cluster import KMeans

import statsmodels.api as sm



# CONFIGURARE PAGINĂ
st.set_page_config(
    page_title="Analiza sănătății somnului",
    layout="wide"
)

st.title("Analiza sănătății somnului și a stilului de viață")
st.write(
    """
    Această aplicație analizează relația dintre stilul de viață, nivelul de stres,
    activitatea fizică și sănătatea somnului.
    """
)



# 1. ÎNCĂRCARE DATE
st.header("1. Încărcarea setului de date")

df = pd.read_csv("Sleep_health_and_lifestyle_dataset.csv")

st.subheader("Primele rânduri din dataset")
st.dataframe(df.head())

st.subheader("Dimensiunea datasetului")
st.write(f"Datasetul conține {df.shape[0]} rânduri și {df.shape[1]} coloane.")



# 2. EXPLORARE DATE
st.header("2. Explorarea datelor")

st.subheader("Tipuri de date")
st.write(df.dtypes)

st.subheader("Statistici descriptive")
st.dataframe(df.describe())

st.subheader("Valori lipsă inițiale")
st.dataframe(df.isnull().sum())



# 3. TRATAREA VALORILOR LIPSĂ
st.header("3. Tratarea valorilor lipsă")

df["Sleep Disorder"] = df["Sleep Disorder"].fillna("No Disorder")

st.write(
    """
    Valorile lipsă din coloana Sleep Disorder au fost înlocuite cu valoarea
    „No Disorder”, deoarece lipsa unei tulburări indicate poate fi interpretată
    ca absența unei tulburări de somn.
    """
)

st.subheader("Valori lipsă după prelucrare")
st.dataframe(df.isnull().sum())


# 4. PRELUCRAREA TENSIUNII ARTERIALE
st.header("4. Prelucrarea variabilei Blood Pressure")

df[["Systolic", "Diastolic"]] = df["Blood Pressure"].str.split("/", expand=True)
df["Systolic"] = df["Systolic"].astype(int)
df["Diastolic"] = df["Diastolic"].astype(int)

df = df.drop(columns=["Blood Pressure"])

st.write(
    """
    Coloana Blood Pressure a fost separată în două variabile numerice:
    Systolic și Diastolic.
    """
)

st.dataframe(df.head())



# 5. TRATAREA VALORILOR EXTREME
st.header("5. Identificarea valorilor extreme")

numeric_cols = [
    "Age",
    "Sleep Duration",
    "Quality of Sleep",
    "Physical Activity Level",
    "Stress Level",
    "Heart Rate",
    "Daily Steps",
    "Systolic",
    "Diastolic"
]

outlier_summary = []

for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = df[(df[col] < lower_limit) | (df[col] > upper_limit)]

    outlier_summary.append({
        "Variabilă": col,
        "Limită inferioară": lower_limit,
        "Limită superioară": upper_limit,
        "Număr valori extreme": len(outliers)
    })

outlier_df = pd.DataFrame(outlier_summary)

st.dataframe(outlier_df)

st.write(
    """
    Valorile extreme au fost identificate folosind metoda IQR.
    Acestea nu au fost eliminate automat, deoarece în context medical pot reprezenta
    cazuri reale importante.
    """
)



# 6. CODIFICAREA VARIABILELOR CATEGORIALE
st.header("6. Codificarea variabilelor categoriale")

df_encoded = df.copy()

categorical_cols = [
    "Gender",
    "Occupation",
    "BMI Category",
    "Sleep Disorder"
]

label_encoders = {}

for col in categorical_cols:
    encoder = LabelEncoder()
    df_encoded[col] = encoder.fit_transform(df_encoded[col])
    label_encoders[col] = encoder

st.write(
    """
    Variabilele categoriale au fost transformate în valori numerice prin Label Encoding,
    pentru a putea fi utilizate în modele de machine learning.
    """
)

st.dataframe(df_encoded.head())



# 7. SCALAREA VARIABILELOR NUMERICE
st.header("7. Scalarea variabilelor numerice")

df_scaled = df_encoded.copy()

scaler = StandardScaler()
df_scaled[numeric_cols] = scaler.fit_transform(df_scaled[numeric_cols])

st.write(
    """
    Variabilele numerice au fost standardizate cu StandardScaler,
    astfel încât media să fie 0 și abaterea standard 1.
    """
)

st.dataframe(df_scaled.head())



# 8. GRUPĂRI ȘI AGREGĂRI PANDAS
st.header("8. Prelucrări statistice, grupări și agregări în pandas")

st.subheader("Durata și calitatea medie a somnului pe gen")
gender_group = df.groupby("Gender")[["Sleep Duration", "Quality of Sleep"]].mean()
st.dataframe(gender_group)

st.subheader("Nivelul mediu de stres pe ocupație")
occupation_group = df.groupby("Occupation")[["Stress Level"]].mean().sort_values(
    by="Stress Level",
    ascending=False
)
st.dataframe(occupation_group)

st.subheader("Indicatori agregați pe categoria BMI")
bmi_group = df.groupby("BMI Category").agg({
    "Sleep Duration": "mean",
    "Quality of Sleep": "mean",
    "Stress Level": "mean",
    "Heart Rate": "mean",
    "Daily Steps": "mean"
})
st.dataframe(bmi_group)



# 9. REPREZENTĂRI GRAFICE
st.header("9. Reprezentări grafice")

st.subheader("Distribuția duratei somnului")

fig1, ax1 = plt.subplots()
ax1.hist(df["Sleep Duration"], bins=10)
ax1.set_xlabel("Durata somnului")
ax1.set_ylabel("Frecvență")
ax1.set_title("Distribuția duratei somnului")
st.pyplot(fig1)

st.subheader("Relația dintre stres și calitatea somnului")

fig2, ax2 = plt.subplots()
ax2.scatter(df["Stress Level"], df["Quality of Sleep"])
ax2.set_xlabel("Nivel de stres")
ax2.set_ylabel("Calitatea somnului")
ax2.set_title("Stres vs Calitatea somnului")
st.pyplot(fig2)

st.subheader("Distribuția tulburărilor de somn")

fig3, ax3 = plt.subplots()
df["Sleep Disorder"].value_counts().plot(kind="bar", ax=ax3)
ax3.set_xlabel("Tip tulburare")
ax3.set_ylabel("Număr persoane")
ax3.set_title("Distribuția tulburărilor de somn")
st.pyplot(fig3)



# 10. CLUSTERIZARE KMEANS
st.header("10. Clusterizare cu KMeans")

cluster_cols = [
    "Sleep Duration",
    "Quality of Sleep",
    "Physical Activity Level",
    "Stress Level",
    "Heart Rate",
    "Daily Steps"
]

X_cluster = df_scaled[cluster_cols]

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_cluster)

st.subheader("Numărul de persoane pe fiecare cluster")
st.dataframe(df["Cluster"].value_counts())

st.subheader("Media indicatorilor pe cluster")
cluster_summary = df.groupby("Cluster")[cluster_cols].mean()
st.dataframe(cluster_summary)

fig4, ax4 = plt.subplots()
ax4.scatter(df["Stress Level"], df["Quality of Sleep"], c=df["Cluster"])
ax4.set_xlabel("Nivel de stres")
ax4.set_ylabel("Calitatea somnului")
ax4.set_title("Clusterizare după stres și calitatea somnului")
st.pyplot(fig4)



# 11. REGRESIE LOGISTICĂ
st.header("11. Regresie logistică pentru predicția tulburărilor de somn")

X = df_encoded[
    [
        "Age",
        "Sleep Duration",
        "Quality of Sleep",
        "Physical Activity Level",
        "Stress Level",
        "Heart Rate",
        "Daily Steps",
        "Systolic",
        "Diastolic",
        "Gender",
        "Occupation",
        "BMI Category"
    ]
]

y = df_encoded["Sleep Disorder"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)

y_pred = log_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

st.write(f"Acuratețea modelului este: **{accuracy:.2f}**")

st.subheader("Matrice de confuzie")
st.dataframe(pd.DataFrame(confusion_matrix(y_test, y_pred)))

st.subheader("Raport de clasificare")
report = classification_report(y_test, y_pred, output_dict=True)
st.dataframe(pd.DataFrame(report).transpose())



# 12. REGRESIE MULTIPLĂ STATSMODELS
st.header("12. Regresie multiplă cu statsmodels")

X_reg = df_encoded[
    [
        "Age",
        "Sleep Duration",
        "Physical Activity Level",
        "Stress Level",
        "Heart Rate",
        "Daily Steps",
        "Systolic",
        "Diastolic"
    ]
]

y_reg = df_encoded["Quality of Sleep"]

X_reg = sm.add_constant(X_reg)

reg_model = sm.OLS(y_reg, X_reg).fit()

st.subheader("Rezultatele regresiei multiple")
st.text(reg_model.summary())



# 13. DESCĂRCARE DATE PRELUCRATE
st.header("13. Exportul datelor prelucrate")

csv = df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Descarcă datasetul prelucrat",
    data=csv,
    file_name="Sleep_health_prelucrat.csv",
    mime="text/csv"
)