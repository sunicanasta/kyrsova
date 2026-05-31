import streamlit as st
import pandas as pd
import numpy as np
import os
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

# Налаштування сторінки Streamlit
st.set_page_config(page_title="Network Risk Classifier", page_icon="🛡️", layout="wide")

@st.cache_data
def load_and_preprocess_data(file_path):
    """
    Завантаження даних та попередня обробка.
    Використовується абсолютний шлях для надійності.
    """
    try:
        abs_path = os.path.abspath(file_path)
        df = pd.read_csv(abs_path)
        
        # Обробка порожніх значень
        df.fillna({'Port': 0, 'Bytes': 0, 'Duration': 0, 'Protocol': 'Unknown'}, inplace=True)
        df['Port'] = df['Port'].astype(int)
        
        return df
    except FileNotFoundError:
        st.error(f"Помилка: Файл не знайдено за шляхом: {abs_path}")
        return pd.DataFrame()
    except Exception as e:
        st.error(f"Помилка зчитування даних: {str(e)}")
        return pd.DataFrame()

def classify_risk(df):
    """
    Гібридний рушій класифікації: Експертні правила + DBSCAN для аномалій.
    """
    # Створюємо базову колонку
    df['Risk_Level'] = 'Safe'
    
    # 1. Етап: Детерміновані правила (Rule-based)
    # Середній ризик
    df.loc[df['Port'].isin([21, 22, 23, 3389]), 'Risk_Level'] = 'Medium'
    
    # Високий ризик (підозрілі порти або великий обсяг даних)
    df.loc[(df['Port'].isin([135, 139, 445])) | (df['Bytes'] > 1000000), 'Risk_Level'] = 'High'
    
    # Критичний ризик (відомі шкідливі порти)
    df.loc[df['Port'].isin([4444, 6667, 31337]), 'Risk_Level'] = 'Critical'
    
    # 2. Етап: Виявлення аномалій машинного навчання (DBSCAN)
    # Нормалізація даних для ML
    features = ['Port', 'Bytes', 'Duration']
    # Додаємо перевірку, чи існують ці колонки
    available_features = [f for f in features if f in df.columns]
    
    if len(available_features) > 0:
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(df[available_features])
        
        # Налаштування DBSCAN
        dbscan = DBSCAN(eps=1.5, min_samples=5)
        clusters = dbscan.fit_predict(scaled_data)
        
        # Будь-яка подія, класифікована як шум (-1), вважається аномалією
        # Якщо правило не задало Critical, підвищуємо рівень до High для аномалій
        df.loc[(clusters == -1) & (df['Risk_Level'] != 'Critical'), 'Risk_Level'] = 'High'
        
    return df

# --- Головна функція інтерфейсу ---
def main():
    st.title("🛡️ Автоматизована система класифікації мережевих подій")
    st.markdown("Система аналізує мережевий трафік, виявляє аномалії за допомогою ML та експертних правил.")

    # Сайдбар для завантаження файлу
    st.sidebar.header("Параметри системи")
    uploaded_file = st.sidebar.file_uploader("Завантажте CSV з логами трафіку", type="csv")

    # Для демонстрації, якщо файл не завантажено, можна створити синтетичний датасет
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        st.info("Будь ласка, завантажте CSV файл у боковій панелі. Використовується тестовий набір даних для демонстрації.")
        # Генерація синтетичних даних для демонстрації працездатності коду
        np.random.seed(42)
        demo_data = {
            'Source_IP': [f"192.168.1.{np.random.randint(1, 100)}" for _ in range(500)],
            'Port': np.random.choice([80, 443, 53, 22, 3389, 4444, 123], 500, p=[0.4, 0.3, 0.1, 0.05, 0.05, 0.05, 0.05]),
            'Bytes': np.abs(np.random.normal(5000, 15000, 500)),
            'Duration': np.abs(np.random.normal(10, 50, 500)),
            'Protocol': np.random.choice(['TCP', 'UDP', 'ICMP'], 500)
        }
        # Додаємо критичну аномалію
        demo_data['Port'][0] = 6667
        demo_data['Bytes'][0] = 50000000
        df = pd.DataFrame(demo_data)

    # Обробка та класифікація
    df.fillna({'Port': 0, 'Bytes': 0, 'Duration': 0}, inplace=True)
    df = classify_risk(df)

    # 1. Панель метрик (KPI)
    st.markdown("### Загальна статистика")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Всього подій", len(df))
    col2.metric("Безпечних (Safe)", len(df[df['Risk_Level'] == 'Safe']))
    col3.metric("Загроз (High/Critical)", len(df[df['Risk_Level'].isin(['High', 'Critical'])]))
    
    percent_anomalies = round(len(df[df['Risk_Level'].isin(['High', 'Critical'])]) / len(df) * 100, 2)
    col4.metric("% Аномалій", f"{percent_anomalies}%")

    st.divider()

    # 2. Графіки (Візуалізація)
    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        st.markdown("#### Розподіл подій за рівнем ризику")
        risk_counts = df['Risk_Level'].value_counts().reset_index()
        risk_counts.columns = ['Risk_Level', 'Count']
        
        # Кольорова палітра відповідно до ризиків
        color_map = {'Safe': 'green', 'Low': 'blue', 'Medium': 'yellow', 'High': 'orange', 'Critical': 'red'}
        
        fig = px.pie(risk_counts, values='Count', names='Risk_Level', 
                     color='Risk_Level', color_discrete_map=color_map, hole=0.4)
        st.plotly_chart(fig, use_container_width=True)

    with col_chart2:
        st.markdown("#### Теплова карта активності за портами")
        fig, ax = plt.subplots(figsize=(8, 5))
        # Створюємо зведену таблицю для heatmap
        top_ports = df['Port'].value_counts().nlargest(10).index
        filtered_df = df[df['Port'].isin(top_ports)]
        pivot_df = pd.crosstab(filtered_df['Port'], filtered_df['Risk_Level'])
        
        sns.heatmap(pivot_df, cmap="YlOrRd", annot=True, fmt="d", linewidths=.5, ax=ax)
        ax.set_ylabel("Порт призначення")
        ax.set_xlabel("Рівень ризику")
        st.pyplot(fig)

    st.divider()

    # 3. Детальний звіт та таблиця даних
    st.markdown("### Детальний звіт мережевих подій")
    
    # Фільтрація в інтерфейсі
    report_mode = st.radio("Режим відображення логів:", 
                           ('Всі події', 'Тільки підозрілі (Medium, High, Critical)', 'Тільки критичні інциденти'))
    
    display_df = df.copy()
    if report_mode == 'Тільки підозрілі (Medium, High, Critical)':
        display_df = display_df[display_df['Risk_Level'].isin(['Medium', 'High', 'Critical'])]
    elif report_mode == 'Тільки критичні інциденти':
        display_df = display_df[display_df['Risk_Level'] == 'Critical']
        
    st.dataframe(display_df, use_container_width=True, height=300)

    # Кнопка для завантаження результатів
    csv = display_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Завантажити звіт як CSV",
        data=csv,
        file_name='network_risk_report.csv',
        mime='text/csv',
    )

if __name__ == '__main__':
    main()