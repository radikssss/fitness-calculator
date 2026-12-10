"""Фитнес-калькулятор: очистка данных, обучение и интерфейс в одном файле.

Запуск: python -m streamlit run app.py
Рядом с этим файлом должен находиться sport_data.csv.
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# Датасет ищется рядом с кодом независимо от текущей папки терминала.
DATA_PATH = Path(__file__).resolve().with_name("sport_data.csv")

# Настройка страницы
st.set_page_config(
    page_title="Фитнес Калькулятор",
    page_icon="💪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Минималистичный CSS с улучшениями
st.markdown("""
<style>
    .main {
        background-color: #0f1116;
        color: #ffffff;
    }
    .sidebar .sidebar-content {
        background-color: #1a1d23;
    }
    .stButton>button {
        background-color: #ff4b4b;
        color: #ffffff;
        border: none;
        padding: 12px 24px;
        border-radius: 6px;
        font-weight: 600;
        width: 100%;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #ff6b6b;
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(255, 75, 75, 0.3);
    }
    /* Убираем все фоны */
    div[data-testid="stMetric"], 
    div[data-testid="metric-container"],
    .stMetric {
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
    }
    /* Чистые заголовки */
    h1, h2, h3 {
        color: #ffffff;
        font-weight: 600;
        margin-bottom: 1rem;
    }
    /* Чистые разделители */
    hr {
        margin: 2rem 0;
        border: none;
        height: 1px;
        background-color: #333;
    }
    /* Прозрачные контейнеры */
    .stPlotlyChart, .stDataFrame {
        background: transparent !important;
    }
    /* Стили для тултипов */
    .tooltip-icon {
        display: inline-block;
        margin-left: 5px;
        width: 16px;
        height: 16px;
        background-color: #4ecdc4;
        color: white;
        border-radius: 50%;
        text-align: center;
        font-size: 12px;
        font-weight: bold;
        cursor: help;
        vertical-align: middle;
        line-height: 16px;
    }
    .tooltip-container {
        position: relative;
        display: inline-block;
    }
    .tooltip-text {
        visibility: hidden;
        width: 250px;
        background-color: #2a2d35;
        color: #fff;
        text-align: left;
        border-radius: 6px;
        padding: 10px;
        position: absolute;
        z-index: 1;
        bottom: 125%;
        left: 50%;
        margin-left: -125px;
        opacity: 0;
        transition: opacity 0.3s;
        font-size: 12px;
        line-height: 1.4;
        border: 1px solid #444;
        box-shadow: 0 2px 10px rgba(0,0,0,0.3);
    }
    .tooltip-container:hover .tooltip-text {
        visibility: visible;
        opacity: 1;
    }
    /* Стили для вкладок */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
        background-color: #1a1d23;
        padding: 4px;
        border-radius: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #2a2d35;
        border-radius: 6px;
        padding: 10px 20px;
        color: #ffffff;
    }
    .stTabs [aria-selected="true"] {
        background-color: #ff4b4b;
    }
    /* Стили для карточек */
    .result-card {
        border-radius: 12px;
        padding: 25px;
        margin: 15px 0;
        border: none;
        transition: all 0.3s ease;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        position: relative;
        overflow: hidden;
        min-height: 220px;
        height: 100%;
    }

    /* Основная карточка - светлый градиент */
    .main-card {
        background: linear-gradient(135deg, #2a2d35 0%, #3a3f4a 50%, #2a2d35 100%);
        border: 2px solid #ff4b4b;
        box-shadow: 0 4px 20px rgba(255, 75, 75, 0.3);
    }

    /* Карточки сравнения - темные с цветными акцентами */
    .comparison-card {
        background: linear-gradient(135deg, #1a1d23 0%, #2a2d35 50%, #1a1d23 100%);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }

    /* Градиенты для разных типов тренировок */
    .yoga-card {
        border-left: 4px solid #a78bfa;
    }
    .yoga-card:hover {
        border-color: #a78bfa;
        box-shadow: 0 6px 12px rgba(167, 139, 250, 0.2);
    }

    .strength-card {
        border-left: 4px solid #f472b6;
    }
    .strength-card:hover {
        border-color: #f472b6;
        box-shadow: 0 6px 12px rgba(244, 114, 182, 0.2);
    }

    .cardio-card {
        border-left: 4px solid #60a5fa;
    }
    .cardio-card:hover {
        border-color: #60a5fa;
        box-shadow: 0 6px 12px rgba(96, 165, 250, 0.2);
    }

    .hiit-card {
        border-left: 4px solid #fbbf24;
    }
    .hiit-card:hover {
        border-color: #fbbf24;
        box-shadow: 0 6px 12px rgba(251, 191, 36, 0.2);
    }

    .comparison-card:hover {
        transform: translateY(-5px);
    }

    .workout-name {
        font-size: 1.3em;
        font-weight: bold;
        margin-bottom: 15px;
        color: #ffffff;
        text-shadow: 0 1px 2px rgba(0,0,0,0.5);
    }

    .calories-value {
        font-size: 2.4em;
        font-weight: bold;
        margin: 20px 0;
        color: #ffffff;
        text-shadow: 0 2px 4px rgba(0,0,0,0.5);
    }

    /* Цвета калорий для разных тренировок */
    .main-calories { 
        color: #ff4b4b; 
        text-shadow: 0 2px 4px rgba(255, 75, 75, 0.3);
    }
    .yoga-calories { 
        color: #a78bfa; 
        text-shadow: 0 2px 4px rgba(167, 139, 250, 0.3);
    }
    .strength-calories { 
        color: #f472b6; 
        text-shadow: 0 2px 4px rgba(244, 114, 182, 0.3);
    }
    .cardio-calories { 
        color: #60a5fa; 
        text-shadow: 0 2px 4px rgba(96, 165, 250, 0.3);
    }
    .hiit-calories { 
        color: #fbbf24; 
        text-shadow: 0 2px 4px rgba(251, 191, 36, 0.3);
    }

    .card-text {
        color: #e2e8f0;
        font-size: 0.95em;
        margin: 8px 0;
        text-shadow: 0 1px 1px rgba(0,0,0,0.3);
    }

    .calories-diff {
        font-size: 0.9em;
        padding: 6px 12px;
        border-radius: 20px;
        display: inline-block;
        margin-top: 12px;
        font-weight: 600;
        text-shadow: 0 1px 1px rgba(0,0,0,0.3);
    }

    .diff-positive {
        background: rgba(78, 205, 196, 0.3);
        color: #ffffff;
        border: 1px solid rgba(78, 205, 196, 0.5);
    }

    .diff-negative {
        background: rgba(255, 107, 107, 0.3);
        color: #ffffff;
        border: 1px solid rgba(255, 107, 107, 0.5);
    }

    /* Стили для рекомендаций */
    .recommendation-box {
        background: rgba(255, 255, 255, 0.1);
        border-left: 4px solid #4ecdc4;
        padding: 15px;
        border-radius: 8px;
        margin: 15px 0;
        border: 1px solid rgba(78, 205, 196, 0.3);
    }

    .recommendation-title {
        color: #4ecdc4;
        font-weight: 600;
        margin-bottom: 8px;
        text-shadow: 0 1px 1px rgba(0,0,0,0.3);
    }

    .exercise-item {
        color: #e2e8f0;
        margin: 5px 0;
        padding-left: 15px;
        position: relative;
        text-shadow: 0 1px 1px rgba(0,0,0,0.3);
    }

    .exercise-item:before {
        content: "•";
        color: #4ecdc4;
        position: absolute;
        left: 0;
    }

    .workout-link {
    color: #ff4b4b !important;
    text-decoration: none;
    font-weight: 600;
    display: inline-block;
    margin-top: 10px;
    transition: all 0.3s ease;
    text-shadow: 0 1px 1px rgba(0,0,0,0.3);
    }

    .workout-link:hover {
        color: #ff6b6b !important;
        text-decoration: underline;
    }

    /* Кнопка сравнения */
    .compare-btn {
        background: linear-gradient(90deg, #4ecdc4 0%, #45b7d1 100%);
        color: white;
        border: none;
        padding: 12px 24px;
        border-radius: 6px;
        font-weight: 600;
        transition: all 0.3s ease;
    }

    .compare-btn:hover {
        background: linear-gradient(90deg, #45b7d1 0%, #3ba3c4 100%);
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(78, 205, 196, 0.4);
    }
</style>
""", unsafe_allow_html=True)


class FitnessPredictor:
    def __init__(self):
        self.model = None
        self.feature_names = []
        self.dataset_stats = {}
        self.is_trained = False
        self.df = None

    def load_and_prepare_data(self):
        try:
            if not DATA_PATH.is_file():
                st.error(f"Не найден {DATA_PATH.name}. Поместите датасет рядом с app.py.")
                return None

            self.df = pd.read_csv(DATA_PATH, encoding='cp1251', sep=';')
            required_columns = {
                'Age', 'Gender', 'Weight (kg)', 'Height (m)', 'Max_BPM',
                'Avg_BPM', 'Resting_BPM', 'Session_Duration (hours)',
                'Calories_Burned', 'Workout_Type', 'Fat_Percentage',
                'Water_Intake (liters)', 'Workout_Frequency (days/week)',
                'Experience_Level', 'BMI'
            }
            missing = required_columns - set(self.df.columns)
            if missing:
                st.error("В датасете отсутствуют столбцы: " + ", ".join(sorted(missing)))
                return None

            # Очистка из исходного preprocessing.py теперь выполняется здесь.
            for col in ['Height (m)', 'Max_BPM', 'Fat_Percentage',
                        'Water_Intake (liters)', 'BMI']:
                values = self.df[col].astype(str).str.replace(',', '.', regex=False).str.strip()
                values = values.str.extract(r'([0-9.]+)')[0]
                self.df[col] = pd.to_numeric(values, errors='coerce')

            for col in ['Gender', 'Workout_Type']:
                values = self.df[col].astype(str)
                values = values.str.replace('\\n', '', regex=False)
                values = values.str.replace('\\t', '', regex=False).str.strip()
                self.df[col] = values.replace({'nan': np.nan, '': np.nan})

            numeric_columns = ['Age', 'Weight (kg)', 'Height (m)', 'Max_BPM', 'Avg_BPM',
                               'Resting_BPM', 'Session_Duration (hours)', 'Calories_Burned',
                               'Fat_Percentage', 'Water_Intake (liters)',
                               'Workout_Frequency (days/week)', 'Experience_Level', 'BMI']

            for col in numeric_columns:
                if col in self.df.columns:
                    self.df[col] = self.df[col].astype(str).str.replace(',', '.', regex=False)
                    self.df[col] = pd.to_numeric(self.df[col], errors='coerce')

            self.df = self.df.dropna()

            if len(self.df) == 0:
                st.error("После очистки в датасете не осталось данных")
                return None

            self.dataset_stats = {
                'total_records': len(self.df),
                'workout_types': self.df['Workout_Type'].value_counts().to_dict(),
                'avg_calories': self.df['Calories_Burned'].mean(),
                'avg_weight': self.df['Weight (kg)'].mean(),
                'avg_age': self.df['Age'].mean(),
                'loaded_file': DATA_PATH.name
            }

            return self.df

        except Exception as e:
            st.error(f"Ошибка загрузки данных: {e}")
            return None

    def train_model(self, df):
        """Обучение модели на загруженных данных"""
        try:
            feature_columns = [
                'Age', 'Weight (kg)', 'Height (m)', 'Avg_BPM', 'Resting_BPM',
                'Session_Duration (hours)', 'Fat_Percentage', 'Experience_Level', 'BMI'
            ]

            df_encoded = df.copy()

            workout_mapping = {'Yoga': 0, 'Strength': 1, 'Cardio': 2, 'HIIT': 3}
            df_encoded['Workout_Type_Encoded'] = df_encoded['Workout_Type'].map(workout_mapping)
            feature_columns.append('Workout_Type_Encoded')

            gender_mapping = {'Female': 0, 'Male': 1}
            df_encoded['Gender_Encoded'] = df_encoded['Gender'].map(gender_mapping)
            feature_columns.append('Gender_Encoded')

            available_features = [col for col in feature_columns if col in df_encoded.columns]

            if len(available_features) < 5:
                st.error("Недостаточно признаков для обучения модели")
                return False

            X = df_encoded[available_features]
            y = df_encoded['Calories_Burned']

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

            self.model = RandomForestRegressor(
                n_estimators=100,
                max_depth=15,
                min_samples_split=5,
                random_state=42,
                n_jobs=-1
            )

            self.model.fit(X_train, y_train)

            y_pred = self.model.predict(X_test)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)

            self.feature_names = available_features
            self.is_trained = True

            self.model_metrics = {
                'mae': mae,
                'r2': r2,
                'features_used': available_features,
                'training_samples': len(X_train),
                'test_samples': len(X_test)
            }

            self.feature_importance = dict(zip(available_features, self.model.feature_importances_))

            return True

        except Exception as e:
            st.error(f"Ошибка обучения модели: {e}")
            return False

    def predict_calories(self, input_params):
        if not self.is_trained or self.model is None:
            return None

        try:
            input_data = []
            for feature in self.feature_names:
                if feature in input_params:
                    input_data.append(input_params[feature])
                else:
                    input_data.append(0)

            prediction = self.model.predict(pd.DataFrame([input_data], columns=self.feature_names))[0]
            return max(0, prediction)

        except Exception as e:
            st.error(f"Ошибка предсказания: {e}")
            return None

    def get_workout_type_encoding(self, workout_type):
        mapping = {'Yoga': 0, 'Strength': 1, 'Cardio': 2, 'HIIT': 3}
        return mapping.get(workout_type, 1)

    def get_gender_encoding(self, gender):
        mapping = {'Female': 0, 'Male': 1}
        return mapping.get(gender, 0)


def create_feature_importance_chart(importance_dict):
    if not importance_dict:
        return None

    features = list(importance_dict.keys())
    importance = list(importance_dict.values())

    sorted_idx = np.argsort(importance)
    features = [features[i] for i in sorted_idx]
    importance = [importance[i] for i in sorted_idx]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        y=features,
        x=importance,
        orientation='h',
        marker_color='#ff4b4b'
    ))

    fig.update_layout(
        title="Важность признаков",
        xaxis_title="Важность",
        yaxis_title="Признаки",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font_color='#ffffff',
        height=300,
        margin=dict(l=20, r=20, t=40, b=20)
    )

    fig.update_xaxes(gridcolor='#333', zerolinecolor='#333')
    fig.update_yaxes(gridcolor='#333')

    return fig


def create_dataset_stats_chart(stats):
    if not stats:
        return None

    workout_types = list(stats['workout_types'].keys())
    counts = list(stats['workout_types'].values())

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=workout_types,
        y=counts,
        marker_color='#4ecdc4'
    ))

    fig.update_layout(
        title="Распределение по типам тренировок",
        xaxis_title="Тип тренировки",
        yaxis_title="Количество записей",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font_color='#ffffff',
        height=250,
        margin=dict(l=20, r=20, t=40, b=20)
    )

    fig.update_xaxes(gridcolor='#333')
    fig.update_yaxes(gridcolor='#333')

    return fig


def create_comparison_chart(comparison_results, current_workout):
    colors = {
        'Yoga': '#a78bfa',
        'Strength': '#f472b6',
        'Cardio': '#60a5fa',
        'HIIT': '#fbbf24'
    }

    fig = go.Figure()

    for workout, cal in comparison_results.items():
        color = colors.get(workout, '#4ecdc4')
        opacity = 1.0 if workout == current_workout else 0.7

        fig.add_trace(go.Bar(
            x=[workout],
            y=[cal],
            marker_color=color,
            marker=dict(opacity=opacity),
            text=[f"{cal:.0f} ккал"],
            textposition='auto',
            width=[0.6],
            name=workout
        ))

    fig.update_layout(
        title="",
        xaxis_title="Тип тренировки",
        yaxis_title="Калории",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font_color='#ffffff',
        showlegend=False,
        height=300
    )

    fig.update_xaxes(gridcolor='#333')
    fig.update_yaxes(gridcolor='#333')

    return fig


def create_calories_distribution_chart(df):
    if df is None or 'Calories_Burned' not in df.columns:
        return None

    fig = px.histogram(
        df,
        x='Calories_Burned',
        nbins=30,
        title='',
        color_discrete_sequence=['#45b7d1']
    )

    fig.update_layout(
        xaxis_title="Сожженные калории",
        yaxis_title="Количество записей",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font_color='#ffffff',
        height=200,
        margin=dict(l=20, r=20, t=10, b=20),
        showlegend=False
    )

    fig.update_xaxes(gridcolor='#333')
    fig.update_yaxes(gridcolor='#333')

    return fig


def create_tooltip(text):
    """Создает HTML для тултипа"""
    return f"""
    <div class="tooltip-container">
        <span class="tooltip-icon">i</span>
        <span class="tooltip-text">{text}</span>
    </div>
    """


def get_workout_recommendations(workout_type):
    """Возвращает рекомендации и ссылки для разных типов тренировок"""
    recommendations = {
        'Yoga': {
            'exercises': [
                "Поза собаки мордой вниз (Adho Mukha Svanasana)",
                "Поза воина II (Virabhadrasana II)",
                "Поза дерева (Vrksasana)",
                "Поза ребенка (Balasana)",
                "Поза кобры (Bhujangasana)"
            ],
            'link': 'https://www.youtube.com/watch?v=v7AYKMP6rOE',
            'link_text': '30-минутная йога для начинающих'
        },
        'Strength': {
            'exercises': [
                "Приседания со штангой",
                "Жим штанги лежа",
                "Становая тяга",
                "Тяга штанги в наклоне",
                "Жим штанги стоя"
            ],
            'link': 'https://www.youtube.com/watch?v=QKKZ9AGYTi4',
            'link_text': 'Силовая тренировка для всего тела'
        },
        'Cardio': {
            'exercises': [
                "Бег на беговой дорожке",
                "Велотренажер (интервалы)",
                "Эллиптический тренажер",
                "Скакалка (интервалы)",
                "Бёрпи (Burpees)"
            ],
            'link': 'https://www.youtube.com/watch?v=ml6cT4AZdqI',
            'link_text': 'Кардио тренировка для сжигания жира'
        },
        'HIIT': {
            'exercises': [
                "Спринты 30 сек / отдых 30 сек",
                "Прыжки на бокс (Box Jumps)",
                "Горные альпинисты (Mountain Climbers)",
                "Удары ногами (High Knees)",
                "Бёрпи с прыжком (Burpee with Jump)"
            ],
            'link': 'https://www.youtube.com/watch?v=MvoZRR7xWLY',
            'link_text': 'HIIT тренировка 20 минут'
        }
    }

    return recommendations.get(workout_type, {
        'exercises': ["Базовая разминка", "Основные упражнения", "Заминка"],
        'link': 'https://www.youtube.com',
        'link_text': 'Общая тренировка'
    })


def display_result_card(workout_name, calories, duration, bmi, is_main=False, comparison_calories=None):
    """Отображение карточки с результатами"""

    if is_main:
        # Для основной карточки используем отдельные вызовы st.markdown
        html_parts = []

        # Начало карточки
        html_parts.append(f'''
        <div class="result-card main-card">
            <div class="workout-name">{workout_name}</div>
            <div class="calories-value main-calories">{calories:.0f} ккал</div>
            <div class="card-text">Интенсивность: {calories / duration:.0f} ккал/час</div>
            <div class="card-text">Длительность: {duration} ч</div>
            <div class="card-text">ИМТ: {bmi:.1f}</div>
        ''')

        # Получаем рекомендации
        recommendations = get_workout_recommendations(workout_name)

        # Блок рекомендаций
        exercises_html = ""
        for exercise in recommendations['exercises'][:3]:
            exercises_html += f'<div class="exercise-item">{exercise}</div>'

        recommendations_html = f'''
        <div class="recommendation-box">
            <div class="recommendation-title">Рекомендуемые упражнения:</div>
            {exercises_html}
            <a href="{recommendations['link']}" target="_blank" class="workout-link">
                {recommendations['link_text']} →
            </a>
        </div>
        '''

        html_parts.append(recommendations_html)
        html_parts.append('</div>')

        # Объединяем все части
        full_html = ''.join(html_parts)

        # Убираем лишние пробелы и переносы строк
        full_html = ' '.join(full_html.split())
        return full_html

    else:
        # Для карточек сравнения
        card_class = f"result-card comparison-card {workout_name.lower()}-card"
        calories_class = f"calories-value {workout_name.lower()}-calories"

        diff_html = ""
        if comparison_calories is not None:
            diff = calories - comparison_calories
            if diff > 0:
                diff_html = f'<div class="calories-diff diff-positive">+{diff:.0f} ккал</div>'
            elif diff < 0:
                diff_html = f'<div class="calories-diff diff-negative">{diff:.0f} ккал</div>'
            else:
                diff_html = '<div class="calories-diff">0 ккал</div>'

        html = f'''
        <div class="{card_class}">
            <div class="workout-name">{workout_name}</div>
            <div class="{calories_class}">{calories:.0f} ккал</div>
            <div class="card-text">Интенсивность: {calories / duration:.0f} ккал/час</div>
            <div class="card-text">Длительность: {duration} ч</div>
            <div class="card-text">ИМТ: {bmi:.1f}</div>
            {diff_html}
        </div>
        '''

        # Убираем лишние пробелы и переносы строк
        html = ' '.join(html.split())
        return html


def main():
    # Заголовок
    st.title("Фитнес Калькулятор")
    st.markdown("Расчет расхода калорий на основе машинного обучения")
    st.markdown("---")

    # Инициализация
    if 'predictor' not in st.session_state:
        st.session_state.predictor = FitnessPredictor()

    # Инициализация флагов состояния
    if 'show_comparison' not in st.session_state:
        st.session_state.show_comparison = False
    if 'comparison_results' not in st.session_state:
        st.session_state.comparison_results = {}
    if 'main_calories' not in st.session_state:
        st.session_state.main_calories = None
    if 'main_workout' not in st.session_state:
        st.session_state.main_workout = None
    if 'current_params' not in st.session_state:
        st.session_state.current_params = {}
    if 'first_calculation' not in st.session_state:
        st.session_state.first_calculation = True

    predictor = st.session_state.predictor

    # Загрузка и обучение
    if not predictor.is_trained:
        with st.spinner("Загрузка данных из sport_data.csv..."):
            df = predictor.load_and_prepare_data()
            if df is not None:
                success = predictor.train_model(df)
                if success:
                    st.success("Модель обучена на данных из sport_data.csv")

    # Сайдбар
    with st.sidebar:
        st.header("Параметры")

        st.subheader("Антропометрические данные")
        col1, col2 = st.columns(2)
        with col1:
            weight = st.slider("Вес (кг)", 40, 120, 70, 1)
            st.markdown(create_tooltip("Ваш текущий вес в килограммах"), unsafe_allow_html=True)

            age = st.slider("Возраст", 18, 65, 30, 1)
            st.markdown(create_tooltip("Ваш возраст в годах"), unsafe_allow_html=True)

        with col2:
            height = st.slider("Рост (м)", 1.5, 2.0, 1.75, 0.01)
            st.markdown(create_tooltip("Ваш рост в метрах"), unsafe_allow_html=True)

            gender = st.selectbox("Пол", ["Female", "Male"])
            st.markdown(create_tooltip("Биологический пол"), unsafe_allow_html=True)

        st.markdown("---")

        st.subheader("Параметры тренировки")
        workout_type = st.selectbox("Тип тренировки", ["Yoga", "Strength", "Cardio", "HIIT"])
        st.markdown(create_tooltip("Тип физической активности"), unsafe_allow_html=True)

        duration = st.slider("Длительность (часы)", 0.25, 3.0, 1.0, 0.25)
        st.markdown(create_tooltip("Продолжительность тренировки в часах"), unsafe_allow_html=True)

        experience = st.slider("Уровень опыта", 1, 3, 2, 1)
        st.markdown(create_tooltip("Уровень вашей физической подготовки"), unsafe_allow_html=True)

        st.markdown("---")

        st.subheader("Физиологические показатели")
        col3, col4 = st.columns(2)
        with col3:
            avg_bpm = st.slider("Средний пульс", 80, 180, 130, 5)
            st.markdown(create_tooltip("Средняя частота сердечных сокращений во время тренировки"),
                        unsafe_allow_html=True)

            fat_percentage = st.slider("Процент жира", 10.0, 40.0, 20.0, 0.5)
            st.markdown(create_tooltip("Процент жира в организме"), unsafe_allow_html=True)

        with col4:
            resting_bpm = st.slider("Пульс покоя", 50, 100, 70, 5)
            st.markdown(create_tooltip("Частота сердечных сокращений в состоянии покоя"), unsafe_allow_html=True)

        bmi = weight / (height ** 2)
        calculate_button = st.button("Рассчитать расход калорий", key="calculate_btn")

    # Основной контент с вкладками
    if predictor.is_trained:
        tab1, tab2, tab3 = st.tabs(["📊 Результаты", "📈 Анализ модели", "📋 Статистика данных"])

        with tab1:
            # Вкладка с результатами
            st.header("Результаты расчета")

            if calculate_button or st.session_state.main_calories is not None:
                if calculate_button:
                    # Сбрасываем флаг при новом расчете
                    st.session_state.first_calculation = True
                    st.session_state.show_comparison = False

                    input_params = {
                        'Age': age,
                        'Weight (kg)': weight,
                        'Height (m)': height,
                        'Avg_BPM': avg_bpm,
                        'Resting_BPM': resting_bpm,
                        'Session_Duration (hours)': duration,
                        'Fat_Percentage': fat_percentage,
                        'Experience_Level': experience,
                        'BMI': bmi,
                        'Workout_Type_Encoded': predictor.get_workout_type_encoding(workout_type),
                        'Gender_Encoded': predictor.get_gender_encoding(gender)
                    }

                    calories = predictor.predict_calories(input_params)

                    if calories is not None:
                        # Сохраняем основные результаты и параметры
                        st.session_state.main_calories = calories
                        st.session_state.main_workout = workout_type
                        st.session_state.current_params = input_params
                        st.session_state.comparison_results = {}

                # Показываем основную карточку (сохраненную или новую)
                if st.session_state.main_calories is not None:
                    # Основная карточка
                    col1, col2, col3 = st.columns([1, 2, 1])
                    with col2:
                        current_duration = duration if calculate_button else (
                            st.session_state.current_params.get('Session_Duration (hours)',
                                                                1.0) if st.session_state.current_params else 1.0)
                        current_bmi = bmi if calculate_button else (st.session_state.current_params.get('BMI',
                                                                                                        22.0) if st.session_state.current_params else 22.0)

                        st.markdown(display_result_card(
                            st.session_state.main_workout,
                            st.session_state.main_calories,
                            current_duration,
                            current_bmi,
                            is_main=True
                        ), unsafe_allow_html=True)

                    # Кнопка сравнения
                    st.markdown("---")
                    col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
                    with col_btn2:
                        compare_text = "Сравнить с другими тренировками" if not st.session_state.show_comparison else "Скрыть сравнение"
                        if st.button(compare_text, key="compare_btn"):
                            st.session_state.show_comparison = not st.session_state.show_comparison
                            # Если включаем сравнение в первый раз, рассчитываем
                            if st.session_state.show_comparison and not st.session_state.comparison_results:
                                calculate_comparison(predictor, st.session_state.main_workout,
                                                     st.session_state.main_calories,
                                                     current_duration,
                                                     current_bmi)
                            st.rerun()

                    # Если включено сравнение
                    if st.session_state.show_comparison and st.session_state.comparison_results:
                        # Отображаем сравнение
                        st.markdown("---")
                        st.subheader("Сравнение с другими тренировками")

                        # Получаем все типы тренировок, кроме текущей
                        all_workouts = ["Yoga", "Strength", "Cardio", "HIIT"]
                        comparison_workouts = [wt for wt in all_workouts if wt != st.session_state.main_workout]

                        # Создаем ровно 3 колонки для сравнения
                        cols = st.columns(3)

                        # Заполняем колонки по порядку
                        for idx, wt in enumerate(comparison_workouts):
                            if idx < 3 and wt in st.session_state.comparison_results:
                                with cols[idx]:
                                    st.markdown(display_result_card(
                                        wt,
                                        st.session_state.comparison_results[wt],
                                        current_duration,
                                        current_bmi,
                                        is_main=False,
                                        comparison_calories=st.session_state.main_calories
                                    ), unsafe_allow_html=True)

                        # График сравнения
                        st.markdown("---")
                        st.subheader("Визуальное сравнение")

                        full_comparison = {st.session_state.main_workout: st.session_state.main_calories}
                        full_comparison.update(st.session_state.comparison_results)

                        fig_comparison = create_comparison_chart(full_comparison, st.session_state.main_workout)
                        st.plotly_chart(fig_comparison, width="stretch")

                        # Анализ результатов
                        best_workout = max(full_comparison, key=full_comparison.get)
                        if best_workout != st.session_state.main_workout:
                            st.info(
                                f"Для максимального расхода калорий рассмотрите тренировки типа **{best_workout}** - они могут сжигать до **{full_comparison[best_workout]:.0f} ккал** при ваших параметрах.")

                        # Анализ ИМТ
                        if current_bmi < 18.5:
                            st.warning(
                                "Ваш ИМТ ниже нормы. Рекомендуем проконсультироваться с врачом и рассмотреть увеличение мышечной массы.")
                        elif current_bmi > 24.9:
                            st.warning(
                                "Ваш ИМТ выше нормы. Рекомендуем увеличить количество кардио-тренировок и пересмотреть диету.")

                        # Рекомендации по интенсивности
                        intensity = st.session_state.main_calories / current_duration
                        if intensity < 300:
                            intensity_advice = "Низкая интенсивность. Попробуйте увеличить нагрузку."
                        elif intensity < 500:
                            intensity_advice = "Умеренная интенсивность. Хороший уровень для поддержания формы."
                        else:
                            intensity_advice = "Высокая интенсивность. Отличный результат для сжигания калорий."

                        st.markdown(f"**Анализ интенсивности:** {intensity_advice}")

                else:
                    st.error("Ошибка расчета")

            else:
                st.info("Заполните параметры и нажмите кнопку расчета")

        with tab2:
            # Вкладка с информацией о модели
            st.header("Информация о модели")

            col_mod1, col_mod2 = st.columns(2)

            with col_mod1:
                st.subheader("Технические характеристики")

                if hasattr(predictor, 'model_metrics'):
                    st.metric("MAE", f"{predictor.model_metrics['mae']:.1f} ккал")
                    st.metric("R² Score", f"{predictor.model_metrics['r2']:.3f}")
                    st.metric("Обучающая выборка", f"{predictor.model_metrics['training_samples']}")
                    st.metric("Тестовая выборка", f"{predictor.model_metrics['test_samples']}")

                st.markdown("---")

                st.subheader("Используемые алгоритмы")
                st.markdown("""
                - **Модель**: Random Forest Regressor
                - **Алгоритм**: Ансамбль решающих деревьев
                - **Преимущества**: 
                  - Устойчивость к выбросам
                  - Работает с нелинейными зависимостями
                  - Оценивает важность признаков
                """)

            with col_mod2:
                st.subheader("Важность признаков")

                if hasattr(predictor, 'feature_importance'):
                    fig_importance = create_feature_importance_chart(predictor.feature_importance)
                    if fig_importance:
                        st.plotly_chart(fig_importance, width="stretch")

                st.markdown("---")

                st.subheader("Точность модели")
                if hasattr(predictor, 'model_metrics'):
                    st.markdown(f"""
                    **Интерпретация метрик:**

                    • **MAE = {predictor.model_metrics['mae']:.1f} ккал** - модель в среднем ошибается на эту величину

                    • **R² = {predictor.model_metrics['r2']:.3f}** - модель объясняет {predictor.model_metrics['r2']:.1%} дисперсии данных
                    """)

        with tab3:
            # Вкладка со статистикой данных
            st.header("Статистика данных")

            if predictor.dataset_stats:
                col_stat1, col_stat2 = st.columns(2)

                with col_stat1:
                    st.subheader("Основные показатели")

                    st.metric("Всего записей", f"{predictor.dataset_stats['total_records']}")
                    st.metric("Средние калории", f"{predictor.dataset_stats['avg_calories']:.0f}")
                    st.metric("Средний вес", f"{predictor.dataset_stats['avg_weight']:.1f} кг")
                    st.metric("Средний возраст", f"{predictor.dataset_stats['avg_age']:.1f} лет")

                with col_stat2:
                    st.subheader("Распределение данных")
                    st.markdown("**По типам тренировок:**")

                    for workout_type_stat, count in predictor.dataset_stats['workout_types'].items():
                        percentage = (count / predictor.dataset_stats['total_records']) * 100
                        st.markdown(f"- **{workout_type_stat}**: {count} записей ({percentage:.1f}%)")

                    st.markdown("---")
                    st.subheader("Источник данных")
                    st.markdown(f"**Файл:** {predictor.dataset_stats['loaded_file']}")

                st.markdown("---")

                # Визуализации
                col_viz1, col_viz2 = st.columns(2)

                with col_viz1:
                    st.subheader("Распределение по типам тренировок")
                    fig_stats = create_dataset_stats_chart(predictor.dataset_stats)
                    if fig_stats:
                        st.plotly_chart(fig_stats, width="stretch")

                with col_viz2:
                    st.subheader("Распределение расхода калорий")
                    if predictor.df is not None:
                        fig_calories = create_calories_distribution_chart(predictor.df)
                        if fig_calories:
                            st.plotly_chart(fig_calories, width="stretch")

    else:
        st.error("Модель не обучена. Проверьте наличие файла sport_data.csv")


def calculate_comparison(predictor, main_workout, main_calories, duration, bmi):
    """Расчет сравнения с другими тренировками"""
    comparison_results = {}
    all_workouts = ["Yoga", "Strength", "Cardio", "HIIT"]

    # Используем сохраненные параметры
    if hasattr(st.session_state, 'current_params') and st.session_state.current_params:
        base_params = st.session_state.current_params.copy()
    else:
        # Создаем базовые параметры если их нет
        base_params = {
            'Age': 30,
            'Weight (kg)': 70,
            'Height (m)': 1.75,
            'Avg_BPM': 130,
            'Resting_BPM': 70,
            'Session_Duration (hours)': duration,
            'Fat_Percentage': 20.0,
            'Experience_Level': 2,
            'BMI': bmi,
            'Gender_Encoded': 0
        }

    for wt in all_workouts:
        if wt != main_workout:
            temp_params = base_params.copy()
            temp_params['Workout_Type_Encoded'] = predictor.get_workout_type_encoding(wt)
            cal = predictor.predict_calories(temp_params)
            if cal is not None:
                comparison_results[wt] = cal

    st.session_state.comparison_results = comparison_results


if __name__ == "__main__":
    main()