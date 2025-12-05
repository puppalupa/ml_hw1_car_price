import streamlit as st
import pandas as pd
import pickle
import plotly.express as px

st.set_page_config(page_title='Car Price Prediction Volozhin Nikita', layout='wide')

with open('model_stats.pkl', 'rb') as f:
    pickle_file = pickle.load(f)

pipeline = pickle_file['pipeline']
feature_names = pickle_file['feature_names']
metrics_from_pickle = pd.DataFrame(pickle_file.get('all_models_metrics'))

df_train = pd.read_csv('data/train_clean.csv')
df_test = pd.read_csv('data/test_clean.csv')

st.title('Предсказание цены автомобиля Воложин Никита')

with st.expander('EDA', expanded=True):
    tab_train, tab_test = st.tabs(['Train', 'Test'])

    with tab_train:
        st.subheader('Тренировочные данные')
        st.write(f'{df_train.shape[0]} строк, {df_train.shape[1]} столбцов')
        st.dataframe(df_train.head())

        cols_train = df_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
        cols_train_2 = cols_train.copy()
        cols_train_2.remove('selling_price')

        col1, col2 = st.columns(2)

        with col1:
            st.markdown('Гистограмма признака')
            if cols_train:
                num_col = st.selectbox('Признак', cols_train, key='test_1')
                fig_hist = px.histogram(df_train,x=num_col,nbins=30,)
                st.plotly_chart(fig_hist, use_container_width=True)

        with col2:
            st.markdown('Цена и признак')
            if cols_train_2:
                num_col_scatter = st.selectbox('Признак', cols_train_2, key='test_2')
                scatter_df = df_train[[num_col_scatter, 'selling_price']].dropna()

                fig_scatter = px.scatter(scatter_df, x=num_col_scatter,y='selling_price')
                st.plotly_chart(fig_scatter, use_container_width=True)

        st.markdown('Корреляционная матрица')
        corr = df_train[cols_train].corr()
        st.dataframe(corr.style.background_gradient(cmap='coolwarm'))

        st.markdown('Цена и категориальные признаки')

        cat_cols_train = df_train.select_dtypes(include=['object']).columns.tolist()

        if cat_cols_train:
            cat_col = st.selectbox('Признак',cat_cols_train, key='test_3')

            df_box = df_train[[cat_col, 'selling_price']]

            fig_cat = px.box(df_box,x=cat_col,y='selling_price')
            st.plotly_chart(fig_cat, use_container_width=True)

    with tab_test:

        st.subheader('Тестовые данные')
        st.write(f'{df_test.shape[0]} строк, {df_test.shape[1]} столбцов')
        st.dataframe(df_test.head())

        cols_test = df_test.select_dtypes(include=['int64', 'float64']).columns.tolist()
        cols_test_2 = cols_test.copy()
        cols_test_2.remove('selling_price')


        col1, col2 = st.columns(2)

        with col1:
            st.markdown('Гистограмма признака')
            if cols_test:
                num_col = st.selectbox('Признак', cols_test)
                fig_hist = px.histogram(df_test,x=num_col,nbins=30,)
                st.plotly_chart(fig_hist, use_container_width=True)

        with col2:
            st.markdown('Цена и признак')
            if cols_test_2:
                num_col_scatter = st.selectbox('Признак', cols_test_2)
                scatter_df = df_test[[num_col_scatter, 'selling_price']].dropna()

                fig_scatter = px.scatter(scatter_df, x=num_col_scatter,y='selling_price')
                st.plotly_chart(fig_scatter, use_container_width=True)

        st.markdown('Корреляционная матрица')
        corr = df_test[cols_test].corr()
        st.dataframe(corr.style.background_gradient(cmap='coolwarm'))

        st.markdown('Цена и категориальные признаки')

        cat_cols_test = df_test.select_dtypes(include=['object']).columns.tolist()

        if cat_cols_test:
            cat_col = st.selectbox('Признак',cat_cols_test)

            df_box = df_test[[cat_col, 'selling_price']]

            fig_cat = px.box(df_box,x=cat_col,y='selling_price')
            st.plotly_chart(fig_cat, use_container_width=True)


with st.expander('Сравнение моделей', expanded=False):

    st.dataframe(metrics_from_pickle)

with st.expander('Веса модели', expanded=False):
    st.subheader('Коэффициенты финальной модели - ElasticNet')

    model = pipeline.named_steps['model']
    coefs = model.coef_

    coef_df = pd.DataFrame({'feature': feature_names,'coef': coefs}).sort_values(by='coef', ascending=False)

    coef_df = coef_df.set_index('feature')[['coef']]
    st.bar_chart(coef_df)


with st.expander('Предикт цены', expanded=False):

    mode = st.radio('Вариант ввода', ['CSV', 'Ручной ввод'], key='input_mode')

    if mode == 'CSV':
        uploaded_file = st.file_uploader('Загрузить csv', type=['csv'])

        if uploaded_file is not None:
            df_user = pd.read_csv(uploaded_file)

            X_user = df_user[feature_names]
            preds = pipeline.predict(X_user)
            df_user['predicted_price'] = preds

            st.write('Результат')
            st.dataframe(df_user)

            csv_out = df_user.to_csv(index=False).encode('utf-8')
            st.download_button(
                'Скачать CSV',
                data=csv_out,
                file_name='predictions.csv',
                mime='text/csv'
            )

    else:
        st.markdown('Введите признаки')

        year = st.number_input('year')
        km_driven = st.number_input('km_driven')
        engine = st.number_input('engine')
        max_power = st.number_input('max_power')
        seats = st.number_input('seats')
        mileage = st.number_input('mileage')

        if st.button('Шаманим цену'):
            df_one = pd.DataFrame([{
                'year': year,
                'km_driven': km_driven,
                'engine': engine,
                'max_power': max_power,
                'seats': seats,
                'mileage': mileage,
            }])

            pred = pipeline.predict(df_one)[0]
            st.success(f'Предсказанная цена: {pred}')